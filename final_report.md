# Real Estate Price Prediction System — Technical Report

**Course:** AI Platforms · **Project 4:** Real Estate Price Prediction System
**Dataset:** Ames Housing (De Cock, 2011) · **Language / stack:** Python, scikit-learn, XGBoost, MLflow, FastAPI

## Summary
The system estimates the sale price of a residential property in Ames, Iowa from 17 features a user can
type into a web form: size, rooms, age, quality, location and property type. The deployed model is a tuned
XGBoost regressor that learns log(price). On the 2010 sales it never saw during training or tuning, it is
off by **$14,169 on average (8.1%)**, against $52,204 for a median-price baseline, a 73% reduction. Each
estimate comes with a 90% price range (0.85× to 1.18× the estimate). The model is served by a FastAPI
service with a web interface, logged and versioned in MLflow, and monitored for drift and accuracy with a
documented retraining and rollback policy.

The result is an **estimate from historical sales (2006–2010, nominal US dollars)**. It is not a formal
valuation and not a current transaction price.

## 1. Problem and target definition
| Item | Decision |
| --- | --- |
| Target | `sale_price`, US dollars, nominal, at the time of sale |
| Area unit | Square feet |
| Property types | Single-family, townhouse (end and inside unit), duplex, two-family conversion |
| Sales included | Ordinary market sales (`Normal`, `Partial`) in residential zones |
| Excluded | 29 commercial/industrial/agricultural rows, 259 non-market sales (foreclosure, family, adjoining land, allocation), 4 houses over 4,000 sq ft (the dataset author's recommendation) |
| Rows in scope | 2,638 of 2,930 |

Details of every column, unit and missing-value rule: `docs/data_dictionary.md`.

## 2. Milestone 1 — Data
**Source and licence.** Ames Housing, compiled by Dean De Cock from Ames City Assessor records and released for
teaching (Journal of Statistics Education, 2011). Used here for coursework only, with citation.

**Exploration** (`reports/eda_report.md`, computed on training years only):
- Price is right-skewed (median $166k, skew 1.6); log(price) is nearly symmetric, so models learn log(price).
- The strongest signals are overall quality (r = 0.84 with log price), living area (0.75), garage size,
  basement area and year built.
- Most "missing" values mean the feature is absent (no pool, no alley, no garage) and are filled by rule;
  `lot_frontage` (17% missing) is imputed with the training median.
- 28 neighbourhoods; four have fewer than 10 training sales (Blueste, Landmrk, Greens, GrnHill).
- Single-family homes are 84% of the training data.
- No duplicate rows; every property ID appears once.
- Sales span the 2007–2009 housing downturn.

**Split (leakage-aware).** Training = 2,324 sales from 2006–2009, used for all tuning through 5-fold
cross-validation. Test = 314 sales from 2010, scored once at the end. A time split tests what the service
actually does: price houses after the period it learned from.

**Leakage controls.**
- No feature uses the price: no price per square foot, no neighbourhood average price, no target encoding.
- Sale-event columns (month, year, sale type and condition) are not features of the deployed model.
- Imputation, scaling and one-hot categories are learned inside the pipeline, so in cross-validation they
  come only from the training folds.
- The API rejects unknown fields, so a price cannot be passed in as an input.

**Feature pipeline.** Four row-wise features are added (`total_sf`, `baths_total`, `remodelled`,
`log_lot_area`); numeric columns are median-imputed (and scaled for linear models), nominal columns are
one-hot encoded with rare categories (< 10 rows) grouped, and kitchen quality is encoded on its ordinal
scale. The fitted pipeline is one object, saved with the model and used unchanged by the API.

## 3. Milestone 2 — Models
Two feature sets were compared:
- the **17 form features**, the deployed set;
- **all 75 recorded attributes**, as a reference for how much accuracy the simple form costs.

Each candidate was tuned with randomized search (5-fold CV, mean absolute error), and every run was logged
to MLflow.

| Model | CV MAE, form features | CV MAE, all features |
| --- | --- | --- |
| Mean baseline | $58,709 | — |
| Median baseline | $56,494 | — |
| Linear regression | $14,883 | $12,095 |
| Ridge | $14,856 | $11,858 |
| Lasso | $14,868 | $11,905 |
| Random forest | $15,380 | $14,049 |
| Histogram gradient boosting | $14,735 | $12,172 |
| **XGBoost (deployed)** | **$14,365** | $11,735 |

XGBoost had the lowest cross-validated error on the form features and was selected. Its tuned settings are
learning rate 0.019, maximum depth 5, subsample 0.92, column sample 0.61, minimum child weight 5 and
L2 penalty 0.21, with 800 trees. The regularized linear models are within 4% of it and remain a simple,
interpretable fallback.

## 4. Results on the 2010 hold-out
| Metric | Deployed model | Median baseline | All-features reference |
| --- | --- | --- | --- |
| MAE | **$14,169** | $52,204 | $12,161 |
| RMSE | $21,207 | $75,066 | $18,251 |
| Median absolute error | $10,389 | $38,250 | $8,612 |
| MAPE | 8.1% | 30.3% | 7.1% |
| Within 10% of the real price | 74% | 19% | 80% |
| R² (secondary) | 0.918 | −0.03 | 0.939 |

- **Test vs CV.** The test MAE ($14,169) is in line with the cross-validated MAE ($14,365), so the model held
  up on a later year.
- **Price range.** The 90% range is a split-conformal interval built from cross-validation residuals. On the
  2010 sales it contained the real price for 86.3% of houses, a little under the 90% target, which is
  expected when the market shifts after training. The range is recalibrated at each retraining.

**Residuals.**
- *By price range:* error is lowest in the middle of the market (6–7% for $127k–$178k). Cheap houses are
  over-estimated (+$4,032 bias, 11% error), and the most expensive fifth is under-estimated (−$9,881 bias),
  because the model pulls extremes toward the middle.
- *By type:* townhouses are predicted best (3.8–6.9%). Two-family conversions are worst (13.7%), with only
  44 training sales.
- *By location:* the largest percentage errors are in IDOTRR, SWISU and Crawford (11–16%). Across the
  larger neighbourhoods errors are mostly 6–9%.
- *Largest single error:* a new 2009 quality-9 house in Northridge Heights sold for $611,657 and was
  estimated at $447,292; very few training houses are that expensive.

**Drivers.** By permutation importance: living area, overall quality, basement area, lot area and year built.

Full tables and figures: `reports/evaluation_report.md`.

## 5. Milestone 3 — Deployment
- **Packaging.** Preprocessing and model are one scikit-learn pipeline (`models/v1/model.joblib`) with its
  metadata. The same object is registered in MLflow as `ames-price-model`.
- **REST API (FastAPI).** Endpoints are `/predict`, `/predict/batch`, `/feedback`, `/model-info`,
  `/options`, `/health` and `/admin/reload`, with automatic Swagger docs at `/docs`. Inputs are validated:
  - wrong types, impossible values, unknown codes, missing required fields and inconsistent inputs
    (remodel before construction, more bedrooms than rooms) are rejected with HTTP 422;
  - valid inputs outside the training range get an estimate plus a warning.
- **Web interface.** A form for area, rooms, type, location, age and quality shows the price in USD, its 90%
  range and any warnings. It also lets the user report the real sale price or flag a wrong estimate.
- **Testing.** 24 automated tests cover valid, missing, invalid, out-of-range and inconsistent inputs, batch
  requests, feedback, the time split, leakage rules, and that the served model reproduces the training
  pipeline's predictions exactly.
- **Latency.** p50 about 9 ms and p95 about 12 ms per request on a laptop CPU.

Guide with example requests and responses: `docs/api_guide.md`.

## 6. Milestone 4 — MLOps
- **Tracking and versions.** Every candidate, the final model and every retraining are MLflow runs.
  `models/registry.json` records the champion, the previous champion and each version's status.
- **Monitoring** (`monitoring/monitor.py`) works from the API's logs and reports:
  - input drift (PSI per feature against training distributions stored with the model);
  - missing-value rates and prediction drift;
  - latency;
  - rolling MAE from reported sale prices;
  - the share of predictions users flag as wrong.
- **Demonstration.** All 2010 test properties were sent through the API with their real prices returned as
  feedback. In that batch every input PSI was 0.15 or less (stable), and live MAE matched the test MAE.
  A synthetic "new development" batch of newer, larger northern houses was then sent. It raised drift
  alerts on year built (PSI 7.9) and remodel year (PSI 8.4), and the report recommended retraining.
- **Retraining and approval** (`monitoring/retrain.py`):
  1. a challenger is trained on the training data plus the older half of the labelled feedback;
  2. it is compared with the champion on the newer half, which neither model has seen;
  3. it can only be promoted if it beats the champion by at least 2% MAE **and** a person approves.

  In the demonstration the challenger scored $14,192 against the champion's $14,131 (−0.4%), so it stayed a
  candidate and the champion was kept.
- **Rollback.** `python -m realestate.registry rollback` followed by `POST /admin/reload` (set `PYTHONPATH=src` first; see `docs/mlops_plan.md` §7).

Full policy and thresholds: `docs/mlops_plan.md`.

## 7. Limitations
- **Market and time.** One city (Ames, Iowa) and 2006–2010 nominal prices, including the housing downturn.
  The model must not be used for other markets or for current prices without retraining on local, recent,
  documented data.
- **Coverage.** Few sales in some neighbourhoods and property types, so errors there are larger.
- **Extremes.** Very expensive and very cheap houses are pulled toward the middle.
- **Simple form.** The form leaves out attributes (basement finish, exterior, porches) that would cut the
  error by about $2,000.
- **Price range.** The range assumes future errors look like past errors; its coverage fell to 86% on a
  later year.

## 8. Future work
- Updated local data, for example an Alexandria dataset with documented currency (EGP), area (m²) and
  permission, including location features such as distance to the sea or to transport.
- Quantile or conformalized-quantile models for ranges that widen for unusual houses.
- Explanations per prediction (SHAP) in the interface.
- Scheduled retraining and a monitoring dashboard on a cloud service.

## 9. Reproducibility
```bash
pip install -r requirements.txt
python run_all.py                      # data → EDA → training → evaluation → tests → monitoring → retraining check
uvicorn api.main:app --reload          # http://127.0.0.1:8000
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Random seeds are fixed (42). A full run takes about 15 minutes on a 2-core laptop (`--quick`: about 4).

## References
- De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression
  Project. *Journal of Statistics Education*, 19(3).
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD '16*.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
- Angelopoulos, A. N., & Bates, S. (2023). Conformal Prediction: A Gentle Introduction. *Foundations and
  Trends in Machine Learning*, 16(4).
- Zaharia, M. et al. (2018). Accelerating the Machine Learning Lifecycle with MLflow. *IEEE Data Eng. Bull.*
