# Real Estate Price Prediction System

AI Platforms course, Project 4. This system estimates a residential property's sale price from its size,
rooms, age, quality, location and type. It covers the whole course workflow:

1. data and EDA;
2. model comparison;
3. a REST API and web form;
4. MLOps (MLflow tracking, versioning, monitoring, drift checks, retraining and rollback);
5. a technical report.

**Result on unseen 2010 sales:** mean error **$14,169 (8.1%)**, versus $52,204 for a median-price baseline.
Each estimate comes with a 90% price range.

![Web interface](reports/figures/30_web_interface.png)

## Quick start (laptop, Python 3.10+)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python run_all.py                 # rebuilds everything from the raw CSV (~15 min; --quick ~4 min)
uvicorn api.main:app --reload     # web form: http://127.0.0.1:8000   API docs: http://127.0.0.1:8000/docs
```
The trained model is already included in `models/`, so you can start the API straight away without running
`run_all.py`. It was saved with scikit-learn 1.9.1 and XGBoost 3.4.1 (pinned in `requirements.txt`). If you
install other versions, run `python run_all.py` once to rebuild the model with them.

Before any `python -m realestate...` command, run this once in the terminal, from the project folder:
```bash
export PYTHONPATH=src                 # macOS/Linux
# $env:PYTHONPATH="src"               # Windows PowerShell
```

See the experiments in MLflow:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://127.0.0.1:5000
```
Run metrics and parameters show on any machine. Run `python run_all.py` once on your laptop if you also want
the stored model artifacts to open from the MLflow UI, because the included database points to the folder it
was created in.

## Project layout
```
data/raw/ames_housing.csv        original dataset (2,930 sales, 82 columns)
data/processed/                  train.csv (2006-2009), test.csv (2010), split_summary.json
src/realestate/
  config.py                      target definition, scope rules, feature lists, paths
  data.py                        cleaning, scope filters, time-based split
  eda.py                         EDA figures and reports/eda_report.md
  features.py                    feature engineering + preprocessing pipeline (shared by training and API)
  train.py                       baselines + 6 models x 2 feature sets, CV tuning, MLflow logging, final fit
  evaluate.py                    test metrics, residuals by price range / type / neighbourhood, importance
  metrics.py                     metrics, conformal price range, drift statistics (PSI)
  registry.py                    model versions, champion, promotion, rollback
api/
  main.py, schemas.py            FastAPI service with input validation and prediction logging
  static/index.html              web interface
monitoring/
  simulate_traffic.py            sends real 2010 sales (+ a synthetic drift scenario) through the API
  monitor.py                     drift, latency, accuracy and alert report
  retrain.py                     champion vs challenger retraining with approval gate
tests/                           24 tests: API inputs, leakage rules, split, train/serve consistency
models/                          v1 (champion), registry.json
reports/                         final_report.md, eda_report.md, evaluation_report.md,
                                 monitoring_report.md, figures/, json results
docs/                            data_dictionary.md, api_guide.md, mlops_plan.md
mlflow.db                        MLflow tracking database
```

## Deliverables checklist (course booklet)
| Required | Where |
| --- | --- |
| Problem definition and target | `reports/final_report.md` §1, `docs/data_dictionary.md` |
| Dataset source, licence, data dictionary, preprocessing | `docs/data_dictionary.md`, `src/realestate/data.py`, `features.py` |
| EDA and reproducible data preparation | `reports/eda_report.md`, `python -m realestate.data` / `realestate.eda` |
| Leakage-aware split | Time split (2006–09 train, 2010 test), `data/processed/split_summary.json`, tests |
| Baseline and candidate models, tuning, residual analysis | `reports/evaluation_report.md`, `reports/model_comparison.csv` |
| Saved preprocessing + model pipeline | `models/v1/model.joblib` (+ MLflow `ames-price-model`) |
| REST API, input schema, interface, tests of bad inputs | `api/`, `docs/api_guide.md`, `tests/test_api.py` |
| Experiment tracking and registry | `mlflow.db`, `models/registry.json` |
| Monitoring, drift and retraining policy, rollback | `monitoring/`, `reports/monitoring_report.md`, `docs/mlops_plan.md` |
| Final report and reproducibility guide | `reports/final_report.md`, this README |

## Final acceptance checklist
| # | Check | Evidence |
| --- | --- | --- |
| 1 | Source, licence, labels and features documented | `docs/data_dictionary.md` |
| 2 | Split justified, leakage addressed | Report §2, `tests/test_pipeline.py` |
| 3 | Final metrics from held-out data, with limitations | `reports/evaluation_report.md`, report §4 and §7 |
| 4 | Same preprocessing in training and inference | One saved pipeline; `test_saved_model_reproduces_training_predictions` |
| 5 | API and web interface demonstrated | `uvicorn api.main:app`, screenshots in `reports/figures/30–31` |
| 6 | Experiments, versions, monitoring, retraining | MLflow, registry, `monitoring/`, `docs/mlops_plan.md` |
| 7 | Live demo | Run the web form; see "Demo script" below |

## Demo script (5 minutes)
1. `uvicorn api.main:app --reload` and open http://127.0.0.1:8000.
2. Estimate the default house in College Creek → about $185,900 (range $157,900–$218,900).
3. Change the living area to 7000 and the year built to 2025 → the estimate is shown with "outside the training
   range" warnings.
4. Open http://127.0.0.1:8000/docs and send an invalid request (quality 11) → HTTP 422.
5. `mlflow ui --backend-store-uri sqlite:///mlflow.db` → show the 14 compared runs and the final run.
6. Open `reports/monitoring_report.md` → the drift alert raised by the synthetic new-development batch, and the
   retraining decision in `reports/retraining_result.json`.

## Important note
The estimates come from 2006–2010 sales in Ames, Iowa, in nominal US dollars. They are not formal valuations
or current prices, and the model must be retrained on local, recent data before use in another market.

## Data citation
De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project.
*Journal of Statistics Education*, 19(3).
