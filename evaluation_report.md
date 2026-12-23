# Evaluation Report — model v1 (xgboost)

The deployed model was chosen by 5-fold cross-validation on 2006–2009 sales and then scored **once** on the
2010 hold-out (314 sales). All money values are US dollars.

## Headline (2010 hold-out)
| Metric | Deployed model | Median-price baseline | All-features reference (xgboost) |
| --- | --- | --- | --- |
| MAE | $14,169 | $52,204 | $12,161 |
| RMSE | $21,207 | $75,066 | $18,251 |
| Median absolute error | $10,389 | $38,250 | $8,612 |
| MAPE | 8.1% | 30.3% | 7.1% |
| Predictions within 10% | 74% | 19% | 80% |
| R² (secondary) | 0.918 | -0.028 | 0.939 |
| Mean bias (pred − actual) | $-1,525 | $-12,362 | $-1,490 |

The deployed model cuts the baseline's error by 73%. Using all 75 recorded
attributes instead of the 17 a user can enter lowers MAE by $2,008; that is the price of a
simple form.

**Price range.** The API shows a 90% range of 0.85× to
1.18× the estimate (split-conformal, from cross-validation residuals). On the
2010 test set it contained the true price for 86.3% of houses. Coverage below 90% is
expected when the market moves after the training period.

![](figures/10_predicted_vs_actual.png)

## Model comparison (cross-validation, training years only)
![](figures/09_model_comparison.png)

| model                  | feature_set   | cv_mae   | cv_rmse   |   cv_r2 | cv_mape_pct   |   seconds |
|:-----------------------|:--------------|:---------|:----------|--------:|:--------------|----------:|
| xgboost                | full          | $11,735  | $18,344   |   0.946 | 6.4%          |      72.5 |
| ridge                  | full          | $11,858  | $17,907   |   0.949 | 6.5%          |      10.4 |
| lasso                  | full          | $11,905  | $17,980   |   0.948 | 6.5%          |     104.9 |
| linear_regression      | full          | $12,095  | $18,177   |   0.947 | 6.6%          |       0.6 |
| hist_gradient_boosting | full          | $12,172  | $18,868   |   0.943 | 6.6%          |     259.3 |
| random_forest          | full          | $14,049  | $21,877   |   0.923 | 7.7%          |     107.8 |
| xgboost                | deploy        | $14,365  | $21,760   |   0.924 | 7.9%          |      32.8 |
| hist_gradient_boosting | deploy        | $14,735  | $21,959   |   0.923 | 8.1%          |      94.6 |
| ridge                  | deploy        | $14,856  | $21,317   |   0.927 | 8.2%          |       3.5 |
| lasso                  | deploy        | $14,868  | $21,318   |   0.927 | 8.2%          |      26.1 |
| linear_regression      | deploy        | $14,883  | $21,389   |   0.927 | 8.2%          |       0.2 |
| random_forest          | deploy        | $15,380  | $23,353   |   0.913 | 8.4%          |      45.9 |
| baseline_median        | deploy        | $56,494  | $81,329   |  -0.061 | 30.5%         |       0.1 |
| baseline_mean          | deploy        | $58,709  | $78,963   |  -0     | 35.3%         |       0.2 |

## Residuals by price range
| price_range   | price_range_usd   |   n | mae     | mape_pct   | bias    |
|:--------------|:------------------|----:|:--------|:-----------|:--------|
| Q1            | $55k-$126k        |  64 | $10,840 | 11.0%      | $4,032  |
| Q2            | $127k-$148k       |  64 | $8,252  | 6.1%       | $-30    |
| Q3            | $149k-$178k       |  60 | $11,195 | 6.9%       | $-2,812 |
| Q4            | $179k-$221k       |  63 | $16,417 | 8.3%       | $893    |
| Q5            | $222k-$612k       |  63 | $24,145 | 8.1%       | $-9,881 |

![](figures/11_error_by_price_range.png)

## Residuals by property type
| bldg_type   |   n | mae     | mape_pct   | bias    |
|:------------|----:|:--------|:-----------|:--------|
| 1Fam        | 249 | $15,170 | 8.3%       | $-2,270 |
| 2fmCon      |   7 | $12,037 | 13.7%      | $5,944  |
| Duplex      |  14 | $12,041 | 7.9%       | $-3,315 |
| Twnhs       |  13 | $5,292  | 3.8%       | $-229   |
| TwnhsE      |  31 | $11,289 | 6.9%       | $3,036  |

## Residuals by neighbourhood (n ≥ 5 test sales)
| neighborhood   |   n | mae     | mape_pct   | bias     |
|:---------------|----:|:--------|:-----------|:---------|
| IDOTRR         |   5 | $12,939 | 16.4%      | $-2,643  |
| SWISU          |  10 | $14,877 | 11.9%      | $5,708   |
| Crawfor        |   7 | $28,060 | 10.7%      | $-7,328  |
| Edwards        |  18 | $12,142 | 10.2%      | $3,089   |
| BrkSide        |  10 | $11,243 | 10.0%      | $4,139   |
| Sawyer         |  21 | $11,656 | 9.0%       | $1,427   |
| NWAmes         |  10 | $16,945 | 8.7%       | $-3,788  |
| SawyerW        |  18 | $13,738 | 8.7%       | $2,010   |
| NridgHt        |  15 | $29,667 | 8.6%       | $-3,953  |
| OldTown        |  24 | $11,330 | 8.3%       | $-3,591  |
| NAmes          |  51 | $12,642 | 7.9%       | $-1,360  |
| Mitchel        |  17 | $12,814 | 7.3%       | $-3,691  |
| Timber         |   8 | $14,217 | 7.2%       | $9,282   |
| Gilbert        |  15 | $12,523 | 7.1%       | $-2,157  |
| ClearCr        |   8 | $18,628 | 6.7%       | $-17,400 |
| Somerst        |  21 | $15,269 | 6.6%       | $-6,267  |
| MeadowV        |   7 | $5,455  | 6.4%       | $3,223   |
| CollgCr        |  21 | $12,868 | 6.3%       | $-3,500  |
| NoRidge        |  10 | $18,190 | 6.0%       | $-4,312  |
| StoneBr        |   6 | $16,918 | 5.2%       | $-9,908  |

![](figures/12_error_by_neighborhood.png)

## What drives the predictions
Permutation importance on the test set (MAE increase in USD when one input is shuffled):
gr_liv_area ($14,356), overall_qual ($8,696), total_bsmt_sf ($6,008), lot_area ($3,366), year_built ($2,762), year_remod_add ($1,372).

![](figures/13_feature_importance.png)

## Largest errors
|       pid | neighborhood   | bldg_type   |   gr_liv_area |   overall_qual |   year_built | y        | pred     | err       |
|----------:|:---------------|:------------|--------------:|---------------:|-------------:|:---------|:---------|:----------|
| 528150070 | NridgHt        | 1Fam        |          2364 |              9 |         2009 | $611,657 | $447,292 | $-164,365 |
| 535125010 | NAmes          | 1Fam        |          2207 |              7 |         1970 | $180,000 | $267,690 | $87,690   |
| 905109130 | ClearCr        | 1Fam        |          2260 |              7 |         1996 | $328,000 | $253,683 | $-74,317  |
| 533130130 | NoRidge        | 1Fam        |          2349 |              8 |         1993 | $362,500 | $291,101 | $-71,399  |
| 528480090 | Somerst        | 1Fam        |          1468 |              6 |         2005 | $271,500 | $203,110 | $-68,390  |
| 528138020 | NridgHt        | 1Fam        |          1822 |              8 |         2005 | $259,000 | $327,192 | $68,192   |
| 527216070 | StoneBr        | 1Fam        |          3279 |              8 |         2003 | $538,000 | $480,890 | $-57,110  |
| 909428280 | Crawfor        | 1Fam        |          1902 |              7 |         1959 | $335,000 | $278,985 | $-56,015  |

These are mostly houses at the ends of the price range or with unusual size and quality combinations;
the model, trained mostly on mid-priced single-family homes, pulls their estimates toward the middle.

## Limitations
- Prices are nominal 2006–2010 US dollars in one city (Ames, Iowa). The model is not valid for other
  markets or for today's prices without retraining on local, recent data.
- The estimate comes from historical sales, not a formal valuation.
- Neighbourhoods with few sales and atypical properties (very large, very old, duplexes) have wider errors.
