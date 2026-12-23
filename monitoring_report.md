# Monitoring Report — model v1

Window: all logged traffic. Predictions logged: **514**.

## Status
- **Input drift: year_remod_add PSI 0.75 > 0.25**
- **Input drift: year_built PSI 0.55 > 0.25**

Retraining recommended: **yes** (policy in docs/mlops_plan.md).

## Service
| Metric | Value | Alert above |
| --- | --- | --- |
| Latency p50 | 9.2 ms | |
| Latency p95 | 12.0 ms | 200 ms |
| Predictions with an input warning | 16.7% | |
| Prediction distribution PSI | 0.145 | 0.25 |
| Mean predicted price | $215,305 | |

## Accuracy from reported sale prices
| Metric | Live | At release (test) |
| --- | --- | --- |
| MAE | $14,169 | $14,169 |
| RMSE | $21,207 | |
| MAPE | 8.1% | |
| Labelled predictions | 314 | |
| Flagged as wrong | 0 | |

Live MAE is +0.0% versus the test MAE at release.

![](figures/21_rolling_mae.png)

## Input drift against the training data
PSI below 0.1 is stable, 0.1–0.25 is worth watching, above 0.25 is a major shift.

![](figures/20_input_drift_psi.png)

| feature        | type        |   psi | status   |   train_mean |   live_mean | missing_rate   |
|:---------------|:------------|------:|:---------|-------------:|------------:|:---------------|
| year_remod_add | numeric     | 0.754 | ALERT    |       1985.6 |      1994.5 | 0.0%           |
| year_built     | numeric     | 0.553 | ALERT    |       1973.2 |      1986.4 | 0.0%           |
| neighborhood   | categorical | 0.213 | watch    |              |             | 0.0%           |
| gr_liv_area    | numeric     | 0.168 | watch    |       1507   |      1728.5 | 0.0%           |
| overall_qual   | numeric     | 0.108 | watch    |          6.2 |         6.7 | 0.0%           |
| house_style    | categorical | 0.067 | stable   |              |             | 0.0%           |
| kitchen_qual   | categorical | 0.038 | stable   |              |             | 0.0%           |
| totrms_abvgrd  | numeric     | 0.035 | stable   |          6.4 |         6.5 | 0.0%           |
| lot_area       | numeric     | 0.026 | stable   |      10128.8 |      9837.8 | 0.0%           |
| total_bsmt_sf  | numeric     | 0.022 | stable   |       1057.8 |      1105   | 0.0%           |
| garage_cars    | numeric     | 0.021 | stable   |          1.8 |         1.8 | 0.0%           |
| half_bath      | numeric     | 0.019 | stable   |          0.4 |         0.5 | 0.0%           |
| full_bath      | numeric     | 0.01  | stable   |          1.6 |         1.6 | 0.0%           |
| bldg_type      | categorical | 0.01  | stable   |              |             | 0.0%           |
| bedroom_abvgr  | numeric     | 0.008 | stable   |          2.8 |         2.9 | 0.0%           |
| fireplaces     | numeric     | 0.003 | stable   |          0.6 |         0.6 | 0.0%           |
| central_air    | categorical | 0.001 | stable   |              |             | 0.0%           |

## Drift by traffic batch (PSI)
| Batch | year_remod_add | year_built | gr_liv_area | overall_qual | neighborhood | garage_cars |
| --- | --- | --- | --- | --- | --- | --- |
| 2010_sales | 0.039 | 0.033 | 0.022 | 0.018 | 0.150 | 0.035 |
| new_development | 8.367 | 7.882 | 1.397 | 1.108 | 1.062 | 0.176 |
