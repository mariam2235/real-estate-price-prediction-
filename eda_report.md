# Exploratory Data Analysis — Ames Housing

All statistics are computed on the **training set (sales 2006–2009)** unless stated. The 2010 test set is
not inspected beyond its row count, so no modelling decision is taken from it.

## Scope applied
| Step | Rows |
| --- | --- |
| Raw file | 2930 |
| Removed: non-residential zoning (commercial, industrial, agricultural) | 29 |
| Removed: non-market sales (foreclosure, family, adjoining land, allocation) | 259 |
| Removed: living area > 4,000 sq ft (De Cock, 2011) | 4 |
| **In scope** | **2638** |

Sales per year: {2006: 545, 2007: 639, 2008: 555, 2009: 585, 2010: 314}. The 2010 file stops in July.

## Target: sale price (USD)
Median $166,000, mean $185,874, range $35,000 – $625,000.
The price is right-skewed (skew 1.57); its logarithm is close to symmetric (skew 0.23),
so models learn log(price) and errors are reported back in dollars.
32 houses are price outliers by the IQR rule on log price; they are genuine sales and are kept.

![](figures/01_price_distribution.png)

## Size and outliers
![](figures/02_price_vs_area.png)

## Location coverage
28 neighbourhoods. Neighbourhoods with fewer than 10 training sales:
Blueste, Landmrk, Greens, GrnHill — predictions there are less reliable, and the
one-hot encoder groups such rare categories together.

![](figures/03_price_by_neighborhood.png)

## Property type and quality
Counts by type: {'1Fam': 1942, 'TwnhsE': 193, 'Twnhs': 81, 'Duplex': 64, '2fmCon': 44}. Single-family homes dominate, so errors for duplexes and
two-family conversions are reported separately in the evaluation.

![](figures/04_price_by_type.png)
![](figures/05_price_by_quality.png)

## Correlations
Strongest positive correlations with log(price): overall_qual (0.836), gr_liv_area (0.745), garage_cars (0.696), garage_area (0.681), total_bsmt_sf (0.668), first_flr_sf (0.644), year_built (0.612), full_bath (0.601).

![](figures/06_correlations.png)

## Missing values
Most "missing" values mean the feature is absent (no pool, no alley, no fence, no garage) and are filled
with "None" or 0 by a fixed rule. Truly unknown values (mainly `lot_frontage`) are imputed with the training
median inside the model pipeline. Top missing shares (raw): {'pool_qc': 99.6, 'misc_feature': 96.4, 'alley': 93.2, 'fence': 80.5, 'mas_vnr_type': 60.6, 'fireplace_qu': 48.5, 'lot_frontage': 16.7, 'garage_qual': 5.4, 'garage_cond': 5.4, 'garage_yr_blt': 5.4}.

![](figures/07_missing_values.png)

## Market time
Sales span the 2007–2009 housing downturn. The model is trained on 2006–2009 and tested on 2010, so the test
score includes the effect of predicting a later market.

![](figures/08_price_over_time.png)

## Duplicates
Exact duplicate rows (ignoring IDs): 0. Each property ID appears once.
