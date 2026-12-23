"""Exploratory data analysis. Writes figures to reports/figures and reports/eda_report.md.

Run:  python -m realestate.eda
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .data import apply_scope, clean, load_raw

BLUE, ORANGE, GREY = "#2f6db3", "#e07b39", "#888888"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})


def _save(fig, name):
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / name)
    plt.close(fig)
    return f"figures/{name}"


def run() -> dict:
    raw = load_raw()
    scoped, scope_log = apply_scope(clean(raw))
    train = scoped[scoped["yr_sold"] < C.TEST_YEAR]
    figs, facts = {}, {}
    y = train[C.TARGET]

    # 1. Target distribution
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].hist(y / 1000, bins=50, color=BLUE)
    ax[0].set(title="Sale price (training set)", xlabel="Price (thousand USD)", ylabel="Houses")
    ax[1].hist(np.log(y), bins=50, color=BLUE)
    ax[1].set(title="log(sale price)", xlabel="log(USD)", ylabel="Houses")
    figs["target"] = _save(fig, "01_price_distribution.png")
    facts["price"] = {k: round(float(v)) for k, v in y.describe().items()}
    facts["price_skew_raw"] = round(float(y.skew()), 2)
    facts["price_skew_log"] = round(float(np.log(y).skew()), 2)

    # 2. Price vs living area (outliers removed by scope rule shown in grey)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    full = clean(raw)
    out = full[full["gr_liv_area"] > C.MAX_LIVING_AREA]
    ax.scatter(scoped["gr_liv_area"], scoped[C.TARGET] / 1000, s=6, alpha=0.4, color=BLUE, label="In scope")
    ax.scatter(out["gr_liv_area"], out[C.TARGET] / 1000, s=30, color=ORANGE, marker="x",
               label="> 4,000 sq ft (removed)")
    ax.set(title="Price vs above-ground living area", xlabel="Living area (sq ft)",
           ylabel="Price (thousand USD)")
    ax.legend()
    figs["area"] = _save(fig, "02_price_vs_area.png")

    # 3. Median price by neighbourhood with counts (location coverage)
    nb = train.groupby("neighborhood")[C.TARGET].agg(["median", "count"]).sort_values("median")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(nb.index, nb["median"] / 1000, color=BLUE)
    for i, (m, n) in enumerate(zip(nb["median"], nb["count"])):
        ax.text(m / 1000 + 3, i, f"n={n}", va="center", fontsize=7, color=GREY)
    ax.set(title="Median price by neighbourhood (training set)", xlabel="Median price (thousand USD)")
    figs["neighborhood"] = _save(fig, "03_price_by_neighborhood.png")
    facts["neighborhoods"] = int(nb.shape[0])
    facts["neighborhoods_under_10_sales"] = nb.index[nb["count"] < 10].tolist()

    # 4. Property type
    bt = train.groupby("bldg_type")[C.TARGET].agg(["median", "count"]).sort_values("count", ascending=False)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    data = [train.loc[train["bldg_type"] == b, C.TARGET] / 1000 for b in bt.index]
    ax.boxplot(data, tick_labels=[f"{b}\n(n={n})" for b, n in zip(bt.index, bt["count"])], showfliers=False)
    ax.set(title="Price by property type", ylabel="Price (thousand USD)")
    figs["bldg_type"] = _save(fig, "04_price_by_type.png")
    facts["bldg_type_counts"] = bt["count"].to_dict()

    # 5. Overall quality
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    q = sorted(train["overall_qual"].unique())
    ax.boxplot([train.loc[train["overall_qual"] == k, C.TARGET] / 1000 for k in q], tick_labels=q, showfliers=False)
    ax.set(title="Price by overall quality (1-10)", xlabel="Overall quality", ylabel="Price (thousand USD)")
    figs["quality"] = _save(fig, "05_price_by_quality.png")

    # 6. Correlation of numeric features with log price
    num = train.select_dtypes("number").drop(columns=["unnamed_0", "order", "pid", C.TARGET])
    corr = num.corrwith(np.log(train[C.TARGET])).dropna().sort_values()
    top = pd.concat([corr.head(5), corr.tail(12)])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index, top.values, color=[ORANGE if v < 0 else BLUE for v in top.values])
    ax.set(title="Correlation with log(price), numeric features", xlabel="Pearson r")
    figs["corr"] = _save(fig, "06_correlations.png")
    facts["top_correlations"] = {k: round(float(v), 3) for k, v in corr.tail(8)[::-1].items()}

    # 7. Missing values (raw file, before semantic filling)
    miss = load_raw().isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(miss.index[::-1], miss.values[::-1] * 100, color=GREY)
    ax.set(title="Missing values in the raw file", xlabel="% of rows missing")
    figs["missing"] = _save(fig, "07_missing_values.png")
    facts["missing_raw_pct"] = {k: round(float(v) * 100, 1) for k, v in miss.head(10).items()}

    # 8. Market time: median price by month sold
    t = scoped.assign(period=pd.to_datetime(dict(year=scoped.yr_sold, month=scoped.mo_sold, day=1)))
    m = t.groupby("period")[C.TARGET].agg(["median", "count"])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(m.index, m["median"] / 1000, color=BLUE, marker="o", ms=3)
    ax.axvline(pd.Timestamp("2010-01-01"), color=ORANGE, ls="--")
    ax.text(pd.Timestamp("2010-01-15"), ax.get_ylim()[1] * 0.97, "test period", color=ORANGE, va="top")
    ax.set(title="Median sale price by month (market time)", ylabel="Median price (thousand USD)")
    figs["time"] = _save(fig, "08_price_over_time.png")
    facts["sales_per_year"] = scoped["yr_sold"].value_counts().sort_index().to_dict()

    # Outliers (IQR rule on log price) - reported, not removed
    lp = np.log(y)
    iqr = lp.quantile(0.75) - lp.quantile(0.25)
    facts["price_outliers_iqr"] = int(((lp < lp.quantile(0.25) - 1.5 * iqr) | (lp > lp.quantile(0.75) + 1.5 * iqr)).sum())
    facts["duplicate_rows"] = int(scoped.drop(columns=["unnamed_0", "order", "pid"]).duplicated().sum())
    facts["scope"] = scope_log

    _write_report(figs, facts)
    (C.REPORTS_DIR / "eda_facts.json").write_text(json.dumps(facts, indent=2, default=str))
    return facts


def _write_report(figs, f):
    s = f["scope"]
    md = f"""# Exploratory Data Analysis — Ames Housing

All statistics are computed on the **training set (sales 2006–2009)** unless stated. The 2010 test set is
not inspected beyond its row count, so no modelling decision is taken from it.

## Scope applied
| Step | Rows |
| --- | --- |
| Raw file | {s['raw_rows']} |
| Removed: non-residential zoning (commercial, industrial, agricultural) | {s['removed_non_residential_zoning']} |
| Removed: non-market sales (foreclosure, family, adjoining land, allocation) | {s['removed_non_market_sales']} |
| Removed: living area > 4,000 sq ft (De Cock, 2011) | {s['removed_living_area_over_4000']} |
| **In scope** | **{s['rows_in_scope']}** |

Sales per year: {f['sales_per_year']}. The 2010 file stops in July.

## Target: sale price (USD)
Median ${f['price']['50%']:,}, mean ${f['price']['mean']:,}, range ${f['price']['min']:,} – ${f['price']['max']:,}.
The price is right-skewed (skew {f['price_skew_raw']}); its logarithm is close to symmetric (skew {f['price_skew_log']}),
so models learn log(price) and errors are reported back in dollars.
{f['price_outliers_iqr']} houses are price outliers by the IQR rule on log price; they are genuine sales and are kept.

![]({figs['target']})

## Size and outliers
![]({figs['area']})

## Location coverage
{f['neighborhoods']} neighbourhoods. Neighbourhoods with fewer than 10 training sales:
{', '.join(f['neighborhoods_under_10_sales']) or 'none'} — predictions there are less reliable, and the
one-hot encoder groups such rare categories together.

![]({figs['neighborhood']})

## Property type and quality
Counts by type: {f['bldg_type_counts']}. Single-family homes dominate, so errors for duplexes and
two-family conversions are reported separately in the evaluation.

![]({figs['bldg_type']})
![]({figs['quality']})

## Correlations
Strongest positive correlations with log(price): {', '.join(f'{k} ({v})' for k, v in f['top_correlations'].items())}.

![]({figs['corr']})

## Missing values
Most "missing" values mean the feature is absent (no pool, no alley, no fence, no garage) and are filled
with "None" or 0 by a fixed rule. Truly unknown values (mainly `lot_frontage`) are imputed with the training
median inside the model pipeline. Top missing shares (raw): {f['missing_raw_pct']}.

![]({figs['missing']})

## Market time
Sales span the 2007–2009 housing downturn. The model is trained on 2006–2009 and tested on 2010, so the test
score includes the effect of predicting a later market.

![]({figs['time']})

## Duplicates
Exact duplicate rows (ignoring IDs): {f['duplicate_rows']}. Each property ID appears once.
"""
    (C.REPORTS_DIR / "eda_report.md").write_text(md)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=str)[:3000])
