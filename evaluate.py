"""Evaluate the champion model on the 2010 hold-out: overall metrics, residuals by price range,
property type and location, feature importance, and the largest errors.

Run:  python -m realestate.evaluate
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config as C
from .data import load_split
from .eda import BLUE, GREY, ORANGE, _save
from .metrics import interval, regression_metrics
from .registry import load_champion


def _group_table(df: pd.DataFrame, by: str, min_n: int = 1) -> pd.DataFrame:
    g = df.groupby(by, observed=True).apply(
        lambda d: pd.Series({"n": len(d), "mae": np.mean(np.abs(d.err)), "mape_pct": np.mean(np.abs(d.err) / d.y) * 100,
                             "bias": d.err.mean()}), include_groups=False)
    g["n"] = g["n"].astype(int)
    return g[g.n >= min_n]


def run() -> dict:
    model, meta = load_champion()
    train, test = load_split()
    X_te, y = test[meta["features"]], test[C.TARGET].values
    pred = model.predict(X_te)
    lo, hi = interval(pred, meta["interval"]["log_halfwidth"])
    df = test.assign(y=y, pred=pred, err=pred - y, lo=lo, hi=hi)
    overall = regression_metrics(y, pred)
    overall["interval_coverage_pct"] = float(np.mean((y >= lo) & (y <= hi)) * 100)

    # residuals by price range (quintiles of the TRUE price)
    df["price_range"] = pd.qcut(df.y, 5, labels=[f"Q{i}" for i in range(1, 6)])
    edges = df.groupby("price_range", observed=True).y.agg(["min", "max"])
    by_range = _group_table(df, "price_range")
    by_range.insert(0, "price_range_usd", [f"${a/1000:,.0f}k-${b/1000:,.0f}k" for a, b in edges.values])
    by_type = _group_table(df, "bldg_type")
    by_nb = _group_table(df, "neighborhood", min_n=5).sort_values("mape_pct", ascending=False)

    # figures
    figs = {}
    fig, ax = plt.subplots(figsize=(5.5, 5.2))
    ax.scatter(df.y / 1000, df.pred / 1000, s=10, alpha=0.6, color=BLUE)
    m = max(df.y.max(), df.pred.max()) / 1000
    ax.plot([0, m], [0, m], color=ORANGE, lw=1)
    ax.set(title="Predicted vs actual (2010 test set)", xlabel="Actual price (thousand USD)",
           ylabel="Predicted price (thousand USD)")
    figs["pred_actual"] = _save(fig, "10_predicted_vs_actual.png")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.boxplot([df.loc[df.price_range == q, "err"] / 1000 for q in by_range.index],
               tick_labels=by_range.price_range_usd, showfliers=True)
    ax.axhline(0, color=ORANGE, lw=1)
    ax.set(title="Prediction error by price range", ylabel="Predicted - actual (thousand USD)")
    plt.setp(ax.get_xticklabels(), fontsize=8)
    figs["by_range"] = _save(fig, "11_error_by_price_range.png")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(by_nb.index[::-1], by_nb.mape_pct[::-1], color=BLUE)
    ax.set(title="Mean % error by neighbourhood (test, n >= 5)", xlabel="MAPE (%)")
    figs["by_nb"] = _save(fig, "12_error_by_neighborhood.png")

    imp = permutation_importance(model, X_te, y, n_repeats=8, random_state=C.RANDOM_STATE,
                                 scoring="neg_mean_absolute_error", n_jobs=1)
    imp = pd.Series(imp.importances_mean, index=meta["features"]).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh(imp.index, imp.values, color=BLUE)
    ax.set(title="Permutation importance (increase in MAE, USD)", xlabel="MAE increase when shuffled")
    figs["importance"] = _save(fig, "13_feature_importance.png")

    comp = pd.read_csv(C.REPORTS_DIR / "model_comparison.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    piv = comp.pivot_table(index="model", columns="feature_set", values="cv_mae").sort_values("deploy")
    piv = piv.drop(index=[i for i in piv.index if i.startswith("baseline")])
    yy = np.arange(len(piv))
    ax.barh(yy - 0.2, piv["deploy"] / 1000, height=0.4, color=BLUE, label="Form features (deployed)")
    ax.barh(yy + 0.2, piv["full"] / 1000, height=0.4, color=GREY, label="All 75 features (reference)")
    ax.set_yticks(yy, piv.index)
    ax.set(title="Cross-validated MAE by model (2006-2009)", xlabel="MAE (thousand USD), lower is better")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    figs["comparison"] = _save(fig, "09_model_comparison.png")

    worst = df.assign(abs_err=np.abs(df.err)).nlargest(8, "abs_err")[
        ["pid", "neighborhood", "bldg_type", "gr_liv_area", "overall_qual", "year_built", "y", "pred", "err"]]

    result = {"overall": overall, "by_price_range": by_range.reset_index().to_dict("records"),
              "by_type": by_type.reset_index().to_dict("records"),
              "importance": imp[::-1].round(0).to_dict()}
    (C.REPORTS_DIR / "evaluation.json").write_text(json.dumps(result, indent=2, default=str))
    _write_report(meta, overall, by_range, by_type, by_nb, worst, imp, comp, figs)
    return result


def _fmt(df: pd.DataFrame) -> str:
    out = df.copy()
    for c in ["mae", "bias"]:
        if c in out:
            out[c] = out[c].map(lambda v: f"${v:,.0f}")
    if "mape_pct" in out:
        out["mape_pct"] = out["mape_pct"].map(lambda v: f"{v:.1f}%")
    return out.to_markdown()


def _write_report(meta, o, by_range, by_type, by_nb, worst, imp, comp, figs):
    base = meta["test_metrics_median_baseline"]
    full = meta["test_metrics_full_feature_reference"]
    cmp = comp[["model", "feature_set", "cv_mae", "cv_rmse", "cv_r2", "cv_mape_pct", "seconds"]].copy()
    for c in ["cv_mae", "cv_rmse"]:
        cmp[c] = cmp[c].map(lambda v: f"${v:,.0f}")
    cmp["cv_r2"] = cmp["cv_r2"].map(lambda v: f"{v:.3f}")
    cmp["cv_mape_pct"] = cmp["cv_mape_pct"].map(lambda v: f"{v:.1f}%")
    w = worst.copy()
    for c in ["y", "pred", "err"]:
        w[c] = w[c].map(lambda v: f"${v:,.0f}")
    md = f"""# Evaluation Report — model {meta['version']} ({meta['model_name']})

The deployed model was chosen by 5-fold cross-validation on 2006–2009 sales and then scored **once** on the
2010 hold-out ({o['n']} sales). All money values are US dollars.

## Headline (2010 hold-out)
| Metric | Deployed model | Median-price baseline | All-features reference ({full['model']}) |
| --- | --- | --- | --- |
| MAE | ${o['mae']:,.0f} | ${base['mae']:,.0f} | ${full['mae']:,.0f} |
| RMSE | ${o['rmse']:,.0f} | ${base['rmse']:,.0f} | ${full['rmse']:,.0f} |
| Median absolute error | ${o['median_ae']:,.0f} | ${base['median_ae']:,.0f} | ${full['median_ae']:,.0f} |
| MAPE | {o['mape_pct']:.1f}% | {base['mape_pct']:.1f}% | {full['mape_pct']:.1f}% |
| Predictions within 10% | {o['within_10pct']:.0f}% | {base['within_10pct']:.0f}% | {full['within_10pct']:.0f}% |
| R² (secondary) | {o['r2']:.3f} | {base['r2']:.3f} | {full['r2']:.3f} |
| Mean bias (pred − actual) | ${o['bias']:,.0f} | ${base['bias']:,.0f} | ${full['bias']:,.0f} |

The deployed model cuts the baseline's error by {100 * (1 - o['mae'] / base['mae']):.0f}%. Using all 75 recorded
attributes instead of the 17 a user can enter lowers MAE by ${o['mae'] - full['mae']:,.0f}; that is the price of a
simple form.

**Price range.** The API shows a 90% range of {meta['interval']['relative_low']:.2f}× to
{meta['interval']['relative_high']:.2f}× the estimate (split-conformal, from cross-validation residuals). On the
2010 test set it contained the true price for {o['interval_coverage_pct']:.1f}% of houses. Coverage below 90% is
expected when the market moves after the training period.

![]({figs['pred_actual']})

## Model comparison (cross-validation, training years only)
![]({figs['comparison']})

{cmp.to_markdown(index=False)}

## Residuals by price range
{_fmt(by_range)}

![]({figs['by_range']})

## Residuals by property type
{_fmt(by_type)}

## Residuals by neighbourhood (n ≥ 5 test sales)
{_fmt(by_nb)}

![]({figs['by_nb']})

## What drives the predictions
Permutation importance on the test set (MAE increase in USD when one input is shuffled):
{', '.join(f'{k} (${v:,.0f})' for k, v in list(imp[::-1].items())[:6])}.

![]({figs['importance']})

## Largest errors
{w.to_markdown(index=False)}

These are mostly houses at the ends of the price range or with unusual size and quality combinations;
the model, trained mostly on mid-priced single-family homes, pulls their estimates toward the middle.

## Limitations
- Prices are nominal 2006–2010 US dollars in one city (Ames, Iowa). The model is not valid for other
  markets or for today's prices without retraining on local, recent data.
- The estimate comes from historical sales, not a formal valuation.
- Neighbourhoods with few sales and atypical properties (very large, very old, duplexes) have wider errors.
"""
    (C.REPORTS_DIR / "evaluation_report.md").write_text(md)


if __name__ == "__main__":
    print(json.dumps(run()["overall"], indent=2))
