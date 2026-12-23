"""Regression metrics in dollars, the conformal interval, and reference statistics for drift checks."""
from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "median_ae": float(np.median(np.abs(err))),
        "mape_pct": float(np.mean(np.abs(err) / y_true) * 100),
        "within_10pct": float(np.mean(np.abs(err) / y_true <= 0.10) * 100),
        "r2": 1 - ss_res / ss_tot,
        "bias": float(np.mean(err)),
        "n": int(len(y_true)),
    }


def conformal_log_halfwidth(y_true, y_oof_pred, coverage: float) -> float:
    """Split-conformal half-width in log space from out-of-fold predictions.
    Interval = [pred * exp(-q), pred * exp(q)]; valid when future data resemble the calibration data."""
    scores = np.abs(np.log(np.asarray(y_true)) - np.log(np.asarray(y_oof_pred)))
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * coverage) / n)
    return float(np.quantile(scores, level, method="higher"))


def interval(pred, q: float):
    pred = np.asarray(pred, float)
    return pred * np.exp(-q), pred * np.exp(q)


def reference_stats(X: pd.DataFrame, numeric: list[str], categorical: list[str]) -> dict:
    """Distribution summary of the training inputs, stored with the model for drift monitoring."""
    ref = {"numeric": {}, "categorical": {}, "missing_rate": {}}
    for c in numeric:
        s = X[c].dropna()
        edges = np.unique(np.quantile(s, np.linspace(0, 1, 11)))
        counts = np.histogram(np.clip(s, edges[0], edges[-1]), bins=edges)[0]
        ref["numeric"][c] = {"edges": edges.tolist(), "props": (counts / counts.sum()).tolist(),
                             "mean": float(s.mean()), "std": float(s.std()),
                             "min": float(s.min()), "max": float(s.max())}
    for c in categorical:
        ref["categorical"][c] = X[c].fillna("None").value_counts(normalize=True).to_dict()
    for c in numeric + categorical:
        ref["missing_rate"][c] = float(X[c].isna().mean())
    return ref


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    """Population Stability Index. < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift."""
    e = np.clip(np.asarray(expected, float), eps, None)
    a = np.clip(np.asarray(actual, float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))
