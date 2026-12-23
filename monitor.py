"""Monitoring report from the API's logs.

Reads logs/predictions.jsonl (every prediction) and logs/feedback.jsonl (real sale prices and
"wrong result" flags), compares live inputs with the training reference stored with the model,
and writes reports/monitoring_report.md, reports/monitoring.json and figures.

Run:  python monitoring/monitor.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from realestate import config as C
from realestate.eda import BLUE, ORANGE, _save
from realestate.metrics import psi, regression_metrics
from realestate.registry import load_champion

LOG_DIR = Path(os.environ.get("REALESTATE_LOG_DIR", C.LOGS_DIR))

# Alert thresholds (documented in docs/mlops_plan.md)
PSI_WARN, PSI_ALERT = 0.10, 0.25
MISSING_ALERT = 0.05
LATENCY_P95_ALERT_MS = 200
MAE_DEGRADATION_ALERT = 0.20      # rolling MAE more than 20% above the model's test MAE
FLAG_RATE_ALERT = 0.05


def _read_jsonl(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(l) for l in path.open() if l.strip()])


def feature_drift(inputs: pd.DataFrame, ref: dict) -> pd.DataFrame:
    rows = []
    for c, r in ref["numeric"].items():
        s = inputs[c].dropna()
        edges = np.array(r["edges"])
        counts = np.histogram(np.clip(s, edges[0], edges[-1]), bins=edges)[0]
        actual = counts / max(counts.sum(), 1)
        rows.append({"feature": c, "type": "numeric", "psi": psi(r["props"], actual),
                     "train_mean": r["mean"], "live_mean": float(s.mean()),
                     "missing_rate": float(inputs[c].isna().mean())})
    for c, props in ref["categorical"].items():
        cats = sorted(set(props) | set(inputs[c].dropna().unique()))
        live = inputs[c].value_counts(normalize=True)
        rows.append({"feature": c, "type": "categorical",
                     "psi": psi([props.get(k, 0) for k in cats], [live.get(k, 0) for k in cats]),
                     "train_mean": None, "live_mean": None, "missing_rate": float(inputs[c].isna().mean())})
    df = pd.DataFrame(rows).sort_values("psi", ascending=False)
    df["status"] = np.where(df.psi > PSI_ALERT, "ALERT", np.where(df.psi > PSI_WARN, "watch", "stable"))
    return df


def run(window_label: str = "all logged traffic") -> dict:
    _, meta = load_champion()
    preds = _read_jsonl(LOG_DIR / "predictions.jsonl")
    fb = _read_jsonl(LOG_DIR / "feedback.jsonl")
    if preds.empty:
        raise SystemExit(f"No predictions logged in {LOG_DIR}. Use the API or run monitoring/simulate_traffic.py.")
    preds["timestamp"] = pd.to_datetime(preds["timestamp"])
    inputs = pd.DataFrame(preds["inputs"].tolist())
    if "batch" in preds:
        inputs["batch"] = preds["batch"].values

    out: dict = {"window": window_label, "model_version": meta["version"], "n_predictions": int(len(preds)),
                 "latency_ms": {"p50": float(preds.latency_ms.quantile(0.5)),
                                "p95": float(preds.latency_ms.quantile(0.95))},
                 "warning_rate": float((preds.n_warnings > 0).mean()), "alerts": []}

    drift = feature_drift(inputs, meta["reference"])
    ref_q = np.array(meta["reference_predictions"])
    pc = np.histogram(np.clip(preds.prediction, ref_q[0], ref_q[-1]), bins=ref_q)[0]
    out["prediction_psi"] = psi(np.full(10, 0.1), pc / pc.sum())
    out["prediction_mean"] = {"live": float(preds.prediction.mean()),
                              "training_oof_median": float(ref_q[5])}

    per_batch = None
    if "batch" in inputs:
        per_batch = {b: feature_drift(g, meta["reference"]).set_index("feature")["psi"].round(3).to_dict()
                     for b, g in inputs.groupby("batch")}

    # performance from feedback
    perf = {}
    if not fb.empty and "actual_sale_price" in fb:
        lab = fb.dropna(subset=["actual_sale_price"]).drop_duplicates("prediction_id", keep="last")
        j = lab.drop(columns=["timestamp"], errors="ignore").merge(
            preds[["prediction_id", "prediction", "timestamp"]], on="prediction_id")
        if len(j):
            perf = regression_metrics(j.actual_sale_price, j.prediction)
            perf["reference_test_mae"] = meta["test_metrics"]["mae"]
            perf["mae_change_pct"] = (perf["mae"] / meta["test_metrics"]["mae"] - 1) * 100
            j = j.sort_values("timestamp")
            j["abs_err"] = (j.prediction - j.actual_sale_price).abs()
            j["rolling_mae"] = j.abs_err.rolling(50, min_periods=20).mean()
            fig, ax = plt.subplots(figsize=(7, 3.4))
            ax.plot(np.arange(len(j)), j.rolling_mae / 1000, color=BLUE, label="Rolling MAE (50 sales)")
            ax.axhline(meta["test_metrics"]["mae"] / 1000, color=ORANGE, ls="--", label="Test MAE at release")
            ax.axhline(meta["test_metrics"]["mae"] * (1 + MAE_DEGRADATION_ALERT) / 1000, color="#b42318", ls=":",
                       label="Alert threshold (+20%)")
            ax.set(title="Live error from reported sale prices", xlabel="Labelled predictions (in time order)",
                   ylabel="MAE (thousand USD)")
            ax.legend(fontsize=8)
            out["figure_rolling_mae"] = _save(fig, "21_rolling_mae.png")
        flags = int(fb.get("flagged_wrong", pd.Series(dtype=bool)).fillna(False).sum())
        perf["flagged_wrong"] = flags
        perf["flag_rate"] = flags / len(preds)
    out["performance"] = perf

    # figures: drift
    top = drift.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    colors = ["#b42318" if p > PSI_ALERT else ORANGE if p > PSI_WARN else BLUE for p in top.psi]
    ax.barh(top.feature, top.psi, color=colors)
    ax.axvline(PSI_WARN, color=ORANGE, ls="--", lw=1)
    ax.axvline(PSI_ALERT, color="#b42318", ls="--", lw=1)
    ax.set(title="Input drift vs training data (PSI)", xlabel="Population Stability Index")
    out["figure_drift"] = _save(fig, "20_input_drift_psi.png")

    # alerts
    for _, r in drift[drift.status == "ALERT"].iterrows():
        out["alerts"].append(f"Input drift: {r.feature} PSI {r.psi:.2f} > {PSI_ALERT}")
    for _, r in drift[drift.missing_rate > MISSING_ALERT].iterrows():
        out["alerts"].append(f"Missing values: {r.feature} {r.missing_rate:.0%}")
    if out["prediction_psi"] > PSI_ALERT:
        out["alerts"].append(f"Prediction distribution shifted: PSI {out['prediction_psi']:.2f}")
    if out["latency_ms"]["p95"] > LATENCY_P95_ALERT_MS:
        out["alerts"].append(f"Latency p95 {out['latency_ms']['p95']:.0f} ms > {LATENCY_P95_ALERT_MS} ms")
    if perf.get("mae_change_pct", 0) > MAE_DEGRADATION_ALERT * 100:
        out["alerts"].append(f"Accuracy degraded: live MAE {perf['mae_change_pct']:+.0f}% vs test MAE")
    if perf.get("flag_rate", 0) > FLAG_RATE_ALERT:
        out["alerts"].append(f"Users flagged {perf['flag_rate']:.0%} of predictions as wrong")
    out["retraining_recommended"] = any(a.startswith(("Accuracy", "Input drift", "Prediction")) for a in out["alerts"])
    out["drift_table"] = drift.round(4).to_dict("records")
    out["per_batch_psi"] = per_batch

    (C.REPORTS_DIR / "monitoring.json").write_text(json.dumps(out, indent=2, default=str))
    _report(out, drift, per_batch)
    return out


def _report(o, drift, per_batch):
    perf = o["performance"]
    d = drift.copy()
    for c in ["train_mean", "live_mean"]:
        d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:,.1f}")
    d["psi"] = d["psi"].map(lambda v: f"{v:.3f}")
    d["missing_rate"] = d["missing_rate"].map(lambda v: f"{v:.1%}")
    perf_md = "No labelled feedback yet." if not perf.get("n") else (
        f"| Metric | Live | At release (test) |\n| --- | --- | --- |\n"
        f"| MAE | ${perf['mae']:,.0f} | ${perf['reference_test_mae']:,.0f} |\n"
        f"| RMSE | ${perf['rmse']:,.0f} | |\n| MAPE | {perf['mape_pct']:.1f}% | |\n"
        f"| Labelled predictions | {perf['n']} | |\n| Flagged as wrong | {perf['flagged_wrong']} | |\n\n"
        f"Live MAE is {perf['mae_change_pct']:+.1f}% versus the test MAE at release.\n\n"
        + (f"![]({o['figure_rolling_mae']})" if o.get("figure_rolling_mae") else ""))
    batch_md = ""
    if per_batch:
        feats = sorted({f for v in per_batch.values() for f in v},
                       key=lambda f: -max(v.get(f, 0) for v in per_batch.values()))[:6]
        batch_md = "\n## Drift by traffic batch (PSI)\n| Batch | " + " | ".join(feats) + " |\n| --- |" + " --- |" * len(feats) + "\n"
        for b, v in per_batch.items():
            batch_md += f"| {b} | " + " | ".join(f"{v.get(f, 0):.3f}" for f in feats) + " |\n"
    md = f"""# Monitoring Report — model {o['model_version']}

Window: {o['window']}. Predictions logged: **{o['n_predictions']}**.

## Status
{chr(10).join('- **' + a + '**' for a in o['alerts']) if o['alerts'] else '- No alerts.'}

Retraining recommended: **{'yes' if o['retraining_recommended'] else 'no'}** (policy in docs/mlops_plan.md).

## Service
| Metric | Value | Alert above |
| --- | --- | --- |
| Latency p50 | {o['latency_ms']['p50']:.1f} ms | |
| Latency p95 | {o['latency_ms']['p95']:.1f} ms | {LATENCY_P95_ALERT_MS} ms |
| Predictions with an input warning | {o['warning_rate']:.1%} | |
| Prediction distribution PSI | {o['prediction_psi']:.3f} | {PSI_ALERT} |
| Mean predicted price | ${o['prediction_mean']['live']:,.0f} | |

## Accuracy from reported sale prices
{perf_md}

## Input drift against the training data
PSI below {PSI_WARN} is stable, {PSI_WARN}–{PSI_ALERT} is worth watching, above {PSI_ALERT} is a major shift.

![]({o['figure_drift']})

{d[['feature', 'type', 'psi', 'status', 'train_mean', 'live_mean', 'missing_rate']].to_markdown(index=False)}
{batch_md}"""
    (C.REPORTS_DIR / "monitoring_report.md").write_text(md)


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: r[k] for k in ("n_predictions", "latency_ms", "prediction_psi", "alerts",
                                        "retraining_recommended")}, indent=2))
