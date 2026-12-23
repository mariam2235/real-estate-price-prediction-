"""Retraining with a champion/challenger gate, human approval and rollback.

1. Collect newly labelled sales: predictions whose real sale price came back through /feedback.
2. Split them in time: the older half joins the training data, the newer half is the evaluation window.
3. Train a challenger (same model family and tuned parameters as the champion) on old + new data.
4. Compare challenger and champion on the evaluation window, which neither has seen.
5. The challenger is registered as a candidate. It becomes champion only if it beats the champion's
   MAE by at least MIN_GAIN_PCT AND a person passes --approve. Otherwise the champion stays.
6. Rollback at any time:  python -m realestate.registry rollback   (then POST /admin/reload)
   Set PYTHONPATH=src first (see docs/mlops_plan.md).

Run:  python monitoring/retrain.py            (evaluate and register a candidate)
      python monitoring/retrain.py --approve  (also promote it if it passes the gate)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import pandas as pd
from sklearn.base import clone

from realestate import config as C
from realestate import registry
from realestate.data import load_split
from realestate.metrics import regression_metrics

LOG_DIR = Path(os.environ.get("REALESTATE_LOG_DIR", C.LOGS_DIR))
MIN_GAIN_PCT = 2.0
MIN_NEW_LABELS = 100


def labelled_feedback() -> pd.DataFrame:
    preds = pd.read_json(LOG_DIR / "predictions.jsonl", lines=True)
    fb = pd.read_json(LOG_DIR / "feedback.jsonl", lines=True)
    fb = fb.dropna(subset=["actual_sale_price"]).drop_duplicates("prediction_id", keep="last")
    j = fb.merge(preds[["prediction_id", "inputs", "timestamp"]], on="prediction_id")
    X = pd.DataFrame(j["inputs"].tolist())
    X[C.TARGET] = j["actual_sale_price"].values
    X["timestamp"] = pd.to_datetime(j["timestamp_y"] if "timestamp_y" in j else j["timestamp"]).values
    return X.sort_values("timestamp").reset_index(drop=True)


def main(approve: bool):
    champion, meta = registry.load_champion()
    new = labelled_feedback()
    if len(new) < MIN_NEW_LABELS:
        raise SystemExit(f"Only {len(new)} labelled sales; need {MIN_NEW_LABELS} before retraining.")
    half = len(new) // 2
    new_train, window = new.iloc[:half], new.iloc[half:]
    train, _ = load_split()
    feats = meta["features"]
    X_all = pd.concat([train[feats], new_train[feats]], ignore_index=True)
    y_all = pd.concat([train[C.TARGET], new_train[C.TARGET]], ignore_index=True)

    challenger = clone(champion).fit(X_all, y_all)
    champ_m = regression_metrics(window[C.TARGET], champion.predict(window[feats]))
    chall_m = regression_metrics(window[C.TARGET], challenger.predict(window[feats]))
    gain = (1 - chall_m["mae"] / champ_m["mae"]) * 100
    passes = gain >= MIN_GAIN_PCT

    new_meta = {**{k: v for k, v in meta.items() if k not in ("version", "created_utc")},
                "parent_version": meta["version"],
                "training_period": meta["training_period"] + f" + {len(new_train)} labelled sales from feedback",
                "retrain_evaluation": {"window_size": len(window), "champion": champ_m, "challenger": chall_m,
                                       "mae_gain_pct": gain, "min_gain_pct": MIN_GAIN_PCT, "passed_gate": passes,
                                       "approved_by_human": approve}}
    new_meta["test_metrics"] = {**meta["test_metrics"], "note": "release test metrics of parent; see retrain_evaluation"}
    version = registry.save_version(challenger, new_meta, promote=bool(passes and approve))
    reg = registry._read()
    reg["versions"][version].update({"test_mae": None, "eval_window_mae": chall_m["mae"],
                                     "parent": meta["version"]})
    registry._write(reg)

    mlflow.set_tracking_uri(C.MLFLOW_URI)
    mlflow.set_experiment(C.MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=f"RETRAIN__{version}"):
        mlflow.set_tags({"stage": "retrain", "parent_version": meta["version"], "registry_version": version,
                         "promoted": str(bool(passes and approve))})
        mlflow.log_metrics({"window_mae_champion": champ_m["mae"], "window_mae_challenger": chall_m["mae"],
                            "mae_gain_pct": gain, "new_labels_used": len(new_train)})

    decision = ("PROMOTED to champion" if passes and approve else
                "kept as candidate: passes the gate, waiting for --approve" if passes else
                f"kept as candidate: gain {gain:.1f}% < {MIN_GAIN_PCT}% required")
    result = {"challenger_version": version, "champion_version": meta["version"], "window_size": len(window),
              "champion_window_mae": round(champ_m["mae"]), "challenger_window_mae": round(chall_m["mae"]),
              "mae_gain_pct": round(gain, 2), "decision": decision}
    (C.REPORTS_DIR / "retraining_result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("If the API is running, load the new champion with: POST /admin/reload")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--approve", action="store_true", help="a person approves promotion if the gate passes")
    main(ap.parse_args().approve)
