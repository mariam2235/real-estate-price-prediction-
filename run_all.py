"""Reproduce the whole project from the raw CSV, in order.

    python run_all.py           # full run (about 10-15 minutes on a laptop)
    python run_all.py --quick   # fewer tuning iterations (about 4 minutes)

Steps: prepare data -> EDA -> train + MLflow -> evaluate -> tests -> demo traffic -> monitoring -> retraining check.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)]),
       "MLFLOW_DISABLE_TELEMETRY": "true", "MLFLOW_DISABLE_AGENT_HINT": "1"}


def step(title, args):
    print(f"\n=== {title} ===", flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, env=ENV, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--keep-models", action="store_true", help="do not delete earlier model versions")
    quick = ap.parse_args().quick
    if not ap.parse_args().keep_models:
        for p in [ROOT / "mlflow.db", ROOT / "mlruns", ROOT / "mlartifacts", ROOT / "models"]:
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    step("1/8 Prepare data and split", ["-m", "realestate.data"])
    step("2/8 Exploratory data analysis", ["-m", "realestate.eda"])
    step("3/8 Train and compare models (MLflow)", ["-m", "realestate.train"] + (["--quick"] if quick else []))
    step("4/8 Evaluate the champion on 2010 sales", ["-m", "realestate.evaluate"])
    step("5/8 Tests", ["-m", "pytest", "-q", "tests"])
    step("6/8 Demo traffic through the API", ["monitoring/simulate_traffic.py", "--fresh"])
    step("7/8 Monitoring report", ["monitoring/monitor.py"])
    step("8/8 Retraining check (champion vs challenger)", ["monitoring/retrain.py"])
    print("\nDone. Start the app with:  uvicorn api.main:app --reload   then open http://127.0.0.1:8000")
