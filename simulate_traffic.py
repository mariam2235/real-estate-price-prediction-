"""Generate demo traffic through the real API so the monitoring and retraining steps have data.

Batch 1  "2010_sales"      every 2010 hold-out property is sent once, then its real sale price is
                           reported through /feedback (real data, real labels).
Batch 2  "new_development" a SYNTHETIC scenario: 2010 properties shifted toward newer, larger houses
                           in the northern neighbourhoods, to show what an input-drift alert looks like.
                           No sale prices are reported for it.

Run:  python monitoring/simulate_traffic.py --fresh
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from fastapi.testclient import TestClient

from realestate import config as C
from realestate.data import load_split

LOG_DIR = Path(os.environ.get("REALESTATE_LOG_DIR", C.LOGS_DIR))


def main(fresh: bool, seed: int = 7):
    if fresh:
        for f in ("predictions.jsonl", "feedback.jsonl"):
            (LOG_DIR / f).unlink(missing_ok=True)
    from api.main import app  # import after clearing logs
    _, test = load_split()
    test = test.sort_values(["mo_sold", "pid"]).reset_index(drop=True)  # send in sale order
    rng = np.random.default_rng(seed)
    feats = C.DEPLOY_FEATURES

    def payload(row):
        d = row[feats].to_dict()
        for k in C.DEPLOY_NUMERIC:
            d[k] = int(d[k]) if float(d[k]).is_integer() else float(d[k])
        return d

    with TestClient(app) as client:
        n_ok = 0
        for _, row in test.iterrows():
            r = client.post("/predict", json=payload(row), headers={"X-Traffic-Source": "2010_sales"})
            if r.status_code == 200:
                n_ok += 1
                client.post("/feedback", json={"prediction_id": r.json()["prediction_id"],
                                               "actual_sale_price": float(row[C.TARGET])})
        print(f"2010_sales: {n_ok}/{len(test)} predictions, real sale prices reported as feedback")

        north = ["NridgHt", "NoRidge", "Somerst", "StoneBr", "Gilbert", "NWAmes"]
        w = np.where(test["neighborhood"].isin(north), 6.0, 1.0)
        shifted = test.sample(200, replace=True, weights=w / w.sum(), random_state=seed).copy()
        shifted["gr_liv_area"] = (shifted["gr_liv_area"] * rng.uniform(1.15, 1.45, len(shifted))).round()
        shifted["year_built"] = rng.integers(2008, 2011, len(shifted))
        shifted["year_remod_add"] = shifted["year_built"]
        shifted["overall_qual"] = np.clip(shifted["overall_qual"] + 1, 1, 10)
        n_ok = sum(client.post("/predict", json=payload(row), headers={"X-Traffic-Source": "new_development"})
                   .status_code == 200 for _, row in shifted.iterrows())
        print(f"new_development (synthetic): {n_ok}/200 predictions, no labels")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="delete existing logs first")
    main(ap.parse_args().fresh)
