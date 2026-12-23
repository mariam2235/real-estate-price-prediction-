"""Prediction API and web interface.

Run:  uvicorn api.main:app --reload        then open http://127.0.0.1:8000
Docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from realestate import config as C
from realestate.metrics import interval
from realestate.registry import load_champion

from .schemas import (BLDG_TYPES, CENTRAL_AIR, HOUSE_STYLES, KITCHEN_QUAL, NEIGHBORHOODS, BatchRequest,
                      Feedback, Prediction, PropertyInput)

DISCLAIMER = ("Estimate from 2006-2010 sales in Ames, Iowa (nominal USD). It is not a formal valuation "
              "or a current transaction price.")
LOG_DIR = Path(os.environ.get("REALESTATE_LOG_DIR", C.LOGS_DIR))
PRED_LOG = LOG_DIR / "predictions.jsonl"
FEEDBACK_LOG = LOG_DIR / "feedback.jsonl"

STATE: dict = {}


def _load():
    STATE["model"], STATE["meta"] = load_champion()


@asynccontextmanager
async def lifespan(_app):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _load()
    yield


app = FastAPI(title="Real Estate Price Prediction API", version="1.0.0", lifespan=lifespan,
              description="Estimates a residential property's sale price from its features.")


def _warnings(p: PropertyInput) -> list[str]:
    meta, out = STATE["meta"], []
    for col, (lo, hi) in meta["numeric_ranges"].items():
        v = getattr(p, col)
        if v < lo or v > hi:
            out.append(f"{col}={v:g} is outside the training range ({lo:g}-{hi:g}); the estimate is less reliable.")
    for col, allowed in meta["allowed_values"].items():
        v = getattr(p, col)
        if v not in allowed:
            out.append(f"{col}='{v}' never appeared in the training data; it is treated as a rare category.")
    counts = meta["reference"]["categorical"]["neighborhood"]
    if p.neighborhood in counts and counts[p.neighborhood] * meta["train_rows"] < 10:
        out.append(f"Few training sales in {NEIGHBORHOODS[p.neighborhood]}; expect a larger error.")
    return out


def _predict(items: list[PropertyInput], source: str | None = None) -> list[Prediction]:
    meta = STATE["meta"]
    t0 = time.perf_counter()
    X = pd.DataFrame([i.model_dump() for i in items])[meta["features"]]
    preds = STATE["model"].predict(X)
    lo, hi = interval(preds, meta["interval"]["log_halfwidth"])
    latency_ms = (time.perf_counter() - t0) * 1000 / len(items)
    results = []
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with PRED_LOG.open("a") as f:
        for item, p, l, h in zip(items, preds, lo, hi):
            r = Prediction(prediction_id=uuid.uuid4().hex, estimated_price=round(float(p), -2),
                           price_range_low=round(float(l), -2), price_range_high=round(float(h), -2),
                           range_coverage=meta["interval"]["coverage_target"], currency=C.CURRENCY,
                           area_unit=C.AREA_UNIT, model_version=meta["version"], warnings=_warnings(item),
                           disclaimer=DISCLAIMER)
            f.write(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(), "prediction_id": r.prediction_id,
                                "model_version": r.model_version, "inputs": item.model_dump(),
                                "prediction": float(p), "latency_ms": latency_ms,
                                "n_warnings": len(r.warnings), "batch": source or "web"}) + "\n")
            results.append(r)
    return results


@app.get("/health")
def health():
    return {"status": "ok", "model_version": STATE["meta"]["version"]}


@app.get("/model-info")
def model_info():
    m = STATE["meta"]
    return {"version": m["version"], "model": m["model_name"], "features": m["features"],
            "currency": m["currency"], "area_unit": m["area_unit"], "training_period": m["training_period"],
            "test_metrics": {k: m["test_metrics"][k] for k in ("mae", "rmse", "mape_pct", "r2",
                                                                "interval_coverage_pct")},
            "interval": m["interval"]}


@app.get("/options")
def options():
    """Choices and ranges for the web form."""
    return {"neighborhood": NEIGHBORHOODS, "bldg_type": BLDG_TYPES, "house_style": HOUSE_STYLES,
            "kitchen_qual": KITCHEN_QUAL, "central_air": CENTRAL_AIR,
            "numeric_ranges": STATE["meta"]["numeric_ranges"]}


@app.post("/predict", response_model=Prediction)
def predict(p: PropertyInput, x_traffic_source: str | None = Header(None)):
    return _predict([p], x_traffic_source)[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(req: BatchRequest, x_traffic_source: str | None = Header(None)):
    return _predict(req.properties, x_traffic_source)


@app.post("/feedback")
def feedback(fb: Feedback):
    """Record the real sale price (or a 'wrong result' flag) for an earlier prediction."""
    known = PRED_LOG.exists() and any(fb.prediction_id in line for line in PRED_LOG.open())
    if not known:
        raise HTTPException(404, "Unknown prediction_id")
    with FEEDBACK_LOG.open("a") as f:
        f.write(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(), **fb.model_dump()}) + "\n")
    return {"status": "recorded"}


@app.post("/admin/reload")
def reload_model():
    """Load the current champion from the registry (after a promotion or a rollback)."""
    _load()
    return {"status": "reloaded", "model_version": STATE["meta"]["version"]}


app.mount("/static", StaticFiles(directory=ROOT / "api" / "static"), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "api" / "static" / "index.html")
