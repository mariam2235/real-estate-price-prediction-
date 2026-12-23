"""Data and pipeline tests: leakage rules, split, and identical preprocessing in training and serving."""
import json

import numpy as np
import pandas as pd

from realestate import config as C
from realestate.data import load_split
from realestate.features import input_columns
from realestate.metrics import conformal_log_halfwidth
from realestate.registry import load_champion


def test_split_is_chronological_and_disjoint():
    train, test = load_split()
    assert train["yr_sold"].max() < C.TEST_YEAR <= test["yr_sold"].min()
    assert set(train["pid"]).isdisjoint(test["pid"])


def test_no_target_or_ids_in_features():
    train, _ = load_split()
    for fs in ("deploy", "full"):
        cols = input_columns(fs, list(train.columns))
        assert C.TARGET not in cols
        assert not set(C.ID_COLUMNS) & set(cols)
        assert not set(C.SALE_COLUMNS) & set(cols)


def test_saved_model_reproduces_training_predictions():
    """The registry model (used by the API) gives the same output as the metadata's test score."""
    model, meta = load_champion()
    _, test = load_split()
    pred = model.predict(test[meta["features"]])
    mae = float(np.mean(np.abs(pred - test[C.TARGET])))
    assert abs(mae - meta["test_metrics"]["mae"]) < 1e-6


def test_api_and_pipeline_use_same_preprocessing():
    """A row sent as JSON through the API's DataFrame path equals the direct pipeline output."""
    model, meta = load_champion()
    _, test = load_split()
    row = test[meta["features"]].iloc[[0]]
    roundtrip = pd.DataFrame([json.loads(row.iloc[0].to_json())])[meta["features"]]
    assert np.allclose(model.predict(row), model.predict(roundtrip))


def test_conformal_halfwidth_covers_calibration():
    rng = np.random.default_rng(0)
    y = rng.lognormal(12, 0.3, 2000)
    pred = y * rng.lognormal(0, 0.1, 2000)
    q = conformal_log_halfwidth(y, pred, 0.9)
    assert np.mean(np.abs(np.log(y) - np.log(pred)) <= q) >= 0.9
