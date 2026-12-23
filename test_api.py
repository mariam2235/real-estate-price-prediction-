"""API tests: valid, missing, invalid and out-of-range inputs, batch, feedback, health."""
import pytest
from fastapi.testclient import TestClient

from api.main import app

VALID = {"gr_liv_area": 1500, "total_bsmt_sf": 1000, "lot_area": 9000, "overall_qual": 6,
         "year_built": 1995, "year_remod_add": 2002, "bedroom_abvgr": 3, "totrms_abvgrd": 7,
         "full_bath": 2, "half_bath": 1, "garage_cars": 2, "fireplaces": 1, "neighborhood": "CollgCr",
         "bldg_type": "1Fam", "house_style": "2Story", "kitchen_qual": "Gd", "central_air": "Y"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_valid_prediction(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    b = r.json()
    assert 50_000 < b["estimated_price"] < 600_000
    assert b["price_range_low"] < b["estimated_price"] < b["price_range_high"]
    assert b["currency"] == "USD" and b["warnings"] == []


def test_bigger_better_house_costs_more(client):
    small = client.post("/predict", json={**VALID, "gr_liv_area": 1000, "overall_qual": 5}).json()
    big = client.post("/predict", json={**VALID, "gr_liv_area": 2500, "overall_qual": 8}).json()
    assert big["estimated_price"] > small["estimated_price"]


@pytest.mark.parametrize("field", ["gr_liv_area", "neighborhood", "overall_qual"])
def test_missing_field_rejected(client, field):
    body = {k: v for k, v in VALID.items() if k != field}
    assert client.post("/predict", json=body).status_code == 422


@pytest.mark.parametrize("field,value", [
    ("gr_liv_area", -10), ("gr_liv_area", "big"), ("overall_qual", 11), ("overall_qual", 0),
    ("neighborhood", "Cairo"), ("bldg_type", "Castle"), ("central_air", "maybe"), ("lot_area", 0),
])
def test_invalid_value_rejected(client, field, value):
    assert client.post("/predict", json={**VALID, field: value}).status_code == 422


def test_inconsistent_inputs_rejected(client):
    assert client.post("/predict", json={**VALID, "year_remod_add": 1990}).status_code == 422
    assert client.post("/predict", json={**VALID, "bedroom_abvgr": 9, "totrms_abvgrd": 5}).status_code == 422


def test_unknown_field_rejected(client):
    assert client.post("/predict", json={**VALID, "sale_price": 200000}).status_code == 422


def test_out_of_training_range_warns(client):
    r = client.post("/predict", json={**VALID, "gr_liv_area": 7000, "year_built": 2025, "year_remod_add": 2025})
    assert r.status_code == 200
    assert any("gr_liv_area" in w for w in r.json()["warnings"])
    assert any("year_built" in w for w in r.json()["warnings"])


def test_batch(client):
    r = client.post("/predict/batch", json={"properties": [VALID, {**VALID, "neighborhood": "NoRidge"}]})
    assert r.status_code == 200 and len(r.json()) == 2


def test_feedback(client):
    pid = client.post("/predict", json=VALID).json()["prediction_id"]
    assert client.post("/feedback", json={"prediction_id": pid, "actual_sale_price": 210000}).status_code == 200
    assert client.post("/feedback", json={"prediction_id": pid, "flagged_wrong": True}).status_code == 200
    assert client.post("/feedback", json={"prediction_id": pid}).status_code == 422
    assert client.post("/feedback", json={"prediction_id": "nope", "actual_sale_price": 1}).status_code == 404
