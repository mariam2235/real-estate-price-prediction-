# API and Web Interface Guide

## Start the service
```bash
uvicorn api.main:app --reload
```
- Web form: http://127.0.0.1:8000
- Interactive API docs (Swagger): http://127.0.0.1:8000/docs

The service loads the **champion** model from `models/registry.json` at start-up. Run `python run_all.py`
first if the `models/` folder is empty.

## Endpoints
| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Service status and the model version in use |
| GET | `/model-info` | Model name, features, training period, test metrics, interval method |
| GET | `/options` | Allowed values and labels for the form's drop-down lists, training ranges |
| POST | `/predict` | One property → estimated price and 90% range |
| POST | `/predict/batch` | Up to 500 properties in one call |
| POST | `/feedback` | Report the real sale price of an earlier prediction, or flag it as wrong |
| POST | `/admin/reload` | Load the current champion after a promotion or rollback |

An optional header `X-Traffic-Source: <name>` on `/predict` labels the traffic in the logs (used by the
monitoring report to compare batches).

## Input schema (`POST /predict`)
| Field | Type | Allowed | Required |
| --- | --- | --- | --- |
| `gr_liv_area` | number | > 0 and ≤ 10,000 sq ft | yes |
| `total_bsmt_sf` | number | 0 – 10,000 sq ft | no (default 0) |
| `lot_area` | number | > 0 and ≤ 250,000 sq ft | yes |
| `overall_qual` | integer | 1 – 10 | yes |
| `year_built` | integer | 1800 – 2030 | yes |
| `year_remod_add` | integer | 1800 – 2030, not before `year_built` | yes |
| `bedroom_abvgr` | integer | 0 – 12, not more than `totrms_abvgrd` | yes |
| `totrms_abvgrd` | integer | 1 – 20 | yes |
| `full_bath` | integer | 0 – 6 | yes |
| `half_bath` | integer | 0 – 4 | no (default 0) |
| `garage_cars` | integer | 0 – 6 | no (default 0) |
| `fireplaces` | integer | 0 – 5 | no (default 0) |
| `neighborhood` | string | one of the 28 codes in `/options` | yes |
| `bldg_type` | string | `1Fam`, `2fmCon`, `Duplex`, `TwnhsE`, `Twnhs` | yes |
| `house_style` | string | `1Story`, `1.5Fin`, `1.5Unf`, `2Story`, `2.5Fin`, `2.5Unf`, `SFoyer`, `SLvl` | yes |
| `kitchen_qual` | string | `Ex`, `Gd`, `TA`, `Fa`, `Po` | yes |
| `central_air` | string | `Y`, `N` | yes |

Unknown fields are rejected, so a caller cannot slip in a price or an ID.

**Errors (HTTP 422)** are returned for missing fields, wrong types, values outside the allowed limits, codes
that do not exist, and inconsistent inputs (remodel before construction, more bedrooms than rooms).

**Warnings (HTTP 200)** are returned in the `warnings` list when an input is valid but outside the range seen
in training (for example a 7,000 sq ft house or a house built after 2010), or the neighbourhood had fewer
than 10 training sales. The estimate is still given but is less reliable.

## Example
Request:
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "gr_liv_area": 1500, "total_bsmt_sf": 1000, "lot_area": 9000, "overall_qual": 6,
  "year_built": 1995, "year_remod_add": 2002, "bedroom_abvgr": 3, "totrms_abvgrd": 7,
  "full_bath": 2, "half_bath": 1, "garage_cars": 2, "fireplaces": 1,
  "neighborhood": "CollgCr", "bldg_type": "1Fam", "house_style": "2Story",
  "kitchen_qual": "Gd", "central_air": "Y"}'
```
Response (values from the released model, `reports/api_examples.json`):
```json
{
  "prediction_id": "a1342931...",
  "estimated_price": 185900.0,
  "price_range_low": 157900.0,
  "price_range_high": 218900.0,
  "range_coverage": 0.9,
  "currency": "USD",
  "area_unit": "sq ft",
  "model_version": "v1",
  "warnings": [],
  "disclaimer": "Estimate from 2006-2010 sales in Ames, Iowa (nominal USD). It is not a formal valuation or a current transaction price."
}
```

Invalid request (quality 11 and an unknown neighbourhood) → HTTP 422:
```json
{
  "detail": [
    {
      "type": "less_than_equal",
      "loc": [
        "body",
        "overall_qual"
      ],
      "msg": "Input should be less than or equal to 10",
      "input": 11
    },
    {
      "type": "literal_error",
      "loc": [
        "body",
        "neighborhood"
      ],
      "msg": "Input should be 'Blmngtn', 'Blueste', ... or 'Veenker'",
      "input": "Cairo"
    }
  ]
}
```

Feedback:
```bash
curl -X POST http://127.0.0.1:8000/feedback -H "Content-Type: application/json" \
     -d '{"prediction_id": "<id from the response>", "actual_sale_price": 205000}'
```

## Python client
```python
import requests
r = requests.post("http://127.0.0.1:8000/predict", json={...})
print(r.json()["estimated_price"], r.json()["price_range_low"], r.json()["price_range_high"])
```

## Logs written by the service
| File | One line per | Fields |
| --- | --- | --- |
| `logs/predictions.jsonl` | prediction | time, prediction id, model version, inputs, prediction, latency (ms), warning count, traffic source |
| `logs/feedback.jsonl` | feedback | time, prediction id, actual sale price, flagged as wrong, comment |
