"""A small file-based model registry with champion promotion and rollback.

models/
  registry.json            {"champion": "v2", "previous_champion": "v1", "versions": {...}}
  v1/model.joblib          fitted pipeline (preprocessing + model)
  v1/metadata.json         features, metrics, interval width, training reference statistics

Every version is also logged to MLflow; this file is what the API reads, so the service works without an
MLflow server running.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib

from . import config as C

REGISTRY = C.MODELS_DIR / "registry.json"


def _read() -> dict:
    if REGISTRY.exists():
        return json.loads(REGISTRY.read_text())
    return {"champion": None, "previous_champion": None, "versions": {}}


def _write(reg: dict) -> None:
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(reg, indent=2))


def next_version() -> str:
    reg = _read()
    nums = [int(v[1:]) for v in reg["versions"]]
    return f"v{max(nums, default=0) + 1}"


def save_version(model, metadata: dict, promote: bool) -> str:
    version = next_version()
    vdir = C.MODELS_DIR / version
    vdir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, vdir / "model.joblib")
    metadata = {**metadata, "version": version, "created_utc": datetime.now(timezone.utc).isoformat()}
    (vdir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    reg = _read()
    reg["versions"][version] = {"created_utc": metadata["created_utc"],
                                "model_name": metadata.get("model_name"),
                                "test_mae": metadata.get("test_metrics", {}).get("mae"),
                                "status": "candidate"}
    _write(reg)
    if promote:
        promote_version(version)
    return version


def promote_version(version: str) -> None:
    reg = _read()
    if version not in reg["versions"]:
        raise KeyError(version)
    if reg["champion"] and reg["champion"] != version:
        reg["versions"][reg["champion"]]["status"] = "archived"
        reg["previous_champion"] = reg["champion"]
    reg["champion"] = version
    reg["versions"][version]["status"] = "champion"
    _write(reg)


def rollback() -> str:
    """Make the previous champion the champion again."""
    reg = _read()
    prev = reg.get("previous_champion")
    if not prev:
        raise RuntimeError("No previous champion to roll back to.")
    current = reg["champion"]
    reg["versions"][current]["status"] = "rolled_back"
    reg["versions"][prev]["status"] = "champion"
    reg["champion"], reg["previous_champion"] = prev, None
    _write(reg)
    return prev


def load_champion():
    reg = _read()
    if not reg["champion"]:
        raise FileNotFoundError("No champion model. Run: python run_all.py")
    vdir = C.MODELS_DIR / reg["champion"]
    return joblib.load(vdir / "model.joblib"), json.loads((vdir / "metadata.json").read_text())


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "rollback":
        print("Champion is now", rollback())
    elif len(sys.argv) > 2 and sys.argv[1] == "promote":
        promote_version(sys.argv[2]); print("Champion is now", sys.argv[2])
    else:
        print(json.dumps(_read(), indent=2))
