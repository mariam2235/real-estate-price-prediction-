"""Train baselines and candidate models, tune them with cross-validation on the training years only,
log every run to MLflow, then fit the chosen model and evaluate it ONCE on the 2010 test set.

Run:  python -m realestate.train            (all models, both feature sets)
      python -m realestate.train --quick    (fewer search iterations, for a fast check)
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
warnings.filterwarnings("ignore")

import mlflow
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_predict
from xgboost import XGBRegressor

from . import config as C
from . import registry
from .data import load_split
from .features import feature_lists, input_columns, make_model_pipeline
from .metrics import conformal_log_halfwidth, interval, reference_stats, regression_metrics

P = "regressor__model__"   # parameter prefix inside TransformedTargetRegressor(Pipeline(...))


def candidates(quick: bool):
    it = 6 if quick else 20
    return {
        # name: (regressor, scale numeric?, log target?, search space, n_iter)
        "baseline_mean": (DummyRegressor(strategy="mean"), False, False, None, 0),
        "baseline_median": (DummyRegressor(strategy="median"), False, False, None, 0),
        "linear_regression": (LinearRegression(), True, True, None, 0),
        "ridge": (Ridge(), True, True, {P + "alpha": loguniform(1e-2, 1e3)}, it),
        "lasso": (Lasso(max_iter=50000), True, True, {P + "alpha": loguniform(1e-5, 1e-1)}, it),
        "random_forest": (RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=C.RANDOM_STATE),
                          False, True,
                          {P + "max_depth": [None, 12, 20], P + "min_samples_leaf": randint(1, 6),
                           P + "max_features": [0.33, 0.5, 0.75, 1.0]}, max(4, it // 2)),
        "hist_gradient_boosting": (HistGradientBoostingRegressor(random_state=C.RANDOM_STATE), False, True,
                                   {P + "learning_rate": loguniform(0.02, 0.2), P + "max_iter": randint(200, 800),
                                    P + "max_leaf_nodes": randint(8, 48), P + "min_samples_leaf": randint(5, 40),
                                    P + "l2_regularization": loguniform(1e-3, 10)}, it),
        "xgboost": (XGBRegressor(n_estimators=800, n_jobs=2, random_state=C.RANDOM_STATE, tree_method="hist"),
                    False, True,
                    {P + "learning_rate": loguniform(0.01, 0.1), P + "max_depth": randint(2, 7),
                     P + "subsample": uniform(0.6, 0.4), P + "colsample_bytree": uniform(0.4, 0.6),
                     P + "min_child_weight": randint(1, 8), P + "reg_lambda": loguniform(0.1, 20)}, it),
    }


def _strip_prefix(params: dict) -> dict:
    return {k.replace(P, "").replace("regressor__", ""): v for k, v in params.items()}


def run(quick: bool = False) -> dict:
    train, test = load_split()
    cols = list(train.columns)
    y_tr, y_te = train[C.TARGET].values, test[C.TARGET].values
    cv = KFold(n_splits=5, shuffle=True, random_state=C.RANDOM_STATE)

    mlflow.set_tracking_uri(C.MLFLOW_URI)
    mlflow.set_experiment(C.MLFLOW_EXPERIMENT)
    rows, fitted = [], {}

    for feature_set in ["deploy", "full"]:
        X_tr = train[input_columns(feature_set, cols)]
        for name, (reg, scale, log_t, space, n_iter) in candidates(quick).items():
            if feature_set == "full" and name.startswith("baseline"):
                continue  # baselines ignore features; run once
            t0 = time.time()
            est = make_model_pipeline(reg, feature_set, cols, scale=scale, log_target=log_t)
            best_params = {}
            if space:
                search = RandomizedSearchCV(est, space, n_iter=n_iter, cv=cv, random_state=C.RANDOM_STATE,
                                            scoring="neg_mean_absolute_error", n_jobs=1, refit=False)
                search.fit(X_tr, y_tr)
                best_params = search.best_params_
                est.set_params(**best_params)
            oof = cross_val_predict(est, X_tr, y_tr, cv=cv, n_jobs=1)
            m = regression_metrics(y_tr, oof)
            dur = time.time() - t0
            run_name = f"{name}__{feature_set}"
            with mlflow.start_run(run_name=run_name):
                mlflow.set_tags({"model": name, "feature_set": feature_set, "stage": "cv_selection"})
                mlflow.log_params({"model": name, "feature_set": feature_set, "log_target": log_t,
                                   "scaled": scale, "cv_folds": 5, "search_iter": n_iter,
                                   **{k: (round(v, 6) if isinstance(v, float) else v)
                                      for k, v in _strip_prefix(best_params).items()}})
                mlflow.log_metrics({f"cv_{k}": v for k, v in m.items() if k != "n"} | {"search_seconds": dur})
            rows.append({"model": name, "feature_set": feature_set, **{f"cv_{k}": v for k, v in m.items()},
                         "seconds": round(dur, 1), "best_params": json.dumps(_strip_prefix(best_params), default=str)})
            fitted[(name, feature_set)] = (est, oof)
            print(f"{run_name:40s} CV MAE ${m['mae']:>9,.0f}  RMSE ${m['rmse']:>9,.0f}  "
                  f"R2 {m['r2']:.3f}  ({dur:.0f}s)", flush=True)

    comp = pd.DataFrame(rows).sort_values("cv_mae")
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comp.to_csv(C.REPORTS_DIR / "model_comparison.csv", index=False)

    # ---- choose the deployed model: lowest CV MAE among models that use the form's features
    best = comp[(comp.feature_set == "deploy") & (~comp.model.str.startswith("baseline"))].iloc[0]
    best_full = comp[comp.feature_set == "full"].iloc[0]
    est, oof = fitted[(best.model, "deploy")]
    X_tr = train[input_columns("deploy", cols)]
    X_te = test[input_columns("deploy", cols)]
    est.fit(X_tr, y_tr)
    q = conformal_log_halfwidth(y_tr, oof, C.INTERVAL_COVERAGE)

    # ---- the single look at the held-out 2010 test set
    pred_te = est.predict(X_te)
    lo, hi = interval(pred_te, q)
    test_m = regression_metrics(y_te, pred_te)
    test_m["interval_coverage_pct"] = float(np.mean((y_te >= lo) & (y_te <= hi)) * 100)
    base_pred = fitted[("baseline_median", "deploy")][0].fit(X_tr, y_tr).predict(X_te)
    base_m = regression_metrics(y_te, base_pred)
    # full-feature reference model, also scored once on test for the report
    est_full, _ = fitted[(best_full.model, "full")]
    full_cols = input_columns("full", cols)
    est_full.fit(train[full_cols], y_tr)
    full_m = regression_metrics(y_te, est_full.predict(test[full_cols]))

    numeric, nominal, ordinal = feature_lists("deploy", cols)
    metadata = {
        "model_name": best.model, "feature_set": "deploy", "features": C.DEPLOY_FEATURES,
        "target": C.TARGET, "currency": C.CURRENCY, "area_unit": C.AREA_UNIT,
        "training_period": "2006-2009 sales, Ames, Iowa", "test_period": "2010 sales (Jan-Jul)",
        "best_params": json.loads(best.best_params),
        "cv_metrics": {k.replace("cv_", ""): best[k] for k in comp.columns if k.startswith("cv_")},
        "test_metrics": test_m, "test_metrics_median_baseline": base_m,
        "test_metrics_full_feature_reference": {"model": best_full.model, **full_m},
        "interval": {"method": "split-conformal on 5-fold out-of-fold log residuals",
                     "coverage_target": C.INTERVAL_COVERAGE, "log_halfwidth": q,
                     "relative_low": float(np.exp(-q)), "relative_high": float(np.exp(q))},
        "allowed_values": {c: sorted(train[c].dropna().unique().tolist()) for c in C.DEPLOY_CATEGORICAL},
        "numeric_ranges": {c: [float(train[c].min()), float(train[c].max())] for c in C.DEPLOY_NUMERIC},
        "reference": reference_stats(X_tr, C.DEPLOY_NUMERIC, C.DEPLOY_CATEGORICAL),
        "reference_predictions": np.quantile(oof, np.linspace(0, 1, 11)).tolist(),
        "train_rows": int(len(train)), "test_rows": int(len(test)),
    }
    version = registry.save_version(est, metadata, promote=True)

    with mlflow.start_run(run_name=f"FINAL__{best.model}__{version}"):
        mlflow.set_tags({"stage": "final", "model": best.model, "registry_version": version})
        mlflow.log_params({"model": best.model, "feature_set": "deploy", **metadata["best_params"]})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items() if k != "n"} |
                           {f"cv_{k}": v for k, v in metadata["cv_metrics"].items() if k != "n"} |
                           {"interval_log_halfwidth": q})
        mlflow.log_artifact(str(C.MODELS_DIR / version / "metadata.json"))
        mlflow.log_artifact(str(C.REPORTS_DIR / "model_comparison.csv"))
        try:
            info = mlflow.sklearn.log_model(est, name="model", input_example=X_tr.head(3),
                                            registered_model_name=C.REGISTERED_MODEL_NAME,
                                            serialization_format="cloudpickle",
                                            code_paths=[str(C.ROOT / "src" / "realestate")])
            mlflow.set_tag("mlflow_model_uri", info.model_uri)
        except Exception as e:  # registry is a convenience; the file registry is authoritative
            print("MLflow model logging skipped:", e)

    summary = {"version": version, "model": best.model, "cv_mae": best.cv_mae, "test": test_m,
               "baseline_test_mae": base_m["mae"], "full_feature_reference": metadata["test_metrics_full_feature_reference"]}
    (C.REPORTS_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    run(ap.parse_args().quick)
