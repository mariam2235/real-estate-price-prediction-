"""Feature pipelines. The SAME fitted pipeline object is used in training and in the API,
so preprocessing can never differ between the two (acceptance check #4).

Leakage rules enforced here:
  * no feature is computed from the sale price (no price per sq ft, no target encoding);
  * imputation medians, scaling and one-hot categories are learned inside the pipeline,
    i.e. only from the rows it is fitted on (inside each CV fold).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config as C

QUAL_COLS_FULL = ["exter_qual", "exter_cond", "bsmt_qual", "bsmt_cond", "heating_qc",
                  "kitchen_qual", "fireplace_qu", "garage_qual", "garage_cond", "pool_qc"]


class HouseFeatures(BaseEstimator, TransformerMixin):
    """Row-wise engineered features. Uses only the row's own inputs, never the price."""

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["total_sf"] = X["gr_liv_area"] + X["total_bsmt_sf"]
        X["baths_total"] = X["full_bath"] + 0.5 * X["half_bath"]
        X["remodelled"] = (X["year_remod_add"] > X["year_built"]).astype(int)
        X["log_lot_area"] = np.log1p(X["lot_area"])
        if "bsmt_full_bath" in X:
            X["baths_total"] = X["baths_total"] + X["bsmt_full_bath"] + 0.5 * X["bsmt_half_bath"]
        if "open_porch_sf" in X:
            X["porch_sf"] = X[["open_porch_sf", "enclosed_porch", "three_ssn_porch", "screen_porch",
                               "wood_deck_sf"]].sum(axis=1)
        return X


ENGINEERED_DEPLOY = ["total_sf", "baths_total", "remodelled", "log_lot_area"]


def feature_lists(feature_set: str, columns: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Return (numeric, nominal, ordinal) column lists after feature engineering."""
    if feature_set == "deploy":
        numeric = C.DEPLOY_NUMERIC + ENGINEERED_DEPLOY
        ordinal = ["kitchen_qual"]
        nominal = [c for c in C.DEPLOY_CATEGORICAL if c not in ordinal]
        return numeric, nominal, ordinal
    if feature_set == "full":
        excluded = set(C.ID_COLUMNS + [C.TARGET] + C.SALE_COLUMNS)
        base = [c for c in columns if c not in excluded]
        ordinal = [c for c in QUAL_COLS_FULL if c in base]
        cat = {"ms_subclass", "ms_zoning", "street", "alley", "lot_shape", "land_contour", "utilities",
               "lot_config", "land_slope", "neighborhood", "condition_1", "condition_2", "bldg_type",
               "house_style", "roof_style", "roof_matl", "exterior_1st", "exterior_2nd", "mas_vnr_type",
               "foundation", "bsmt_exposure", "bsmtfin_type_1", "bsmtfin_type_2", "heating", "central_air",
               "electrical", "functional", "garage_type", "garage_finish", "paved_drive", "fence",
               "misc_feature"}
        nominal = [c for c in base if c in cat]
        numeric = [c for c in base if c not in cat and c not in ordinal] + ENGINEERED_DEPLOY + ["porch_sf"]
        return numeric, nominal, ordinal
    raise ValueError(feature_set)


def input_columns(feature_set: str, columns: list[str]) -> list[str]:
    if feature_set == "deploy":
        return list(C.DEPLOY_FEATURES)
    excluded = set(C.ID_COLUMNS + [C.TARGET] + C.SALE_COLUMNS)
    return [c for c in columns if c not in excluded]


def make_preprocessor(feature_set: str, columns: list[str], scale: bool) -> Pipeline:
    numeric, nominal, ordinal = feature_lists(feature_set, columns)
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    ct = ColumnTransformer([
        ("num", Pipeline(num_steps), numeric),
        ("nom", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="None")),
                          ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                   min_frequency=10, sparse_output=False))]), nominal),
        ("ord", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="None")),
                          ("ordinal", OrdinalEncoder(categories=[C.QUALITY_ORDER] * len(ordinal),
                                                     handle_unknown="use_encoded_value",
                                                     unknown_value=-1))]), ordinal),
    ], verbose_feature_names_out=False)
    return Pipeline([("engineer", HouseFeatures()), ("columns", ct)])


def make_model_pipeline(regressor, feature_set: str, columns: list[str], scale: bool,
                        log_target: bool = True):
    """Full pipeline: raw input columns -> engineered features -> encoder -> regressor.
    The regressor learns log(price); predictions are converted back to dollars."""
    pipe = Pipeline([("prep", make_preprocessor(feature_set, columns, scale)), ("model", regressor)])
    if log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe
