"""Load, clean, scope and split the Ames Housing data.

Run:  python -m realestate.data
"""
from __future__ import annotations

import json
import re

import pandas as pd

from . import config as C

# In the Ames documentation a missing value in these columns means the house
# does not have the feature (no pool, no garage, no alley...). It is not unknown.
NA_MEANS_NONE = [
    "alley", "bsmt_qual", "bsmt_cond", "bsmt_exposure", "bsmtfin_type_1", "bsmtfin_type_2",
    "fireplace_qu", "garage_type", "garage_finish", "garage_qual", "garage_cond",
    "pool_qc", "fence", "misc_feature", "mas_vnr_type",
]
# Numeric areas/counts that are missing only because the feature is absent.
NA_MEANS_ZERO = [
    "mas_vnr_area", "bsmtfin_sf_1", "bsmtfin_sf_2", "bsmt_unf_sf", "total_bsmt_sf",
    "bsmt_full_bath", "bsmt_half_bath", "garage_cars", "garage_area",
]
_SPECIAL = {"1st Flr SF": "first_flr_sf", "2nd Flr SF": "second_flr_sf", "3Ssn Porch": "three_ssn_porch",
            "SalePrice": C.TARGET, "Unnamed: 0": "unnamed_0"}


def snake(col: str) -> str:
    if col in _SPECIAL:
        return _SPECIAL[col]
    return re.sub(r"[^0-9a-z]+", "_", col.lower()).strip("_")


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(C.RAW_CSV)
    df.columns = [snake(c) for c in df.columns]
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic cleaning that uses no statistics from the data (safe before splitting)."""
    df = df.copy()
    for c in NA_MEANS_NONE:
        df[c] = df[c].fillna("None")
    for c in NA_MEANS_ZERO:
        df[c] = df[c].fillna(0)
    # MS SubClass is a code, not a quantity
    df["ms_subclass"] = df["ms_subclass"].astype(str)
    # 'garage_yr_blt' is missing when there is no garage; left NaN for the imputer.
    # One known typo in the source: a garage built in 2207.
    df.loc[df["garage_yr_blt"] > 2010, "garage_yr_blt"] = df["year_built"]
    return df


def apply_scope(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Restrict rows to the target definition and record how many each rule removed."""
    log = {"raw_rows": int(len(df))}
    m_zone = df["ms_zoning"].isin(C.RESIDENTIAL_ZONES)
    log["removed_non_residential_zoning"] = int((~m_zone).sum())
    df = df[m_zone]
    m_sale = df["sale_condition"].isin(C.MARKET_SALE_CONDITIONS)
    log["removed_non_market_sales"] = int((~m_sale).sum())
    df = df[m_sale]
    m_area = df["gr_liv_area"] <= C.MAX_LIVING_AREA
    log["removed_living_area_over_4000"] = int((~m_area).sum())
    df = df[m_area]
    log["rows_in_scope"] = int(len(df))
    return df.reset_index(drop=True), log


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological hold-out: 2010 sales are never seen during training or tuning."""
    test = df[df["yr_sold"] == C.TEST_YEAR]
    train = df[df["yr_sold"] < C.TEST_YEAR]
    assert set(train["pid"]).isdisjoint(set(test["pid"])), "a property appears in both splits"
    return train.reset_index(drop=True), test.reset_index(drop=True)


def build() -> dict:
    df = apply_scope(clean(load_raw()))
    scoped, log = df
    train, test = split(scoped)
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(C.PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(C.PROCESSED_DIR / "test.csv", index=False)
    log.update({
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "train_years": sorted(int(y) for y in train["yr_sold"].unique()),
        "test_years": sorted(int(y) for y in test["yr_sold"].unique()),
        "duplicate_pids": int(scoped["pid"].duplicated().sum()),
    })
    (C.PROCESSED_DIR / "split_summary.json").write_text(json.dumps(log, indent=2))
    return log


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(C.PROCESSED_DIR / "train.csv")
    test = pd.read_csv(C.PROCESSED_DIR / "test.csv")
    for d in (train, test):
        d["ms_subclass"] = d["ms_subclass"].astype(str)
    return train, test


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
