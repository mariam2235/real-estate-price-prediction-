"""Request/response schemas. Validation rejects impossible or malformed inputs (HTTP 422);
inputs that are valid but outside the training data's range are accepted with a warning."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

NEIGHBORHOODS = {
    "Blmngtn": "Bloomington Heights", "Blueste": "Bluestem", "BrDale": "Briardale", "BrkSide": "Brookside",
    "ClearCr": "Clear Creek", "CollgCr": "College Creek", "Crawfor": "Crawford", "Edwards": "Edwards",
    "Gilbert": "Gilbert", "Greens": "Greens", "GrnHill": "Green Hills", "IDOTRR": "Iowa DOT and Rail Road",
    "Landmrk": "Landmark", "MeadowV": "Meadow Village", "Mitchel": "Mitchell", "NAmes": "North Ames",
    "NoRidge": "Northridge", "NPkVill": "Northpark Villa", "NridgHt": "Northridge Heights",
    "NWAmes": "Northwest Ames", "OldTown": "Old Town", "SWISU": "South & West of Iowa State University",
    "Sawyer": "Sawyer", "SawyerW": "Sawyer West", "Somerst": "Somerset", "StoneBr": "Stone Brook",
    "Timber": "Timberland", "Veenker": "Veenker",
}
BLDG_TYPES = {"1Fam": "Single-family detached", "2fmCon": "Two-family conversion", "Duplex": "Duplex",
              "TwnhsE": "Townhouse (end unit)", "Twnhs": "Townhouse (inside unit)"}
HOUSE_STYLES = {"1Story": "One story", "1.5Fin": "1.5 story, upper level finished",
                "1.5Unf": "1.5 story, upper level unfinished", "2Story": "Two story",
                "2.5Fin": "2.5 story, upper level finished", "2.5Unf": "2.5 story, upper level unfinished",
                "SFoyer": "Split foyer", "SLvl": "Split level"}
KITCHEN_QUAL = {"Ex": "Excellent", "Gd": "Good", "TA": "Typical / average", "Fa": "Fair", "Po": "Poor"}
CENTRAL_AIR = {"Y": "Yes", "N": "No"}

Neighborhood = Literal[tuple(NEIGHBORHOODS)]
BldgType = Literal[tuple(BLDG_TYPES)]
HouseStyle = Literal[tuple(HOUSE_STYLES)]
KitchenQual = Literal[tuple(KITCHEN_QUAL)]
CentralAir = Literal[tuple(CENTRAL_AIR)]


class PropertyInput(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "gr_liv_area": 1500, "total_bsmt_sf": 1000, "lot_area": 9000, "overall_qual": 6,
        "year_built": 1995, "year_remod_add": 2002, "bedroom_abvgr": 3, "totrms_abvgrd": 7,
        "full_bath": 2, "half_bath": 1, "garage_cars": 2, "fireplaces": 1,
        "neighborhood": "CollgCr", "bldg_type": "1Fam", "house_style": "2Story",
        "kitchen_qual": "Gd", "central_air": "Y"}})

    gr_liv_area: float = Field(..., gt=0, le=10000, description="Above-ground living area, sq ft")
    total_bsmt_sf: float = Field(0, ge=0, le=10000, description="Basement area, sq ft (0 = no basement)")
    lot_area: float = Field(..., gt=0, le=250000, description="Lot size, sq ft")
    overall_qual: int = Field(..., ge=1, le=10, description="Overall material and finish, 1 (very poor) - 10 (excellent)")
    year_built: int = Field(..., ge=1800, le=2030)
    year_remod_add: int = Field(..., ge=1800, le=2030, description="Remodel year; same as year_built if never remodelled")
    bedroom_abvgr: int = Field(..., ge=0, le=12, description="Bedrooms above ground")
    totrms_abvgrd: int = Field(..., ge=1, le=20, description="Rooms above ground, excluding bathrooms")
    full_bath: int = Field(..., ge=0, le=6)
    half_bath: int = Field(0, ge=0, le=4)
    garage_cars: int = Field(0, ge=0, le=6, description="Garage capacity in cars (0 = no garage)")
    fireplaces: int = Field(0, ge=0, le=5)
    neighborhood: Neighborhood
    bldg_type: BldgType
    house_style: HouseStyle
    kitchen_qual: KitchenQual
    central_air: CentralAir

    @model_validator(mode="after")
    def consistent(self):
        if self.year_remod_add < self.year_built:
            raise ValueError("year_remod_add cannot be earlier than year_built")
        if self.bedroom_abvgr > self.totrms_abvgrd:
            raise ValueError("bedroom_abvgr cannot exceed totrms_abvgrd (bedrooms are counted in rooms)")
        return self


class Prediction(BaseModel):
    prediction_id: str
    estimated_price: float
    price_range_low: float
    price_range_high: float
    range_coverage: float
    currency: str
    area_unit: str
    model_version: str
    warnings: list[str]
    disclaimer: str


class BatchRequest(BaseModel):
    properties: list[PropertyInput] = Field(..., min_length=1, max_length=500)


class Feedback(BaseModel):
    prediction_id: str
    actual_sale_price: float | None = Field(None, gt=0, description="Real sale price in USD, if known")
    flagged_wrong: bool = False
    comment: str | None = Field(None, max_length=500)

    @model_validator(mode="after")
    def something_to_record(self):
        if self.actual_sale_price is None and not self.flagged_wrong:
            raise ValueError("send actual_sale_price, flagged_wrong=true, or both")
        return self
