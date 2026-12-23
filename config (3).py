"""Central configuration: paths, target definition, feature sets, split rules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "ames_housing.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"
MLFLOW_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT = "ames-price-prediction"
REGISTERED_MODEL_NAME = "ames-price-model"

RANDOM_STATE = 42

# ---------------------------------------------------------------- target
TARGET = "sale_price"          # US dollars, nominal, at the time of sale (2006-2010)
CURRENCY = "USD"
AREA_UNIT = "sq ft"

# ---------------------------------------------------------------- scope filters
# The target is the market price of a residential property in an ordinary sale.
RESIDENTIAL_ZONES = {"RL", "RM", "FV", "RH"}       # drops commercial, industrial, agricultural
MARKET_SALE_CONDITIONS = {"Normal", "Partial"}     # drops foreclosures, family sales, etc.
MAX_LIVING_AREA = 4000                             # De Cock (2011) recommends removing > 4000 sq ft

# ---------------------------------------------------------------- split
# Time-based hold-out: every 2010 sale is the test set; 2006-2009 is training.
TEST_YEAR = 2010

# ---------------------------------------------------------------- columns
ID_COLUMNS = ["unnamed_0", "order", "pid"]          # identifiers: never features
# Columns that describe the sale itself, not the property. Kept out of the
# deployed model because a user valuing a house does not know them yet.
SALE_COLUMNS = ["mo_sold", "yr_sold", "sale_type", "sale_condition"]

# Feature set used by the deployed model / web form (what a user can enter).
DEPLOY_NUMERIC = [
    "gr_liv_area",      # above-ground living area, sq ft
    "total_bsmt_sf",    # basement area, sq ft
    "lot_area",         # lot size, sq ft
    "overall_qual",     # 1-10 overall material and finish
    "year_built",
    "year_remod_add",   # remodel year (= year built if never remodelled)
    "bedroom_abvgr",
    "totrms_abvgrd",    # rooms above ground, excluding bathrooms
    "full_bath",
    "half_bath",
    "garage_cars",
    "fireplaces",
]
DEPLOY_CATEGORICAL = [
    "neighborhood",
    "bldg_type",
    "house_style",
    "kitchen_qual",
    "central_air",
]
DEPLOY_FEATURES = DEPLOY_NUMERIC + DEPLOY_CATEGORICAL

# Ordinal quality scales (used in the full feature set)
QUALITY_ORDER = ["None", "Po", "Fa", "TA", "Gd", "Ex"]

# Interval: split-conformal, 90% coverage target
INTERVAL_COVERAGE = 0.90
