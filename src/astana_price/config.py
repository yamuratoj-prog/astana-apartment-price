"""Project-wide constants: paths, schema definition, allowed values and ranges.

This module is the single source of truth for the data schema. The validation
module, the feature pipeline, the Pydantic API schemas and the web UI limits are
all checked against it (see ``tests/test_schema_consistency.py``).
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("APS_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "sample" / "apartments_synthetic.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# --- Data provenance labels -------------------------------------------------
SYNTHETIC_LABEL = "SYNTHETIC DEMO DATA"
SYNTHETIC_NOTICE = (
    "SYNTHETIC DEMO DATA: the model was trained on artificially generated data. "
    "Metrics and prices are NOT real-world performance until it is trained on real data."
)
CUSTOM_LABEL = "USER-PROVIDED DATASET"

CURRENT_YEAR = date.today().year

# --- Categorical schema (value -> Russian display label) --------------------
DISTRICTS: dict[str, str] = {
    "Алматы": "Алматинский район",
    "Есиль": "Есильский район",
    "Сарыарка": "Сарыаркинский район",
    "Байконур": "Байконурский район",
    "Нура": "Район Нура",
}
BUILDING_TYPES: dict[str, str] = {
    "panel": "Панельный",
    "brick": "Кирпичный",
    "monolith": "Монолитный",
}
CONDITIONS: dict[str, str] = {
    "needs_repair": "Требуется ремонт",
    "standard": "Обычное состояние",
    "renovated": "С ремонтом",
    "designer": "Дизайнерский ремонт",
}

# --- Numeric ranges (inclusive) ---------------------------------------------
RANGES: dict[str, tuple[int, int]] = {
    "total_area_m2": (15, 400),
    "kitchen_area_m2": (3, 100),
    "rooms": (1, 10),
    "floor": (1, 60),
    "floors_total": (1, 60),
    "year_built": (1950, CURRENT_YEAR + 3),
}
# Plausible price per square metre; outside this range rows only get a warning.
PRICE_PER_M2_RANGE: tuple[int, int] = (150_000, 3_000_000)

# --- Column groups -----------------------------------------------------------
TARGET = "price_kzt"
CATEGORICAL_FEATURES = ["district", "building_type", "condition"]
RAW_NUMERIC_FEATURES = [
    "total_area_m2",
    "kitchen_area_m2",
    "rooms",
    "floor",
    "floors_total",
    "year_built",
    "has_parking",
]
RAW_FEATURES = [
    "district",
    "total_area_m2",
    "kitchen_area_m2",
    "rooms",
    "floor",
    "floors_total",
    "year_built",
    "building_type",
    "condition",
    "has_parking",
]
RAW_COLUMNS = [*RAW_FEATURES, TARGET]
INTEGER_COLUMNS = ["rooms", "floor", "floors_total", "year_built"]
FLOAT_COLUMNS = ["total_area_m2", "kitchen_area_m2"]

ENGINEERED_FEATURES = [
    "floor_ratio",
    "is_first_floor",
    "is_last_floor",
    "building_age",
    "kitchen_ratio",
    "area_per_room",
]
# Numeric columns that enter the model after feature engineering.
MODEL_NUMERIC_FEATURES = [
    "total_area_m2",
    "kitchen_area_m2",
    "rooms",
    "floor",
    "floors_total",
    "year_built",
    "has_parking",
    *ENGINEERED_FEATURES,
]

# --- Training settings -------------------------------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
QUANTILES = (0.1, 0.9)
