"""The API schema, the training schema, the validator and the UI must agree."""

from __future__ import annotations

import re
from pathlib import Path
from typing import get_args

import pandas as pd

from astana_price import config
from astana_price.data import validation
from astana_price.schemas import ApartmentFeatures, BuildingType, Condition, District

STATIC = Path(__file__).resolve().parents[1] / "src" / "astana_price" / "api" / "static"


def test_api_fields_match_training_features():
    assert set(ApartmentFeatures.model_fields) == set(config.RAW_FEATURES)


def test_literals_match_config():
    assert get_args(District) == tuple(config.DISTRICTS)
    assert get_args(BuildingType) == tuple(config.BUILDING_TYPES)
    assert get_args(Condition) == tuple(config.CONDITIONS)


def test_numeric_limits_match_config():
    for name, (lo, hi) in config.RANGES.items():
        meta = {type(m).__name__: m for m in ApartmentFeatures.model_fields[name].metadata}
        assert meta["Ge"].ge == lo, name
        assert meta["Le"].le == hi, name


def test_schema_columns_and_target():
    assert [*config.RAW_FEATURES, config.TARGET] == config.RAW_COLUMNS
    assert config.TARGET not in ApartmentFeatures.model_fields


def test_example_payload_is_accepted_by_validator(valid_payload):
    row = {**valid_payload, "has_parking": int(valid_payload["has_parking"]), "price_kzt": 8e7}
    assert validation.validate_dataframe(pd.DataFrame([row])).is_valid
    assert ApartmentFeatures(**valid_payload)


def test_ui_limits_match_config():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    found = {
        name: (int(lo), int(hi))
        for name, lo, hi in re.findall(r"(\w+): \{ min: (\d+), max: (\d+) \}", js)
    }
    for name, (lo, hi) in config.RANGES.items():
        if name != "year_built":
            assert found[name] == (lo, hi), name
    # year_built's upper bound is computed from the current year in the browser.
    assert f"year_built: {{ min: {config.RANGES['year_built'][0]}, max: CURRENT_YEAR + 3 }}" in js


def test_ui_defaults_use_allowed_values():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for value in re.findall(r'district: "([^"]+)"', js):
        assert value in config.DISTRICTS
    for value in re.findall(r'building_type: "([^"]+)"', js):
        assert value in config.BUILDING_TYPES
    for value in re.findall(r'condition: "([^"]+)"', js):
        assert value in config.CONDITIONS


def test_synthetic_generator_output_is_valid_and_deterministic(generator):
    first = generator.generate(300, seed=1)
    again = generator.generate(300, seed=1)
    assert first.equals(again)
    assert validation.validate_dataframe(first).is_valid
    assert list(first.columns) == config.RAW_COLUMNS
