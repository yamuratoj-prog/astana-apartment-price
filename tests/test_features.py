from __future__ import annotations

import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from astana_price import config
from astana_price.data.preprocessing import build_pipeline, from_log, split_features_target, to_log
from astana_price.features import add_engineered_features


def _frame(**overrides) -> pd.DataFrame:
    row = {
        "district": "Есиль",
        "total_area_m2": 60.0,
        "kitchen_area_m2": 12.0,
        "rooms": 2,
        "floor": 1,
        "floors_total": 10,
        "year_built": 2010,
        "building_type": "brick",
        "condition": "standard",
        "has_parking": True,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_engineered_values():
    out = add_engineered_features(_frame(floor=10), reference_year=2025).iloc[0]
    assert out["floor_ratio"] == pytest.approx(1.0)
    assert out["is_first_floor"] == 0
    assert out["is_last_floor"] == 1
    assert out["building_age"] == 15
    assert out["kitchen_ratio"] == pytest.approx(0.2)
    assert out["area_per_room"] == pytest.approx(30.0)
    assert out["has_parking"] == 1


def test_first_floor_flag_and_all_columns_present():
    out = add_engineered_features(_frame(floor=1))
    assert out.loc[0, "is_first_floor"] == 1
    assert set(config.ENGINEERED_FEATURES) <= set(out.columns)
    assert set(config.MODEL_NUMERIC_FEATURES) <= set(out.columns)


def test_building_age_never_negative():
    out = add_engineered_features(_frame(year_built=2030), reference_year=2026)
    assert out.loc[0, "building_age"] == 0


def test_input_not_mutated():
    df = _frame()
    add_engineered_features(df)
    assert "floor_ratio" not in df.columns


def test_log_roundtrip():
    prices = pd.Series([1e7, 5e7, 1.2e8])
    assert from_log(to_log(prices)) == pytest.approx(prices.to_numpy())


def test_split_features_target(small_df):
    X, y = split_features_target(small_df)
    assert list(X.columns) == config.RAW_FEATURES
    assert len(y) == len(small_df)


@pytest.mark.parametrize("scale", [True, False])
def test_pipeline_handles_unknown_category(small_df, scale):
    X, y = split_features_target(small_df)
    pipe = build_pipeline(Ridge(), scale_numeric=scale).fit(X, y)
    unseen = X.head(2).copy()
    unseen["district"] = "Неизвестный"
    assert len(pipe.predict(unseen)) == 2
