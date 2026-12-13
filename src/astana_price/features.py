"""Feature engineering shared by training and serving.

The same function is embedded in the saved scikit-learn pipeline, so raw API input
and raw CSV rows go through exactly the same transformations.
"""

from __future__ import annotations

import pandas as pd

from astana_price import config


def add_engineered_features(
    df: pd.DataFrame, reference_year: int = config.CURRENT_YEAR
) -> pd.DataFrame:
    """Add floor_ratio, is_first_floor, is_last_floor, building_age, kitchen_ratio, area_per_room.

    reference_year is fixed at training time so building_age stays the same when serving later.
    """
    out = df.copy()
    out["has_parking"] = out["has_parking"].astype(int)
    out["floor_ratio"] = out["floor"] / out["floors_total"]
    out["is_first_floor"] = (out["floor"] == 1).astype(int)
    out["is_last_floor"] = (out["floor"] == out["floors_total"]).astype(int)
    out["building_age"] = (reference_year - out["year_built"]).clip(lower=0)
    out["kitchen_ratio"] = out["kitchen_area_m2"] / out["total_area_m2"]
    out["area_per_room"] = out["total_area_m2"] / out["rooms"]
    return out
