"""Aggregate statistics served by ``GET /stats/districts``."""

from __future__ import annotations

import pandas as pd

from astana_price import config


def compute_district_stats(df: pd.DataFrame) -> list[dict]:
    """Average and median price per m2 for each district of a clean DataFrame."""
    frame = df.assign(price_per_m2=df[config.TARGET] / df["total_area_m2"])
    grouped = frame.groupby("district")["price_per_m2"].agg(["mean", "median", "count"])
    stats = []
    for district in config.DISTRICTS:
        if district not in grouped.index:
            continue
        row = grouped.loc[district]
        stats.append(
            {
                "district": district,
                "label": config.DISTRICTS[district],
                "avg_price_per_m2_kzt": int(round(row["mean"])),
                "median_price_per_m2_kzt": int(round(row["median"])),
                "listings": int(row["count"]),
            }
        )
    return stats
