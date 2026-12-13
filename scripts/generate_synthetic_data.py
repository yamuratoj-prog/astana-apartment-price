"""Generate a realistic SYNTHETIC apartment dataset for Astana.

The data is artificial. It exists only so the pipeline, API and UI can be demonstrated
end to end. Models trained on it say nothing about real market prices.

Usage::

    python scripts/generate_synthetic_data.py --rows 5000 --seed 42 \
        --out data/sample/apartments_synthetic.csv
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from astana_price.data.validation import validate_dataframe  # noqa: E402

DEFAULT_OUT = ROOT / "data" / "sample" / "apartments_synthetic.csv"

# Base price per m2 in KZT for an "average" apartment (assumed, not measured).
DISTRICT_BASE_PPM2 = {
    "Есиль": 950_000,
    "Нура": 760_000,
    "Алматы": 700_000,
    "Байконур": 640_000,
    "Сарыарка": 600_000,
}
DISTRICT_WEIGHTS = {"Есиль": 0.28, "Нура": 0.12, "Алматы": 0.24, "Байконур": 0.16, "Сарыарка": 0.20}
TYPE_FACTOR = {"panel": 0.93, "brick": 1.00, "monolith": 1.07}
CONDITION_FACTOR = {"needs_repair": 0.85, "standard": 1.00, "renovated": 1.10, "designer": 1.25}
MAX_YEAR = date.today().year


def _sample_year(rng: np.random.Generator, n: int) -> np.ndarray:
    """Astana is a young city: most housing was built after 2008."""
    era = rng.choice(3, size=n, p=[0.15, 0.25, 0.60])
    low = np.array([1960, 1991, 2009])[era]
    high = np.array([1990, 2008, MAX_YEAR])[era]
    return rng.integers(low, high + 1)


def _sample_building_type(rng: np.random.Generator, years: np.ndarray) -> np.ndarray:
    probs = {
        "old": [0.60, 0.35, 0.05],  # panel, brick, monolith
        "mid": [0.25, 0.40, 0.35],
        "new": [0.10, 0.20, 0.70],
    }
    types = np.array(["panel", "brick", "monolith"])
    out = np.empty(len(years), dtype=object)
    for key, mask in {
        "old": years < 1995,
        "mid": (years >= 1995) & (years < 2010),
        "new": years >= 2010,
    }.items():
        out[mask] = rng.choice(types, size=int(mask.sum()), p=probs[key])
    return out


def _sample_floors_total(
    rng: np.random.Generator, years: np.ndarray, types: np.ndarray
) -> np.ndarray:
    n = len(years)
    result = np.empty(n, dtype=int)
    old = years < 1995
    result[old] = rng.choice([4, 5, 9], size=int(old.sum()), p=[0.2, 0.5, 0.3])
    mid = (years >= 1995) & (years < 2010)
    result[mid] = rng.choice([5, 9, 12, 16], size=int(mid.sum()), p=[0.15, 0.35, 0.30, 0.20])
    new = ~old & ~mid
    result[new] = rng.choice(
        [9, 12, 16, 18, 22, 25, 30],
        size=int(new.sum()),
        p=[0.10, 0.20, 0.25, 0.15, 0.15, 0.10, 0.05],
    )
    # Panel buildings are never very tall.
    tall_panel = (types == "panel") & (result > 12)
    result[tall_panel] = rng.choice([9, 12], size=int(tall_panel.sum()))
    return result


def generate(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic dataset with plausible price logic.

    Price logic: base price per m2 by district, adjusted by building age, building type,
    condition, floor (first/last floors are cheaper), apartment size (small flats cost
    more per m2), parking, multiplicative log-normal noise, plus ~0.6% outliers.
    """
    rng = np.random.default_rng(seed)
    n = n_rows

    districts = rng.choice(list(DISTRICT_WEIGHTS), size=n, p=list(DISTRICT_WEIGHTS.values()))
    year = _sample_year(rng, n)
    btype = _sample_building_type(rng, year)
    floors_total = _sample_floors_total(rng, year, btype)
    floor = np.array([rng.integers(1, ft + 1) for ft in floors_total])

    area = np.clip(rng.lognormal(mean=np.log(60), sigma=0.32, size=n), 18, 250).round(1)
    rooms = np.clip(np.round((area - 10) / 22 + rng.normal(0, 0.4, n)), 1, 7).astype(int)
    kitchen = np.clip(area * rng.uniform(0.12, 0.22, n), 5, 30).round(1)
    kitchen = np.minimum(kitchen, area * 0.4).round(1)

    cond_probs = np.where(year < 1995, 0.30, np.where(year < 2009, 0.18, 0.08))
    condition = np.empty(n, dtype=object)
    for i in range(n):
        p_repair = cond_probs[i]
        rest = 1 - p_repair
        condition[i] = rng.choice(
            ["needs_repair", "standard", "renovated", "designer"],
            p=[p_repair, rest * 0.50, rest * 0.35, rest * 0.15],
        )
    parking_p = np.where(year >= 2012, 0.45, 0.15)
    parking = (rng.random(n) < parking_p).astype(int)

    base = np.array([DISTRICT_BASE_PPM2[d] for d in districts], dtype=float)
    age_factor = np.clip(1.0 + 0.012 * (np.minimum(year, 2025) - 2000), 0.75, 1.30)
    type_factor = np.array([TYPE_FACTOR[t] for t in btype])
    cond_factor = np.array([CONDITION_FACTOR[c] for c in condition])
    floor_factor = np.where(
        floor == 1, 0.92, np.where((floor == floors_total) & (floors_total >= 5), 0.95, 1.0)
    )
    size_factor = np.clip((65 / area) ** 0.12, 0.85, 1.25)
    parking_factor = np.where(parking == 1, 1.04, 1.0)
    noise = rng.lognormal(mean=0.0, sigma=0.07, size=n)

    ppm2 = (
        base
        * age_factor
        * type_factor
        * cond_factor
        * floor_factor
        * size_factor
        * parking_factor
        * noise
    )

    # A few outliers: dumped distressed sales or unusually expensive listings.
    outlier = rng.random(n) < 0.006
    ppm2[outlier] *= rng.choice(
        [rng.uniform(0.45, 0.65), rng.uniform(1.6, 2.4)], size=int(outlier.sum())
    )

    price = (ppm2 * area / 100_000).round() * 100_000
    return pd.DataFrame(
        {
            "district": districts,
            "total_area_m2": area,
            "kitchen_area_m2": kitchen,
            "rooms": rooms,
            "floor": floor,
            "floors_total": floors_total,
            "year_built": year,
            "building_type": btype,
            "condition": condition,
            "has_parking": parking,
            "price_kzt": price.astype("int64"),
        }
    )


def main(argv: list[str] | None = None) -> int:
    """CLI: generate, validate and save the synthetic dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    df = generate(args.rows, args.seed)
    report = validate_dataframe(df)
    if not report.is_valid:
        print(report.to_text())
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"*** SYNTHETIC DEMO DATA *** wrote {len(df)} rows to {args.out}")
    print("Metrics from models trained on this file are NOT real-world performance.")
    print(
        f"Median price: {df.price_kzt.median():,.0f} KZT; "
        f"median price/m2: {(df.price_kzt / df.total_area_m2).median():,.0f} KZT"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
