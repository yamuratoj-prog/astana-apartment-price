"""OPTIONAL TEMPLATE: turn listings from a source YOU provide into the project CSV schema.

This file is a skeleton. It deliberately does NOT scrape any website.

Before you collect or use data from any third party, you are responsible for:

* respecting the target site's ``robots.txt`` and its Terms of Use (many sites forbid
  automated collection; if in doubt, ask for permission or use an official API/export);
* rate limiting any network access so you never burden the service;
* not collecting or publishing personal data (names, phone numbers, exact addresses of
  private persons, seller IDs). This template keeps only the schema columns, so such
  fields are dropped by construction;
* complying with applicable law (for example data-protection and copyright rules).

Typical flow::

    1. Obtain listings legitimately (official export, API with a key, your own dataset,
       a partner's file, manual entry).
    2. Describe how its columns map to the schema in COLUMN_MAP / VALUE_MAPS below.
    3. python scripts/collect_listings_template.py --source my_export.csv \
           --out data/raw/listings.csv
    4. python -m astana_price.data.validation data/raw/listings.csv
    5. python -m astana_price.train --data data/raw/listings.csv \
           --data-label "Collected listings 2026-01 (own export)"
"""

from __future__ import annotations

import argparse
import sys
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from astana_price import config  # noqa: E402
from astana_price.data.validation import validate_dataframe  # noqa: E402

# Left: column name in YOUR source. Right: column name in the project schema.
COLUMN_MAP: dict[str, str] = {
    "district_name": "district",
    "area_total": "total_area_m2",
    "area_kitchen": "kitchen_area_m2",
    "room_count": "rooms",
    "floor": "floor",
    "floors": "floors_total",
    "build_year": "year_built",
    "house_type": "building_type",
    "repair": "condition",
    "parking": "has_parking",
    "price": "price_kzt",
}

# Translate your source's category values to the allowed schema values.
VALUE_MAPS: dict[str, dict[str, str]] = {
    "building_type": {"панельный": "panel", "кирпичный": "brick", "монолитный": "monolith"},
    "condition": {
        "требует ремонта": "needs_repair",
        "средний": "standard",
        "хороший": "renovated",
        "дизайнерский": "designer",
    },
}


class ListingSource(ABC):
    """Anything that can yield raw listing records (dicts) using YOUR column names."""

    @abstractmethod
    def records(self) -> Iterator[dict]:
        """Yield one raw record per listing."""


class LocalFileSource(ListingSource):
    """Reads a CSV or JSON-lines file that you obtained legitimately."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def records(self) -> Iterator[dict]:
        if self.path.suffix.lower() == ".jsonl":
            frame = pd.read_json(self.path, lines=True)
        else:
            frame = pd.read_csv(self.path)
        yield from frame.to_dict(orient="records")


# To add a network source (official API, partner feed), subclass ListingSource, honour
# the provider's rate limits (for example ``time.sleep`` between requests) and its terms,
# and yield records. Nothing else in this script needs to change.


def normalise(records: Iterator[dict]) -> pd.DataFrame:
    """Map raw records to the project schema; unknown (possibly personal) fields are dropped."""
    raw = pd.DataFrame(list(records))
    missing = [c for c in COLUMN_MAP if c not in raw.columns]
    if missing:
        raise ValueError(f"Source is missing expected columns {missing}; adjust COLUMN_MAP.")
    df = raw[list(COLUMN_MAP)].rename(columns=COLUMN_MAP)
    for column, mapping in VALUE_MAPS.items():
        df[column] = df[column].astype("string").str.strip().str.lower().map(mapping)
    return df[config.RAW_COLUMNS]


def main(argv: list[str] | None = None) -> int:
    """CLI: normalise a user-provided file and report schema problems."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", type=Path, required=True, help="CSV or .jsonl you provide")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "raw" / "listings.csv")
    args = parser.parse_args(argv)

    df = normalise(LocalFileSource(args.source).records())
    report = validate_dataframe(df)
    print(report.to_text())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")
    return 0 if report.is_valid else 1


if __name__ == "__main__":
    sys.exit(main())
