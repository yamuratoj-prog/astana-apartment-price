"""Load a dataset from CSV, validate it and return a clean DataFrame."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from astana_price.data.preprocessing import clean_dataframe
from astana_price.data.validation import ValidationReport, validate_dataframe

logger = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Raised when a dataset is too broken to train on."""


def load_dataset(
    path: str | Path, max_invalid_fraction: float = 0.05
) -> tuple[pd.DataFrame, ValidationReport]:
    """Read the CSV, validate it, drop bad rows and return (clean_df, report).

    Raises DataValidationError on schema errors or if more than
    max_invalid_fraction of the rows are invalid.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    raw = pd.read_csv(path)
    report = validate_dataframe(raw)
    logger.info("\n%s", report.to_text())
    if any(i.check == "schema" and i.severity == "error" for i in report.issues):
        raise DataValidationError(f"Schema mismatch in {path}:\n{report.to_text()}")
    if len(raw) == 0:
        raise DataValidationError(f"Dataset {path} is empty")
    fraction = report.n_invalid_rows / len(raw)
    if fraction > max_invalid_fraction:
        raise DataValidationError(
            f"{fraction:.1%} of rows are invalid (limit {max_invalid_fraction:.0%}):\n"
            f"{report.to_text()}"
        )
    return clean_dataframe(raw, report), report
