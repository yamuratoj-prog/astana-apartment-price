"""Validate any CSV against the apartment schema and print a readable report.

Usage::

    python -m astana_price.data.validation path/to/data.csv

Exit code is 0 when no *errors* were found (warnings are allowed) and 1 otherwise.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from astana_price import config

BOOL_TOKENS = {"0", "1", "true", "false", "yes", "no", "да", "нет"}
TRUE_TOKENS = {"1", "true", "yes", "да"}
MAX_EXAMPLES = 5


@dataclass
class ValidationIssue:
    """A single finding of the validation."""

    severity: str  # "error" or "warning"
    check: str
    message: str
    count: int = 0
    example_rows: list[int] = field(default_factory=list)


@dataclass
class ValidationReport:
    """Result of validating a dataset."""

    n_rows: int
    issues: list[ValidationIssue] = field(default_factory=list)
    invalid_row_mask: pd.Series | None = None
    duplicate_row_mask: pd.Series | None = None

    @property
    def errors(self) -> list[ValidationIssue]:
        """Issues that make the data unusable as-is."""
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        """Suspicious but tolerated findings."""
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def is_valid(self) -> bool:
        """True when there are no errors."""
        return not self.errors

    @property
    def n_invalid_rows(self) -> int:
        """Number of rows with at least one row-level error."""
        return int(self.invalid_row_mask.sum()) if self.invalid_row_mask is not None else 0

    def to_text(self) -> str:
        """Render the report as human-readable text."""
        lines = [
            "=" * 72,
            "DATA VALIDATION REPORT",
            "=" * 72,
            f"Rows checked        : {self.n_rows}",
            f"Rows with errors    : {self.n_invalid_rows}",
            f"Errors / warnings   : {len(self.errors)} / {len(self.warnings)}",
            f"Verdict             : {'PASSED' if self.is_valid else 'FAILED'}",
            "-" * 72,
        ]
        if not self.issues:
            lines.append("No issues found.")
        for issue in self.issues:
            tag = "ERROR  " if issue.severity == "error" else "WARNING"
            lines.append(f"[{tag}] {issue.check}: {issue.message}")
            if issue.count:
                lines.append(f"          affected rows: {issue.count}")
            if issue.example_rows:
                shown = ", ".join(str(r) for r in issue.example_rows)
                lines.append(f"          e.g. CSV line(s): {shown}")
        lines.append("=" * 72)
        return "\n".join(lines)


class _Collector:
    """Accumulates issues and the row-level invalid mask."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df
        self.issues: list[ValidationIssue] = []
        self.invalid = pd.Series(False, index=df.index)

    def flag(
        self,
        mask: pd.Series,
        check: str,
        message: str,
        severity: str = "error",
        mark_invalid: bool = True,
    ) -> None:
        mask = mask.fillna(False).astype(bool)
        count = int(mask.sum())
        if count == 0:
            return
        # CSV line number = row position + 2 (header line, then 1-based numbering).
        examples = [int(p) + 2 for p in np.flatnonzero(mask.to_numpy())[:MAX_EXAMPLES]]
        self.issues.append(ValidationIssue(severity, check, message, count, examples))
        if severity == "error" and mark_invalid:
            self.invalid |= mask


def _numeric(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce")


def _as_bool_token(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.lower()


def validate_dataframe(df: pd.DataFrame) -> ValidationReport:
    """Validate a DataFrame against the schema documented in ``data/README.md``."""
    report = ValidationReport(n_rows=len(df))
    missing_cols = [c for c in config.RAW_COLUMNS if c not in df.columns]
    if missing_cols:
        report.issues.append(
            ValidationIssue("error", "schema", f"missing required columns: {missing_cols}")
        )
        report.invalid_row_mask = pd.Series(True, index=df.index)
        return report

    extra_cols = [c for c in df.columns if c not in config.RAW_COLUMNS]
    col = _Collector(df)
    if extra_cols:
        col.issues.append(
            ValidationIssue(
                "warning", "schema", f"unknown extra columns will be ignored: {extra_cols}"
            )
        )

    # Missing values
    for name in config.RAW_COLUMNS:
        col.flag(df[name].isna(), "missing", f"column '{name}' has missing values")

    # Types and ranges for numeric columns
    nums: dict[str, pd.Series] = {}
    for name in [*config.INTEGER_COLUMNS, *config.FLOAT_COLUMNS, config.TARGET]:
        num = _numeric(df, name)
        nums[name] = num
        col.flag(df[name].notna() & num.isna(), "type", f"column '{name}' must be numeric")
        if name in config.INTEGER_COLUMNS:
            col.flag(
                num.notna() & (num % 1 != 0), "type", f"column '{name}' must contain whole numbers"
            )
        if name in config.RANGES:
            lo, hi = config.RANGES[name]
            col.flag(
                num.notna() & ((num < lo) | (num > hi)),
                "range",
                f"column '{name}' must be within [{lo}, {hi}]",
            )
    col.flag(nums[config.TARGET] <= 0, "range", f"column '{config.TARGET}' must be positive")

    # Boolean column
    tokens = _as_bool_token(df["has_parking"])
    col.flag(
        df["has_parking"].notna() & ~tokens.isin(BOOL_TOKENS),
        "type",
        "column 'has_parking' must be 0/1 or true/false",
    )

    # Cross-field consistency
    col.flag(
        nums["floor"] > nums["floors_total"],
        "consistency",
        "'floor' must not exceed 'floors_total'",
    )
    col.flag(
        nums["kitchen_area_m2"] >= nums["total_area_m2"],
        "consistency",
        "'kitchen_area_m2' must be smaller than 'total_area_m2'",
    )

    # Allowed categories
    allowed = {
        "district": config.DISTRICTS,
        "building_type": config.BUILDING_TYPES,
        "condition": config.CONDITIONS,
    }
    for name, values in allowed.items():
        col.flag(
            df[name].notna() & ~df[name].isin(list(values)),
            "category",
            f"column '{name}' must be one of {list(values)}",
        )

    # Plausibility (warning only)
    ppm2 = nums[config.TARGET] / nums["total_area_m2"]
    lo, hi = config.PRICE_PER_M2_RANGE
    col.flag(
        (ppm2 < lo) | (ppm2 > hi),
        "plausibility",
        f"price per m2 outside the plausible range [{lo:,}, {hi:,}] KZT (possible outliers)",
        severity="warning",
        mark_invalid=False,
    )

    # Duplicates (warning; removed during preprocessing)
    dup = df.duplicated(subset=config.RAW_COLUMNS, keep="first")
    col.flag(
        dup,
        "duplicates",
        "exact duplicate rows (all columns equal) - the first copy is kept",
        severity="warning",
        mark_invalid=False,
    )

    report.issues = col.issues
    report.invalid_row_mask = col.invalid
    report.duplicate_row_mask = dup
    return report


def validate_csv(path: str | Path) -> tuple[pd.DataFrame, ValidationReport]:
    """Read a CSV (all columns as-is) and validate it."""
    df = pd.read_csv(path)
    return df, validate_dataframe(df)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: validate a CSV and print the report."""
    parser = argparse.ArgumentParser(description="Validate an apartments CSV against the schema.")
    parser.add_argument("csv", type=Path, help="path to the CSV file")
    args = parser.parse_args(argv)
    try:
        _, report = validate_csv(args.csv)
    except FileNotFoundError:
        print(f"File not found: {args.csv}", file=sys.stderr)
        return 2
    print(report.to_text())
    return 0 if report.is_valid else 1


if __name__ == "__main__":
    sys.exit(main())
