from __future__ import annotations

import pandas as pd
import pytest

from astana_price import config
from astana_price.data import validation
from astana_price.data.loading import DataValidationError, load_dataset
from astana_price.data.preprocessing import clean_dataframe


def _row(**overrides) -> dict:
    row = {
        "district": "Есиль",
        "total_area_m2": 60.0,
        "kitchen_area_m2": 10.0,
        "rooms": 2,
        "floor": 3,
        "floors_total": 9,
        "year_built": 2015,
        "building_type": "brick",
        "condition": "standard",
        "has_parking": 0,
        "price_kzt": 50_000_000,
    }
    row.update(overrides)
    return row


def _checks(report) -> set[str]:
    return {i.check for i in report.errors}


def test_clean_data_passes(small_df):
    report = validation.validate_dataframe(small_df)
    assert report.is_valid
    assert report.n_invalid_rows == 0
    assert "PASSED" in report.to_text()


def test_missing_column_is_schema_error():
    df = pd.DataFrame([_row()]).drop(columns=["district"])
    report = validation.validate_dataframe(df)
    assert not report.is_valid
    assert "schema" in _checks(report)


def test_extra_column_is_warning():
    df = pd.DataFrame([_row(extra=1)])
    report = validation.validate_dataframe(df)
    assert report.is_valid
    assert any(i.check == "schema" for i in report.warnings)


@pytest.mark.parametrize(
    ("overrides", "check"),
    [
        ({"total_area_m2": 10}, "range"),
        ({"total_area_m2": 500}, "range"),
        ({"rooms": 0}, "range"),
        ({"rooms": 2.5}, "type"),
        ({"year_built": 1900}, "range"),
        ({"price_kzt": -5}, "range"),
        ({"floor": 12, "floors_total": 9}, "consistency"),
        ({"kitchen_area_m2": 70.0}, "consistency"),
        ({"district": "Москва"}, "category"),
        ({"building_type": "wood"}, "category"),
        ({"condition": "ruined"}, "category"),
        ({"has_parking": "maybe"}, "type"),
        ({"district": None}, "missing"),
        ({"total_area_m2": "abc"}, "type"),
    ],
)
def test_row_level_errors(overrides, check):
    report = validation.validate_dataframe(pd.DataFrame([_row(), _row(**overrides)]))
    assert check in _checks(report)
    assert report.n_invalid_rows >= 1
    assert not report.invalid_row_mask.iloc[0]


def test_duplicates_and_plausibility_are_warnings():
    df = pd.DataFrame([_row(), _row(), _row(price_kzt=1_000_000)])
    report = validation.validate_dataframe(df)
    assert report.is_valid
    names = {i.check for i in report.warnings}
    assert {"duplicates", "plausibility"} <= names
    assert report.duplicate_row_mask.tolist() == [False, True, False]


def test_boundary_values_are_valid():
    lo = {k: v[0] for k, v in config.RANGES.items()}
    lo.update(floors_total=1, floor=1, kitchen_area_m2=3, total_area_m2=15)
    report = validation.validate_dataframe(pd.DataFrame([_row(**lo, price_kzt=5_000_000)]))
    assert report.is_valid


def test_clean_dataframe_drops_invalid_and_duplicates():
    df = pd.DataFrame([_row(), _row(), _row(district="X"), _row(has_parking="true")])
    report = validation.validate_dataframe(df)
    clean = clean_dataframe(df, report)
    assert len(clean) == 2
    assert clean["has_parking"].tolist() == [0, 1]
    assert clean["rooms"].dtype.kind == "i"


def test_load_dataset_ok(small_csv):
    df, report = load_dataset(small_csv)
    assert len(df) == 800
    assert report.is_valid


def test_load_dataset_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "nope.csv")


def test_load_dataset_schema_error(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame([_row()]).drop(columns=["floor"]).to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="Schema mismatch"):
        load_dataset(path)


def test_load_dataset_too_many_invalid(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame([_row(), _row(district="X"), _row(district="Y")]).to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="invalid"):
        load_dataset(path)


def test_load_dataset_empty(tmp_path):
    path = tmp_path / "empty.csv"
    pd.DataFrame(columns=config.RAW_COLUMNS).to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="empty"):
        load_dataset(path)


def test_cli_exit_codes(small_csv, tmp_path, capsys):
    assert validation.main([str(small_csv)]) == 0
    assert "PASSED" in capsys.readouterr().out
    bad = tmp_path / "bad.csv"
    pd.DataFrame([_row(district="X")]).to_csv(bad, index=False)
    assert validation.main([str(bad)]) == 1
    assert validation.main([str(tmp_path / "missing.csv")]) == 2
