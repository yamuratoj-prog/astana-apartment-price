"""Shared fixtures: a small synthetic dataset and a model trained on it (once per session)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from astana_price.api.main import create_app
from astana_price.settings import Settings
from astana_price.train import train

ROOT = Path(__file__).resolve().parents[1]


def _load_generator():
    spec = importlib.util.spec_from_file_location(
        "generate_synthetic_data", ROOT / "scripts" / "generate_synthetic_data.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def generator():
    return _load_generator()


@pytest.fixture(scope="session")
def small_df(generator):
    return generator.generate(n_rows=800, seed=7)


@pytest.fixture(scope="session")
def small_csv(small_df, tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("data") / "apartments_synthetic.csv"
    small_df.to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def trained_dir(small_csv, tmp_path_factory) -> Path:
    """Train once on the small sample (fast models) and return the artifact directory."""
    base = tmp_path_factory.mktemp("artifacts")
    train(small_csv, base / "models", base / "reports", fast=True, make_plots=True)
    return base


@pytest.fixture(scope="session")
def client(trained_dir):
    app = create_app(Settings(models_dir=trained_dir / "models"))
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_payload() -> dict:
    return {
        "district": "Есиль",
        "total_area_m2": 78.5,
        "kitchen_area_m2": 14.0,
        "rooms": 3,
        "floor": 7,
        "floors_total": 16,
        "year_built": 2020,
        "building_type": "monolith",
        "condition": "renovated",
        "has_parking": True,
    }
