from __future__ import annotations

import json
from pathlib import Path

import joblib

from astana_price import config
from astana_price.predict import CARD_FILE, MODEL_FILE, Q_HIGH_FILE, Q_LOW_FILE, STATS_FILE
from astana_price.train import infer_label, main


def test_artifacts_created(trained_dir):
    models, reports = trained_dir / "models", trained_dir / "reports"
    for name in (MODEL_FILE, Q_LOW_FILE, Q_HIGH_FILE, CARD_FILE, STATS_FILE):
        assert (models / name).exists(), name
    for name in ("metrics.json", "model_comparison.md"):
        assert (reports / name).exists(), name
    figures = {p.name for p in (reports / "figures").glob("*.png")}
    assert figures == {
        "predicted_vs_actual.png",
        "residual_distribution.png",
        "feature_importance.png",
        "error_by_district.png",
    }


def test_model_card_content_and_synthetic_label(trained_dir):
    card = json.loads((trained_dir / "models" / CARD_FILE).read_text(encoding="utf-8"))
    assert card["data_source_label"] == config.SYNTHETIC_LABEL
    assert card["is_synthetic"] is True
    assert card["row_count"] == 800
    assert card["features"]["raw"] == config.RAW_FEATURES
    assert {"python", "scikit-learn", "lightgbm"} <= set(card["library_versions"])
    assert "NOT real-world" in card["notice"]


def test_metrics_report_compares_three_models(trained_dir):
    metrics = json.loads((trained_dir / "reports" / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["models"]) == {"Ridge", "RandomForest", "LightGBM"}
    assert metrics["best_model"] in metrics["models"]
    for res in metrics["models"].values():
        assert {"mae_kzt", "mape_pct", "rmse_kzt", "r2"} <= set(res["test"])
        assert res["test"]["r2"] > 0.5
    assert 0.5 < metrics["prediction_interval"]["empirical_coverage"] <= 1.0
    markdown = (trained_dir / "reports" / "model_comparison.md").read_text(encoding="utf-8")
    assert "SYNTHETIC DEMO DATA" in markdown


def test_saved_pipeline_accepts_raw_rows(trained_dir, small_df):
    model = joblib.load(trained_dir / "models" / MODEL_FILE)
    preds = model.predict(small_df[config.RAW_FEATURES].head(5))
    assert len(preds) == 5


def test_infer_label():
    assert infer_label(Path("data/apartments_synthetic.csv")) == config.SYNTHETIC_LABEL
    assert infer_label(Path("data/real.csv")) == config.CUSTOM_LABEL


def test_cli_with_custom_label(small_csv, tmp_path):
    code = main(
        [
            "--data",
            str(small_csv),
            "--models-dir",
            str(tmp_path / "m"),
            "--reports-dir",
            str(tmp_path / "r"),
            "--data-label",
            "My Real Data",
            "--fast",
            "--no-plots",
        ]
    )
    assert code == 0
    card = json.loads((tmp_path / "m" / CARD_FILE).read_text(encoding="utf-8"))
    assert card["is_synthetic"] is False
    assert card["notice"] == ""
    assert not (tmp_path / "r" / "figures").exists()
    assert "SYNTHETIC" not in (tmp_path / "r" / "model_comparison.md").read_text(encoding="utf-8")
