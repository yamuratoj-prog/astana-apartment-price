"""End-to-end training: load -> validate -> compare models -> quantiles -> save artifacts.

Usage::

    python -m astana_price.train --data data/sample/apartments_synthetic.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from astana_price import __version__, config
from astana_price.data.loading import load_dataset
from astana_price.data.preprocessing import build_pipeline, from_log, split_features_target
from astana_price.evaluate import (
    cross_validate_model,
    evaluate_on_test,
    interval_stats,
    make_figures,
)
from astana_price.predict import CARD_FILE, MODEL_FILE, Q_HIGH_FILE, Q_LOW_FILE, STATS_FILE
from astana_price.stats import compute_district_stats

logger = logging.getLogger(__name__)


def infer_label(data_path: Path) -> str:
    """Guess the provenance label from the file name (override with ``--data-label``)."""
    return config.SYNTHETIC_LABEL if "synthetic" in data_path.name.lower() else config.CUSTOM_LABEL


def _lgbm(fast: bool, **overrides) -> LGBMRegressor:
    params = {
        "n_estimators": 150 if fast else 600,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.9,
        "random_state": config.RANDOM_SEED,
        "verbose": -1,
    }
    params.update(overrides)
    return LGBMRegressor(**params)


def _quantile_model(alpha: float, reference_year: int) -> Pipeline:
    """Shallow, heavily regularised quantile model.

    Deeper quantile models overfit the tails and give intervals that are too narrow
    (about 60% empirical coverage for a nominal 80% in our experiments).
    """
    estimator = _lgbm(
        False,
        objective="quantile",
        alpha=alpha,
        n_estimators=150,
        num_leaves=7,
        min_child_samples=80,
    )
    return build_pipeline(estimator, False, reference_year)


def make_models(fast: bool, reference_year: int) -> dict[str, Pipeline]:
    """The candidate models compared during training (all are full pipelines)."""
    return {
        "Ridge": build_pipeline(Ridge(alpha=1.0), True, reference_year),
        "RandomForest": build_pipeline(
            RandomForestRegressor(
                n_estimators=60 if fast else 200,
                min_samples_leaf=2,
                max_features=0.5,
                n_jobs=-1,
                random_state=config.RANDOM_SEED,
            ),
            False,
            reference_year,
        ),
        "LightGBM": build_pipeline(_lgbm(fast), False, reference_year),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _comparison_markdown(metrics: dict) -> str:
    lines = []
    if metrics["is_synthetic"]:
        lines += [f"> **{config.SYNTHETIC_NOTICE}**", ""]
    lines += [
        "# Model comparison",
        "",
        f"Data source: **{metrics['data_source_label']}** | rows: {metrics['n_rows_total']} "
        f"(train {metrics['n_train']} / test {metrics['n_test']}) | "
        f"{metrics['cv_folds']}-fold CV on the training split.",
        "",
        "| Model | CV MAE (KZT) | CV MAPE (%) | Test MAE (KZT) | Test MAPE (%) "
        "| Test RMSE (KZT) | Test R2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, res in metrics["models"].items():
        cv, test = res["cv"], res["test"]
        star = " (selected)" if name == metrics["best_model"] else ""
        lines.append(
            f"| {name}{star} | {cv['mae_kzt']['mean']:,.0f} +- {cv['mae_kzt']['std']:,.0f} "
            f"| {cv['mape_pct']['mean']:.2f} | {test['mae_kzt']:,.0f} | {test['mape_pct']:.2f} "
            f"| {test['rmse_kzt']:,.0f} | {test['r2']:.3f} |"
        )
    pi = metrics["prediction_interval"]
    lines += [
        "",
        "Selection criterion: lowest cross-validated MAE (KZT). "
        f"Selected: **{metrics['best_model']}**.",
        "",
        f"Prediction interval (LightGBM quantiles 0.1/0.9): nominal coverage "
        f"{pi['nominal_coverage']:.0%}, empirical coverage on the test set "
        f"{pi['empirical_coverage']:.1%}, mean width {pi['mean_width_kzt']:,.0f} KZT.",
        "",
    ]
    return "\n".join(lines)


def train(
    data_path: str | Path,
    models_dir: str | Path = config.MODELS_DIR,
    reports_dir: str | Path = config.REPORTS_DIR,
    data_label: str | None = None,
    fast: bool = False,
    make_plots: bool = True,
) -> dict:
    """Train, evaluate and save everything. Returns the model card dictionary."""
    data_path, models_dir, reports_dir = Path(data_path), Path(models_dir), Path(reports_dir)
    label = data_label or infer_label(data_path)
    is_synthetic = "SYNTHETIC" in label.upper()
    if is_synthetic:
        logger.warning("*** %s ***", config.SYNTHETIC_NOTICE)
    logger.info("Training on %s (label: %s)", data_path, label)

    df, _ = load_dataset(data_path)
    X, y_log = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_log, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED
    )
    X_train, X_test = X_train.reset_index(drop=True), X_test.reset_index(drop=True)
    reference_year = config.CURRENT_YEAR
    folds = 3 if fast else config.CV_FOLDS

    results: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}
    for name, pipe in make_models(fast, reference_year).items():
        logger.info("[%s] %d-fold cross-validation ...", name, folds)
        cv = cross_validate_model(pipe, X_train, y_train, folds)
        fitted[name] = pipe.fit(X_train, y_train)
        test = evaluate_on_test(fitted[name], X_test, y_test)
        results[name] = {"cv": cv, "test": test}
        logger.info(
            "[%s] CV MAE %.0f KZT | test MAE %.0f KZT, MAPE %.2f%%, R2 %.3f  (%s)",
            name,
            cv["mae_kzt"]["mean"],
            test["mae_kzt"],
            test["mape_pct"],
            test["r2"],
            label,
        )

    best = min(results, key=lambda n: results[n]["cv"]["mae_kzt"]["mean"])
    logger.info("Selected model by CV MAE: %s", best)

    lo_q, hi_q = config.QUANTILES
    q_low = _quantile_model(lo_q, reference_year)
    q_high = _quantile_model(hi_q, reference_year)
    q_low.fit(X_train, y_train)
    q_high.fit(X_train, y_train)
    point = from_log(fitted[best].predict(X_test))
    low = np.minimum(from_log(q_low.predict(X_test)), point)
    high = np.maximum(from_log(q_high.predict(X_test)), point)
    interval = interval_stats(from_log(y_test), low, high)

    metrics = {
        "data_source_label": label,
        "is_synthetic": is_synthetic,
        "notice": config.SYNTHETIC_NOTICE if is_synthetic else "",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_rows_total": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "cv_folds": folds,
        "selection_criterion": "lowest mean cross-validated MAE (KZT)",
        "best_model": best,
        "models": results,
        "prediction_interval": interval,
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best], models_dir / MODEL_FILE)
    joblib.dump(q_low, models_dir / Q_LOW_FILE)
    joblib.dump(q_high, models_dir / Q_HIGH_FILE)

    data_hash = _sha256(data_path)
    card = {
        "model_name": best,
        "model_version": f"{best.lower()}-{datetime.now(UTC):%Y%m%d}-{data_hash[:8]}",
        "package_version": __version__,
        "training_date": metrics["generated_at"],
        "data_source_label": label,
        "is_synthetic": is_synthetic,
        "notice": metrics["notice"],
        "data_file": data_path.name,
        "data_sha256": data_hash,
        "row_count": metrics["n_rows_total"],
        "n_train": metrics["n_train"],
        "n_test": metrics["n_test"],
        "target": f"log({config.TARGET})",
        "reference_year": reference_year,
        "features": {
            "raw": config.RAW_FEATURES,
            "engineered": config.ENGINEERED_FEATURES,
            "categorical": config.CATEGORICAL_FEATURES,
        },
        "metrics_test": results[best]["test"],
        "metrics_cv": results[best]["cv"],
        "prediction_interval": {"quantiles": list(config.QUANTILES), **interval},
        "random_seed": config.RANDOM_SEED,
        "library_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    (models_dir / CARD_FILE).write_text(
        json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    stats = {"data_source_label": label, "districts": compute_district_stats(df)}
    (models_dir / STATS_FILE).write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (reports_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (reports_dir / "model_comparison.md").write_text(
        _comparison_markdown(metrics), encoding="utf-8"
    )
    if make_plots:
        make_figures(fitted[best], X_test, y_test, reports_dir / "figures", label, best)

    logger.info("Artifacts saved to %s and %s", models_dir, reports_dir)
    if is_synthetic:
        logger.warning("*** Reminder: the metrics above are from %s, not real data. ***", label)
    return card


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Train the Astana price estimator.")
    parser.add_argument("--data", type=Path, default=config.DEFAULT_DATA_PATH)
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    parser.add_argument("--data-label", default=None, help="provenance label stored in artifacts")
    parser.add_argument("--fast", action="store_true", help="smaller models (for smoke tests)")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train(
        args.data,
        args.models_dir,
        args.reports_dir,
        args.data_label,
        args.fast,
        not args.no_plots,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
