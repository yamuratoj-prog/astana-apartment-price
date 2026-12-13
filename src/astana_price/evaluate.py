"""Metrics, cross-validation and diagnostic plots."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold  # noqa: E402

from astana_price import config  # noqa: E402
from astana_price.data.preprocessing import from_log  # noqa: E402

logger = logging.getLogger(__name__)

ACCENT = "#0B7285"
NEUTRAL = "#868E96"
METRIC_NAMES = ("mae_kzt", "mape_pct", "rmse_kzt", "r2")


def regression_metrics(y_true_kzt: np.ndarray, y_pred_kzt: np.ndarray) -> dict[str, float]:
    """MAE (KZT), MAPE (%), RMSE (KZT) and R2, all computed on the KZT scale."""
    return {
        "mae_kzt": float(mean_absolute_error(y_true_kzt, y_pred_kzt)),
        "mape_pct": float(mean_absolute_percentage_error(y_true_kzt, y_pred_kzt) * 100),
        "rmse_kzt": float(np.sqrt(mean_squared_error(y_true_kzt, y_pred_kzt))),
        "r2": float(r2_score(y_true_kzt, y_pred_kzt)),
    }


def cross_validate_model(
    pipeline, X: pd.DataFrame, y_log: np.ndarray, n_splits: int = config.CV_FOLDS
) -> dict[str, dict[str, float]]:
    """K-fold CV; metrics are computed per fold on the KZT scale, then averaged."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_SEED)
    folds: list[dict[str, float]] = []
    for train_idx, val_idx in kf.split(X):
        model = clone(pipeline).fit(X.iloc[train_idx], y_log[train_idx])
        pred = from_log(model.predict(X.iloc[val_idx]))
        folds.append(regression_metrics(from_log(y_log[val_idx]), pred))
    frame = pd.DataFrame(folds)
    return {
        m: {"mean": float(frame[m].mean()), "std": float(frame[m].std(ddof=0))}
        for m in METRIC_NAMES
    }


def evaluate_on_test(pipeline, X_test: pd.DataFrame, y_test_log: np.ndarray) -> dict[str, float]:
    """Held-out test metrics of a fitted pipeline."""
    return regression_metrics(from_log(y_test_log), from_log(pipeline.predict(X_test)))


def interval_stats(
    y_true_kzt: np.ndarray, low_kzt: np.ndarray, high_kzt: np.ndarray
) -> dict[str, float]:
    """Empirical coverage and mean width of the [q10, q90] prediction interval."""
    inside = (y_true_kzt >= low_kzt) & (y_true_kzt <= high_kzt)
    return {
        "nominal_coverage": config.QUANTILES[1] - config.QUANTILES[0],
        "empirical_coverage": float(inside.mean()),
        "mean_width_kzt": float((high_kzt - low_kzt).mean()),
    }


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CED4DA",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E9ECEF",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#343A40",
            "font.size": 10,
        }
    )


def _save(fig, path: Path, subtitle: str) -> None:
    fig.text(0.99, 0.01, subtitle, ha="right", va="bottom", fontsize=7, color=NEUTRAL)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def make_figures(
    pipeline,
    X_test: pd.DataFrame,
    y_test_log: np.ndarray,
    out_dir: Path,
    data_label: str,
    model_name: str,
) -> list[Path]:
    """Create the four diagnostic plots in ``out_dir`` and return their paths."""
    _style()
    out_dir.mkdir(parents=True, exist_ok=True)
    y_true = from_log(y_test_log)
    y_pred = from_log(pipeline.predict(X_test))
    subtitle = f"{model_name} | held-out test set | {data_label}"
    paths: list[Path] = []

    # Predicted vs actual
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true / 1e6, y_pred / 1e6, s=8, alpha=0.35, color=ACCENT, edgecolors="none")
    lim = [0, max(y_true.max(), y_pred.max()) / 1e6 * 1.02]
    ax.plot(lim, lim, color="#E8590C", lw=1.2, label="perfect prediction")
    ax.set(xlim=lim, ylim=lim, xlabel="Actual price, M KZT", ylabel="Predicted price, M KZT")
    ax.set_title("Predicted vs actual price")
    ax.legend(frameon=False)
    paths.append(out_dir / "predicted_vs_actual.png")
    _save(fig, paths[-1], subtitle)

    # Residual distribution (relative error)
    rel = (y_pred - y_true) / y_true * 100
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(np.clip(rel, -60, 60), bins=50, color=ACCENT, alpha=0.85)
    ax.axvline(0, color="#E8590C", lw=1.2)
    ax.set(xlabel="Relative error, % (clipped to +-60)", ylabel="Apartments")
    ax.set_title("Residual distribution")
    paths.append(out_dir / "residual_distribution.png")
    _save(fig, paths[-1], subtitle)

    # Permutation feature importance on raw input features
    result = permutation_importance(
        pipeline,
        X_test,
        y_test_log,
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=config.RANDOM_SEED,
    )
    imp = pd.Series(result.importances_mean, index=X_test.columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp.index, imp.values, color=ACCENT)
    ax.set(xlabel="Increase in MAE of log-price when the feature is shuffled")
    ax.set_title("Feature importance (permutation)")
    ax.grid(axis="y", visible=False)
    paths.append(out_dir / "feature_importance.png")
    _save(fig, paths[-1], subtitle)

    # Error by district
    frame = pd.DataFrame({"district": X_test["district"].to_numpy(), "ape": np.abs(rel)})
    by_district = frame.groupby("district")["ape"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(by_district.index, by_district.values, color=ACCENT)
    ax.set(ylabel="MAPE, %")
    ax.set_title("Error by district")
    ax.grid(axis="x", visible=False)
    paths.append(out_dir / "error_by_district.png")
    _save(fig, paths[-1], subtitle)

    logger.info("Saved %d figures to %s", len(paths), out_dir)
    return paths
