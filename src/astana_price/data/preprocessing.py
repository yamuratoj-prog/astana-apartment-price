"""Type coercion, cleaning and the scikit-learn preprocessing pipeline."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from astana_price import config
from astana_price.data.validation import TRUE_TOKENS, ValidationReport
from astana_price.features import add_engineered_features

logger = logging.getLogger(__name__)


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Cast schema columns to their canonical dtypes (call only on validated rows)."""
    out = df[config.RAW_COLUMNS].copy()
    for name in config.INTEGER_COLUMNS:
        out[name] = pd.to_numeric(out[name]).astype(int)
    for name in config.FLOAT_COLUMNS:
        out[name] = pd.to_numeric(out[name]).astype(float)
    out[config.TARGET] = pd.to_numeric(out[config.TARGET]).astype(float)
    out["has_parking"] = (
        out["has_parking"].astype("string").str.strip().str.lower().isin(TRUE_TOKENS).astype(int)
    )
    return out.reset_index(drop=True)


def clean_dataframe(df: pd.DataFrame, report: ValidationReport) -> pd.DataFrame:
    """Drop rows with errors and exact duplicates, then coerce dtypes."""
    drop = report.invalid_row_mask.copy()
    if report.duplicate_row_mask is not None:
        drop |= report.duplicate_row_mask
    kept = df.loc[~drop]
    logger.info("Cleaning: kept %d of %d rows", len(kept), len(df))
    return coerce_types(kept)


def to_log(price: pd.Series | np.ndarray) -> np.ndarray:
    """Transform prices to the model target space (natural log)."""
    return np.log(np.asarray(price, dtype=float))


def from_log(log_price: pd.Series | np.ndarray) -> np.ndarray:
    """Transform model outputs back to KZT."""
    return np.exp(np.asarray(log_price, dtype=float))


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Split a clean frame into raw features and the log-price target."""
    return df[config.RAW_FEATURES].copy(), to_log(df[config.TARGET])


def build_pipeline(
    estimator: BaseEstimator,
    scale_numeric: bool = False,
    reference_year: int = config.CURRENT_YEAR,
) -> Pipeline:
    """Features -> one-hot/scaling -> estimator, as a single Pipeline.

    scale_numeric is only needed for linear models; trees don't care.
    """
    numeric_step = StandardScaler() if scale_numeric else "passthrough"
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                config.CATEGORICAL_FEATURES,
            ),
            ("numeric", numeric_step, config.MODEL_NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            (
                "features",
                FunctionTransformer(
                    add_engineered_features,
                    kw_args={"reference_year": reference_year},
                    validate=False,
                ),
            ),
            ("preprocess", preprocessor),
            ("model", estimator),
        ]
    )
