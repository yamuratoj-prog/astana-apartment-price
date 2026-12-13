"""Load trained artifacts and produce price estimates with prediction intervals."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from astana_price import config
from astana_price.data.preprocessing import from_log

MODEL_FILE = "model.joblib"
Q_LOW_FILE = "model_q10.joblib"
Q_HIGH_FILE = "model_q90.joblib"
CARD_FILE = "model_card.json"
STATS_FILE = "district_stats.json"


class ModelNotFoundError(RuntimeError):
    """Raised when trained artifacts are missing."""


@dataclass(frozen=True)
class Prediction:
    """A price estimate in KZT with an 80% prediction interval."""

    price_kzt: int
    price_low_kzt: int
    price_high_kzt: int
    price_per_m2_kzt: int


def _round_kzt(value: float) -> int:
    return int(round(float(value), -3))


class PricePredictor:
    """Wraps the point model, the two quantile models and the model card."""

    def __init__(self, model, q_low, q_high, model_card: dict, district_stats: dict) -> None:
        self.model = model
        self.q_low = q_low
        self.q_high = q_high
        self.model_card = model_card
        self.district_stats = district_stats

    @classmethod
    def load(cls, models_dir: str | Path = config.MODELS_DIR) -> PricePredictor:
        """Load models and card from models_dir; ModelNotFoundError if something is missing."""
        models_dir = Path(models_dir)
        required = [MODEL_FILE, Q_LOW_FILE, Q_HIGH_FILE, CARD_FILE, STATS_FILE]
        missing = [name for name in required if not (models_dir / name).exists()]
        if missing:
            raise ModelNotFoundError(
                f"Model artifacts missing in '{models_dir}': {', '.join(missing)}. "
                "Train the model first: `make data && make train` or "
                "`python -m astana_price.train --data data/sample/apartments_synthetic.csv`."
            )
        card = json.loads((models_dir / CARD_FILE).read_text(encoding="utf-8"))
        stats = json.loads((models_dir / STATS_FILE).read_text(encoding="utf-8"))
        return cls(
            joblib.load(models_dir / MODEL_FILE),
            joblib.load(models_dir / Q_LOW_FILE),
            joblib.load(models_dir / Q_HIGH_FILE),
            card,
            stats,
        )

    @property
    def model_version(self) -> str:
        """Version string stored in the model card."""
        return str(self.model_card["model_version"])

    @property
    def data_source_label(self) -> str:
        """Provenance label of the training data (e.g. SYNTHETIC DEMO DATA)."""
        return str(self.model_card["data_source_label"])

    def predict_frame(self, df: pd.DataFrame) -> list[Prediction]:
        """Predict for a DataFrame containing ``config.RAW_FEATURES``."""
        X = df[config.RAW_FEATURES].copy()
        X["has_parking"] = X["has_parking"].astype(int)
        point = from_log(self.model.predict(X))
        low = from_log(self.q_low.predict(X))
        high = from_log(self.q_high.predict(X))
        results = []
        for p, lo, hi, area in zip(point, low, high, X["total_area_m2"], strict=True):
            # Independently trained quantile models can cross the point estimate.
            lo, hi = min(lo, p), max(hi, p)
            results.append(
                Prediction(
                    price_kzt=_round_kzt(p),
                    price_low_kzt=_round_kzt(lo),
                    price_high_kzt=_round_kzt(hi),
                    price_per_m2_kzt=_round_kzt(p / area),
                )
            )
        return results

    def predict_one(self, features: Mapping[str, object]) -> Prediction:
        """Predict for a single apartment given as a mapping of raw features."""
        return self.predict_frame(pd.DataFrame([dict(features)]))[0]
