from __future__ import annotations

import pandas as pd
import pytest

from astana_price.predict import ModelNotFoundError, PricePredictor


@pytest.fixture(scope="module")
def predictor(trained_dir):
    return PricePredictor.load(trained_dir / "models")


def test_predict_one(predictor, valid_payload):
    result = predictor.predict_one(valid_payload)
    assert result.price_low_kzt <= result.price_kzt <= result.price_high_kzt
    assert result.price_kzt > 1_000_000
    assert result.price_per_m2_kzt == pytest.approx(result.price_kzt / 78.5, abs=1000)


def test_predict_many_matches_single(predictor, valid_payload):
    other = {**valid_payload, "district": "Сарыарка", "condition": "needs_repair"}
    batch = predictor.predict_frame(pd.DataFrame([valid_payload, other]))
    assert batch[0] == predictor.predict_one(valid_payload)
    assert batch[1] == predictor.predict_one(other)


def test_prices_are_rounded_to_thousands(predictor, valid_payload):
    assert predictor.predict_one(valid_payload).price_kzt % 1000 == 0


def test_better_district_and_condition_cost_more(predictor, valid_payload):
    cheap = predictor.predict_one(
        {**valid_payload, "district": "Сарыарка", "condition": "needs_repair"}
    )
    pricey = predictor.predict_one({**valid_payload, "district": "Есиль", "condition": "designer"})
    assert pricey.price_per_m2_kzt > cheap.price_per_m2_kzt


def test_metadata_properties(predictor):
    assert predictor.model_version
    assert predictor.data_source_label == "SYNTHETIC DEMO DATA"


def test_missing_model_gives_helpful_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="make train"):
        PricePredictor.load(tmp_path)
