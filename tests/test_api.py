from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from astana_price import config
from astana_price.api.main import create_app
from astana_price.predict import ModelNotFoundError
from astana_price.settings import Settings


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert "X-Request-ID" in client.get("/health").headers


def test_model_info_carries_synthetic_label(client):
    body = client.get("/model-info").json()
    assert body["data_source_label"] == "SYNTHETIC DEMO DATA"
    assert body["is_synthetic"] is True
    assert "NOT real-world" in body["notice"]
    assert body["features"]["raw"] == config.RAW_FEATURES


def test_districts(client):
    body = client.get("/districts").json()
    assert [d["value"] for d in body["districts"]] == list(config.DISTRICTS)
    assert body["districts"][1] == {"value": "Есиль", "label": "Есильский район"}
    assert [b["value"] for b in body["building_types"]] == list(config.BUILDING_TYPES)
    assert [c["value"] for c in body["conditions"]] == list(config.CONDITIONS)


def test_district_stats(client):
    body = client.get("/stats/districts").json()
    assert body["data_source_label"] == "SYNTHETIC DEMO DATA"
    assert {d["district"] for d in body["districts"]} == set(config.DISTRICTS)
    assert all(d["avg_price_per_m2_kzt"] > 100_000 for d in body["districts"])


def test_predict_valid(client, valid_payload):
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    body = response.json()
    assert body["price_low_kzt"] <= body["price_kzt"] <= body["price_high_kzt"]
    assert body["price_per_m2_kzt"] > 0
    assert body["data_source_label"] == "SYNTHETIC DEMO DATA"
    assert body["model_version"]


def test_predict_parking_defaults_to_false(client, valid_payload):
    valid_payload.pop("has_parking")
    assert client.post("/predict", json=valid_payload).status_code == 200


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("total_area_m2", 14.9),
        ("total_area_m2", 400.1),
        ("kitchen_area_m2", 2.9),
        ("rooms", 0),
        ("rooms", 11),
        ("floors_total", 61),
        ("year_built", 1949),
        ("year_built", config.CURRENT_YEAR + 4),
        ("district", "Москва"),
        ("building_type", "wood"),
        ("condition", "ruined"),
        ("has_parking", "perhaps"),
    ],
)
def test_predict_rejects_out_of_range(client, valid_payload, field, value):
    valid_payload[field] = value
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "validation_error"
    assert field in {d["field"] for d in body["error"]["details"]}


def test_predict_floor_above_building(client, valid_payload):
    valid_payload.update(floor=17, floors_total=16)
    body = client.post("/predict", json=valid_payload).json()
    assert body["error"]["details"][0] == {
        "field": "floor",
        "message": "floor must not exceed floors_total",
    }


def test_predict_kitchen_not_smaller_than_total(client, valid_payload):
    valid_payload.update(kitchen_area_m2=78.5)
    body = client.post("/predict", json=valid_payload).json()
    assert body["error"]["details"][0]["field"] == "kitchen_area_m2"


def test_predict_missing_and_unknown_fields(client, valid_payload):
    del valid_payload["district"]
    valid_payload["colour"] = "red"
    fields = {
        d["field"] for d in client.post("/predict", json=valid_payload).json()["error"]["details"]
    }
    assert {"district", "colour"} <= fields


def test_predict_boundary_values_accepted(client):
    lo, hi = config.RANGES, config.RANGES
    smallest = {
        "district": "Сарыарка",
        "total_area_m2": lo["total_area_m2"][0],
        "kitchen_area_m2": lo["kitchen_area_m2"][0],
        "rooms": 1,
        "floor": 1,
        "floors_total": 1,
        "year_built": lo["year_built"][0],
        "building_type": "panel",
        "condition": "needs_repair",
        "has_parking": False,
    }
    largest = {
        "district": "Есиль",
        "total_area_m2": hi["total_area_m2"][1],
        "kitchen_area_m2": hi["kitchen_area_m2"][1],
        "rooms": 10,
        "floor": 60,
        "floors_total": 60,
        "year_built": hi["year_built"][1],
        "building_type": "monolith",
        "condition": "designer",
        "has_parking": True,
    }
    for payload in (smallest, largest):
        response = client.post("/predict", json=payload)
        assert response.status_code == 200, response.text
        assert response.json()["price_kzt"] > 0


def test_invalid_json_body(client):
    response = client.post(
        "/predict", content="{oops", headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_unknown_route_uses_error_envelope(client):
    response = client.get("/nope")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "http_error"


def test_method_not_allowed(client):
    assert client.get("/predict").status_code == 405


def test_unhandled_error_is_wrapped(trained_dir, valid_payload, monkeypatch):
    app = create_app(Settings(models_dir=trained_dir / "models"))
    with TestClient(app, raise_server_exceptions=False) as test_client:

        def boom(_features):
            raise RuntimeError("boom")

        monkeypatch.setattr(app.state.predictor, "predict_one", boom)
        response = test_client.post("/predict", json=valid_payload)
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"


def test_index_page_and_static_assets(client):
    page = client.get("/")
    assert page.status_code == 200
    assert 'lang="ru"' in page.text
    assert "footer-notice" in page.text
    for asset in ("/static/app.js", "/static/styles.css"):
        assert client.get(asset).status_code == 200


def test_openapi_has_examples_on_schemas(client):
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    for name in ("ApartmentFeatures", "PredictionResponse", "ErrorResponse", "DistrictsResponse"):
        assert schemas[name].get("examples"), name


def test_cors_headers(trained_dir):
    app = create_app(
        Settings(models_dir=trained_dir / "models", cors_origins="https://example.com")
    )
    with TestClient(app) as test_client:
        response = test_client.get("/health", headers={"Origin": "https://example.com"})
        assert response.headers["access-control-allow-origin"] == "https://example.com"


def test_startup_fails_with_clear_message_when_model_missing(tmp_path):
    app = create_app(Settings(models_dir=tmp_path))
    with pytest.raises(ModelNotFoundError, match="python -m astana_price.train"), TestClient(app):
        pass


def test_settings_cors_parsing():
    assert Settings(cors_origins="a.com, b.com ,").cors_origin_list == ["a.com", "b.com"]
