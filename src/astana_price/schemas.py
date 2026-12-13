"""Pydantic v2 schemas for the REST API.

The ``Literal`` types and numeric limits mirror ``astana_price.config``; the test suite
(``tests/test_schema_consistency.py``) fails if they ever drift apart.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from astana_price import config

District = Literal["Алматы", "Есиль", "Сарыарка", "Байконур", "Нура"]
BuildingType = Literal["panel", "brick", "monolith"]
Condition = Literal["needs_repair", "standard", "renovated", "designer"]

_R = config.RANGES
EXAMPLE_REQUEST = {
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


class ApartmentFeatures(BaseModel):
    """Characteristics of the apartment to be valued."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE_REQUEST]})

    district: District = Field(description="City district.", examples=["Есиль"])
    total_area_m2: float = Field(
        ge=_R["total_area_m2"][0],
        le=_R["total_area_m2"][1],
        description="Total area in square metres.",
        examples=[78.5],
    )
    kitchen_area_m2: float = Field(
        ge=_R["kitchen_area_m2"][0],
        le=_R["kitchen_area_m2"][1],
        description="Kitchen area in square metres; must be smaller than the total area.",
        examples=[14.0],
    )
    rooms: int = Field(
        ge=_R["rooms"][0], le=_R["rooms"][1], description="Number of rooms.", examples=[3]
    )
    # NOTE: floors_total is declared before floor so floor can be validated against it.
    floors_total: int = Field(
        ge=_R["floors_total"][0],
        le=_R["floors_total"][1],
        description="Number of floors in the building.",
        examples=[16],
    )
    floor: int = Field(
        ge=_R["floor"][0],
        le=_R["floor"][1],
        description="Floor of the apartment; must not exceed floors_total.",
        examples=[7],
    )
    year_built: int = Field(
        ge=_R["year_built"][0],
        le=_R["year_built"][1],
        description="Year the building was completed.",
        examples=[2020],
    )
    building_type: BuildingType = Field(description="Construction type.", examples=["monolith"])
    condition: Condition = Field(description="Interior condition.", examples=["renovated"])
    has_parking: bool = Field(
        default=False, description="Parking space available.", examples=[True]
    )

    @field_validator("kitchen_area_m2")
    @classmethod
    def kitchen_smaller_than_total(cls, value: float, info: ValidationInfo) -> float:
        """Kitchen cannot be as large as the whole apartment."""
        total = info.data.get("total_area_m2")
        if total is not None and value >= total:
            raise ValueError("kitchen_area_m2 must be smaller than total_area_m2")
        return value

    @field_validator("floor")
    @classmethod
    def floor_within_building(cls, value: int, info: ValidationInfo) -> int:
        """The apartment floor cannot be above the top floor of the building."""
        total = info.data.get("floors_total")
        if total is not None and value > total:
            raise ValueError("floor must not exceed floors_total")
        return value


class PredictionResponse(BaseModel):
    """Estimated price with an 80% prediction interval."""

    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "examples": [
                {
                    "price_kzt": 82500000,
                    "price_low_kzt": 74000000,
                    "price_high_kzt": 91000000,
                    "price_per_m2_kzt": 1051000,
                    "model_version": "lightgbm-20261209-1a2b3c4d",
                    "data_source_label": "SYNTHETIC DEMO DATA",
                }
            ]
        },
    )

    price_kzt: int = Field(description="Point estimate of the total price, KZT.")
    price_low_kzt: int = Field(description="Lower bound (10th percentile), KZT.")
    price_high_kzt: int = Field(description="Upper bound (90th percentile), KZT.")
    price_per_m2_kzt: int = Field(description="Point estimate per square metre, KZT.")
    model_version: str = Field(description="Version of the model that produced the estimate.")
    data_source_label: str = Field(description="Provenance of the training data.")


class HealthResponse(BaseModel):
    """Liveness / readiness information."""

    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "examples": [{"status": "ok", "model_loaded": True, "model_version": "lightgbm-1"}]
        },
    )

    status: Literal["ok"] = "ok"
    model_loaded: bool
    model_version: str


class DistrictInfo(BaseModel):
    """One allowed district value and its display label."""

    model_config = ConfigDict(
        json_schema_extra={"examples": [{"value": "Есиль", "label": "Есильский район"}]}
    )

    value: str = Field(description="Value accepted by the API.")
    label: str = Field(description="Russian display label.")


class DistrictsResponse(BaseModel):
    """Allowed categorical values with Russian labels."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "districts": [{"value": "Есиль", "label": "Есильский район"}],
                    "building_types": [{"value": "monolith", "label": "Монолитный"}],
                    "conditions": [{"value": "standard", "label": "Обычное состояние"}],
                }
            ]
        }
    )

    districts: list[DistrictInfo]
    building_types: list[DistrictInfo]
    conditions: list[DistrictInfo]


class DistrictStat(BaseModel):
    """Average price per m2 in one district (from the training data)."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "district": "Есиль",
                    "label": "Есильский район",
                    "avg_price_per_m2_kzt": 1100000,
                    "median_price_per_m2_kzt": 1080000,
                    "listings": 1400,
                }
            ]
        }
    )

    district: str
    label: str
    avg_price_per_m2_kzt: int
    median_price_per_m2_kzt: int
    listings: int


class DistrictStatsResponse(BaseModel):
    """Per-district statistics computed from the training data."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"data_source_label": "SYNTHETIC DEMO DATA", "districts": []}]
        }
    )

    data_source_label: str
    districts: list[DistrictStat]


class ErrorDetail(BaseModel):
    """One problem found in the request."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"field": "floor", "message": "floor must not exceed floors_total"}]
        }
    )

    field: str
    message: str


class ErrorBody(BaseModel):
    """Error payload."""

    code: str
    message: str
    details: list[ErrorDetail] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    """Consistent error envelope used by every endpoint."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "error": {
                        "code": "validation_error",
                        "message": "Request validation failed",
                        "details": [
                            {"field": "floor", "message": "floor must not exceed floors_total"}
                        ],
                    }
                }
            ]
        }
    )

    error: ErrorBody


ModelInfoResponse = dict[str, Any]
