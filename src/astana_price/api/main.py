"""FastAPI application: REST API plus the static Russian-language web UI."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from astana_price import __version__, config
from astana_price.predict import ModelNotFoundError, PricePredictor
from astana_price.schemas import (
    ApartmentFeatures,
    DistrictInfo,
    DistrictsResponse,
    DistrictStatsResponse,
    ErrorResponse,
    HealthResponse,
    PredictionResponse,
)
from astana_price.settings import Settings, get_settings

logger = logging.getLogger("astana_price.api")
STATIC_DIR = Path(__file__).parent / "static"

DESCRIPTION = f"""
Estimates the market price of an apartment in Astana, Kazakhstan.

**{config.SYNTHETIC_NOTICE}** (applies whenever `data_source_label` says so).
"""


def _error(status: int, code: str, message: str, details: list[dict[str, str]] | None = None):
    body = {"error": {"code": code, "message": message, "details": details or []}}
    return JSONResponse(status_code=status, content=body)


def _options(mapping: dict[str, str]) -> list[DistrictInfo]:
    return [DistrictInfo(value=k, label=v) for k, v in mapping.items()]


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory. The model is loaded once, at startup."""
    settings = settings or get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.predictor = PricePredictor.load(settings.models_dir)
        except ModelNotFoundError as exc:
            logger.critical("STARTUP FAILED: %s", exc)
            raise
        card = app.state.predictor.model_card
        logger.info("Model %s loaded (data: %s)", card["model_version"], card["data_source_label"])
        yield

    app = FastAPI(
        title="Astana Price Estimator API",
        version=__version__,
        description=DESCRIPTION,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "%s %s -> %d (%.1f ms) [%s]",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            request_id,
        )
        return response

    # --- consistent error format -------------------------------------------
    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        details = [
            {
                "field": ".".join(str(p) for p in err["loc"][1:]) or "body",
                "message": str(err["msg"]).removeprefix("Value error, "),
            }
            for err in exc.errors()
        ]
        return _error(422, "validation_error", "Request validation failed", details)

    @app.exception_handler(StarletteHTTPException)
    async def http_handler(request: Request, exc: StarletteHTTPException):
        return _error(exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return _error(500, "internal_error", "Internal server error")

    def predictor(request: Request) -> PricePredictor:
        return request.app.state.predictor

    # --- endpoints ----------------------------------------------------------
    @app.get("/health", response_model=HealthResponse, tags=["service"], summary="Health check")
    async def health(request: Request) -> HealthResponse:
        """Report that the service is up and the model is loaded."""
        return HealthResponse(model_loaded=True, model_version=predictor(request).model_version)

    @app.get("/model-info", tags=["service"], summary="Model card")
    async def model_info(request: Request) -> dict[str, Any]:
        """Return the model card (training date, data source, metrics, features, versions)."""
        return predictor(request).model_card

    @app.get(
        "/districts",
        response_model=DistrictsResponse,
        tags=["reference"],
        summary="Allowed categorical values with Russian labels",
    )
    async def districts() -> DistrictsResponse:
        """List allowed districts, building types and conditions with their Russian labels."""
        return DistrictsResponse(
            districts=_options(config.DISTRICTS),
            building_types=_options(config.BUILDING_TYPES),
            conditions=_options(config.CONDITIONS),
        )

    @app.get(
        "/stats/districts",
        response_model=DistrictStatsResponse,
        tags=["reference"],
        summary="Average price per m2 by district",
    )
    async def district_stats(request: Request) -> dict[str, Any]:
        """Average price per m2 per district, computed from the training data."""
        return predictor(request).district_stats

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["prediction"],
        summary="Estimate an apartment price",
    )
    async def predict(payload: ApartmentFeatures, request: Request) -> PredictionResponse:
        """Estimate the price and an 80% interval for the given apartment."""
        pred = predictor(request)
        result = pred.predict_one(payload.model_dump())
        return PredictionResponse(
            price_kzt=result.price_kzt,
            price_low_kzt=result.price_low_kzt,
            price_high_kzt=result.price_high_kzt,
            price_per_m2_kzt=result.price_per_m2_kzt,
            model_version=pred.model_version,
            data_source_label=pred.data_source_label,
        )

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():  # pragma: no cover - packaging error
            raise HTTPException(status_code=404, detail="UI not found")
        return FileResponse(index_file)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
