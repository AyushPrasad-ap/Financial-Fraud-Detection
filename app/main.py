"""FastAPI application for the IEEE-CIS financial fraud inference engine."""

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, ValidationError

from fraud_detection.inference import (
    HISTORY_SOURCE_COLUMNS,
    FraudInferenceEngine,
)

import logging

PROJECT_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)


def _configured_path(environment_variable: str, default: Path) -> Path:
    """Resolve an optional environment path relative to the project root."""

    configured = os.getenv(environment_variable)

    if not configured:
        return default

    path = Path(configured).expanduser()

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()


ARTIFACTS_DIR = _configured_path(
    "FRAUD_ARTIFACTS_DIR",
    PROJECT_ROOT / "artifacts",
)

DEVELOPMENT_HISTORY_PATH = _configured_path(
    "FRAUD_HISTORY_PATH",
    PROJECT_ROOT / "data" / "processed" / "feature_engineered_development.csv",
)


# ---------------------------------------------------------
# API response schemas
# ---------------------------------------------------------


class HealthResponse(BaseModel):
    status: Literal["healthy"]


class PredictionResponse(BaseModel):
    transaction_id: int = Field(ge=0)
    fraud_probability: float = Field(ge=0.0, le=1.0)
    decision: Literal["FLAG", "PASS"]
    model_version: str


class ModelInfoResponse(BaseModel):
    model_version: str
    training_date: str
    feature_schema_version: str
    history_mode: Literal[
        "development_warm_start",
        "cold_start",
    ]


# ---------------------------------------------------------
# Inference engine initialization
# ---------------------------------------------------------


def load_runtime_engine() -> FraudInferenceEngine:
    """Load the persisted engine and initialize the selected history mode.

    warm:
        Loads the private development-history CSV.
        Preserves the locally validated inference configuration.

    cold:
        Starts without the development CSV.
        Accumulates only transactions received by this process.
        Intended only for the public portfolio demonstration.
    """

    history_mode = (
        os.getenv(
            "FRAUD_HISTORY_MODE",
            "warm",
        )
        .strip()
        .lower()
    )

    if history_mode not in {"warm", "cold"}:
        raise ValueError("FRAUD_HISTORY_MODE must be either 'warm' or 'cold'.")

    engine = FraudInferenceEngine(artifacts_dir=ARTIFACTS_DIR)

    # -------------------------------------------------
    # Cold-start mode: public deployment
    # -------------------------------------------------

    if history_mode == "cold":
        engine.history_mode = "cold_start"  # type: ignore

        logger.warning(
            "Starting in COLD-START demo mode. "
            "No IEEE-CIS development history is loaded. "
            "Initial historical features will be empty. "
            "This mode does not reproduce Phase 23's "
            "development-warmed inference state."
        )

        return engine

    # -------------------------------------------------
    # Warm-start mode: existing local configuration
    # -------------------------------------------------

    if not DEVELOPMENT_HISTORY_PATH.is_file():
        raise FileNotFoundError(
            "Development history file is required in warm mode: "
            f"{DEVELOPMENT_HISTORY_PATH}. "
            "Set FRAUD_HISTORY_MODE=cold only for the "
            "explicitly limited public demo."
        )

    history = pd.read_csv(
        DEVELOPMENT_HISTORY_PATH,
        usecols=list(HISTORY_SOURCE_COLUMNS),
        low_memory=False,
    )

    if history.empty:
        raise ValueError("Development history file is empty.")

    expected_rows = engine.metadata.get("split_strategy", {}).get("model_fit_rows")

    if expected_rows is not None and len(history) != int(expected_rows):
        raise ValueError(
            "Development history row count does not match "
            "model metadata: "
            f"expected {expected_rows}, found {len(history)}."
        )

    engine.warm_start(history)

    engine.history_mode = "development_warm_start"  # type: ignore

    return engine


def _get_engine(request: Request) -> Any:

    engine = getattr(
        request.app.state,
        "engine",
        None,
    )

    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Inference engine is not initialized.",
        )

    return engine


# ---------------------------------------------------------
# Model metadata
# ---------------------------------------------------------


def _model_info(engine: Any) -> ModelInfoResponse:

    metadata = engine.metadata

    raw_training_date = metadata.get("training_completed_at_utc") or metadata.get(
        "training_timestamp_utc"
    )

    if not raw_training_date:
        raise HTTPException(
            status_code=500,
            detail="Training date is missing from model metadata.",
        )

    try:
        training_date = (
            datetime.fromisoformat(str(raw_training_date).replace("Z", "+00:00"))  # noqa: FURB162
            .date()
            .isoformat()
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=500,
            detail="Training date in model metadata is invalid.",
        ) from exc

    feature_schema_version = (
        metadata.get("feature_schema_version")
        or metadata.get("dataset_version")
        or metadata.get("dataset_manifest", {}).get("feature_schema_sha256")
    )

    if not feature_schema_version:
        raise HTTPException(
            status_code=500,
            detail="Feature schema version is missing from model metadata.",
        )

    history_mode = getattr(
        engine,
        "history_mode",
        "development_warm_start",
    )

    return ModelInfoResponse(
        model_version=str(engine.model_version),
        training_date=training_date,
        feature_schema_version=str(feature_schema_version),
        history_mode=history_mode,  # type: ignore
    )


# ---------------------------------------------------------
# FastAPI application factory
# ---------------------------------------------------------


def create_app(
    engine_loader: Callable[[], Any] | None = None,
) -> FastAPI:
    """Create the API application.

    engine_loader is injectable for isolated endpoint testing.
    """

    loader = engine_loader or load_runtime_engine

    @asynccontextmanager
    async def lifespan(application: FastAPI):

        # Load model and historical context once at startup.
        application.state.engine = loader()

        # Historical state is mutable; serialize predictions.
        application.state.prediction_lock = RLock()

        yield

        application.state.engine = None

    application = FastAPI(
        title="Financial Fraud Detection API",
        description=(
            "IEEE-CIS transaction fraud-risk inference "
            "using the persisted HistGradientBoosting model."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # -----------------------------------------------------
    # GET /health
    # -----------------------------------------------------

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["Operations"],
    )
    def health(request: Request) -> HealthResponse:

        _get_engine(request)

        return HealthResponse(status="healthy")

    # -----------------------------------------------------
    # POST /predict
    # -----------------------------------------------------

    @application.post(
        "/predict",
        response_model=PredictionResponse,
        tags=["Inference"],
    )
    def predict(
        payload: dict[str, Any],
        request: Request,
    ) -> PredictionResponse:

        engine = _get_engine(request)

        try:
            with request.app.state.prediction_lock:
                result = engine.predict(payload)

        except ValidationError as exc:
            # Do not expose raw transaction values in errors.
            safe_errors = [
                {
                    "loc": list(error.get("loc", ())),
                    "msg": error.get("msg", "Invalid input."),
                    "type": error.get("type", "value_error"),
                }
                for error in exc.errors(include_url=False)
            ]

            raise HTTPException(
                status_code=422,
                detail=safe_errors,
            ) from exc

        except ValueError as exc:
            message = str(exc).lower()

            if "out-of-order transaction" in message or "must be later than the latest" in message:
                raise HTTPException(
                    status_code=409,
                    detail=("Transactions must be submitted in chronological order."),
                ) from exc

            # Unexpected feature/schema errors remain server errors.
            raise

        return PredictionResponse.model_validate(result)

    # -----------------------------------------------------
    # GET /model-info
    # -----------------------------------------------------

    @application.get(
        "/model-info",
        response_model=ModelInfoResponse,
        tags=["Model"],
    )
    def model_info(request: Request) -> ModelInfoResponse:

        engine = _get_engine(request)

        return _model_info(engine)

    return application


# Application entry point for Uvicorn.
app = create_app()
