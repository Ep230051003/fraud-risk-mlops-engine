from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from app.schemas import (
    ApplicationFeatures,
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictResponse,
)
from app.service import FraudScoringService
from src.config import settings


def create_app(service: FraudScoringService | None = None) -> FastAPI:
    """Build the FastAPI application with optional dependency injection for testing."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if service is not None:
            application.state.scoring_service = service
        else:
            application.state.scoring_service = FraudScoringService.from_mlflow()
        yield

    application = FastAPI(
        title="Fraud Risk Prediction & Explainability API",
        version="1.0.0",
        description=(
            "Real-time bank account fraud scoring backed by MLflow @champion "
            "and cached SHAP TreeExplainer reason codes."
        ),
        lifespan=lifespan,
    )

    def _get_service(request: Request) -> FraudScoringService:
        svc: FraudScoringService | None = getattr(
            request.app.state,
            "scoring_service",
            None,
        )
        if svc is None:
            raise HTTPException(status_code=503, detail="Scoring model is not loaded.")
        return svc

    @application.get("/health", response_model=HealthResponse, tags=["ops"])
    def health(request: Request) -> HealthResponse:
        svc: FraudScoringService | None = getattr(
            request.app.state,
            "scoring_service",
            None,
        )
        if svc is None:
            return HealthResponse(
                status="degraded",
                model_loaded=False,
                explainer_ready=False,
                registered_model=settings.registered_model_name,
                model_alias=settings.model_alias,
            )
        return HealthResponse(
            status="ok",
            model_loaded=True,
            explainer_ready=svc.explainer is not None,
            registered_model=svc.registered_model_name,
            model_alias=svc.model_alias,
            model_version=svc.model_version,
            model_name=svc.model_name,
            review_threshold=svc.review_threshold,
            block_threshold=svc.block_threshold,
        )

    @application.post(
        "/api/v1/predict",
        response_model=PredictResponse,
        tags=["inference"],
    )
    def predict(payload: ApplicationFeatures, request: Request) -> PredictResponse:
        svc = _get_service(request)
        return svc.predict_one(payload)

    @application.post(
        "/api/v1/predict/batch",
        response_model=BatchPredictResponse,
        tags=["inference"],
    )
    def predict_batch(
        payload: BatchPredictRequest,
        request: Request,
    ) -> BatchPredictResponse:
        svc = _get_service(request)
        return svc.predict_batch(payload.applications)

    return application


app = create_app()