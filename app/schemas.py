from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.threshold import DecisionAction

SAMPLE_APPLICATION: dict[str, object] = {
    "income": 0.3,
    "name_email_similarity": 0.986,
    "prev_address_months_count": -1,
    "current_address_months_count": 25,
    "customer_age": 40,
    "days_since_request": 0.0067,
    "intended_balcon_amount": 102.45,
    "payment_type": "AA",
    "zip_count_4w": 1059,
    "velocity_6h": 13096.0,
    "velocity_24h": 7850.95,
    "velocity_4w": 6742.08,
    "bank_branch_count_8w": 5,
    "date_of_birth_distinct_emails_4w": 5,
    "employment_status": "CB",
    "credit_risk_score": 163,
    "email_is_free": 1,
    "housing_status": "BC",
    "phone_home_valid": 0,
    "phone_mobile_valid": 1,
    "bank_months_count": 9,
    "has_other_cards": 0,
    "proposed_credit_limit": 1500.0,
    "foreign_request": 0,
    "source": "INTERNET",
    "session_length_in_minutes": 16.22,
    "device_os": "linux",
    "keep_alive_session": 1,
    "device_distinct_emails_8w": 1,
}


class ApplicationFeatures(BaseModel):
    """Exact 29 raw BAF application features accepted at inference time."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [SAMPLE_APPLICATION]},
    )

    income: float = Field(..., ge=0.0, le=1.0)
    name_email_similarity: float = Field(..., ge=0.0, le=1.0)
    prev_address_months_count: float
    current_address_months_count: float
    customer_age: float = Field(..., ge=10.0, le=120.0)
    days_since_request: float = Field(..., ge=0.0)
    intended_balcon_amount: float
    zip_count_4w: float = Field(..., ge=0.0)
    velocity_6h: float
    velocity_24h: float
    velocity_4w: float
    bank_branch_count_8w: float = Field(..., ge=0.0)
    date_of_birth_distinct_emails_4w: float = Field(..., ge=0.0)
    credit_risk_score: float
    email_is_free: int = Field(..., ge=0, le=1)
    phone_home_valid: int = Field(..., ge=0, le=1)
    phone_mobile_valid: int = Field(..., ge=0, le=1)
    bank_months_count: float
    has_other_cards: int = Field(..., ge=0, le=1)
    proposed_credit_limit: float = Field(..., ge=0.0)
    foreign_request: int = Field(..., ge=0, le=1)
    session_length_in_minutes: float
    keep_alive_session: int = Field(..., ge=0, le=1)
    device_distinct_emails_8w: float
    payment_type: str = Field(..., min_length=1)
    employment_status: str = Field(..., min_length=1)
    housing_status: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1)
    device_os: str = Field(..., min_length=1)


class ReasonCode(BaseModel):
    """Human-readable SHAP explanation for a single risk driver."""

    feature: str
    impact: Literal["increases_risk", "decreases_risk"]
    shap_value: float
    description: str


class PredictResponse(BaseModel):
    request_id: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    decision: DecisionAction
    review_threshold: float
    block_threshold: float
    top_reasons: list[ReasonCode]
    model_version: str
    model_alias: str
    model_name: str
    latency_ms: float


class BatchPredictRequest(BaseModel):
    applications: list[ApplicationFeatures] = Field(..., min_length=1, max_length=1000)


class BatchPredictResponse(BaseModel):
    count: int
    model_version: str
    model_alias: str
    model_name: str
    latency_ms: float
    predictions: list[PredictResponse]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    explainer_ready: bool
    registered_model: str
    model_alias: str
    model_version: str | None = None
    model_name: str | None = None
    review_threshold: float | None = None
    block_threshold: float | None = None