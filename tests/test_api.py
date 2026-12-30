from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.schemas import SAMPLE_APPLICATION
from app.service import FraudScoringService
from src.features import build_model_pipeline
from tests.test_data import _make_synthetic_baf


@pytest.fixture()
def api_client(tmp_path: Path) -> tuple[TestClient, Path]:
    """Spin up FastAPI with a real synthetic XGBoost pipeline + TreeExplainer."""
    df = _make_synthetic_baf(rows_per_month=12)
    x_train = df.loc[df["month"] < 5].drop(
        columns=["fraud_bool", "month", "device_fraud_count"]
    )
    y_train = df.loc[df["month"] < 5, "fraud_bool"].astype(int)

    pipe, _ = build_model_pipeline("xgboost")
    pipe.set_params(model__n_estimators=15, model__max_depth=3, model__min_child_weight=1)
    pipe.fit(x_train, y_train)

    log_file = tmp_path / "prediction_logs.jsonl"
    svc = FraudScoringService(
        pipeline=pipe,
        registered_model_name="fraud-risk-model",
        model_alias="champion",
        model_version="1",
        model_name="xgboost",
        review_threshold=0.020905,
        block_threshold=0.19602,
        prediction_log_path=log_file,
    )
    app = create_app(service=svc)
    with TestClient(app) as client:
        yield client, log_file


def test_health_endpoint_reports_champion_metadata(
    api_client: tuple[TestClient, Path],
) -> None:
    client, _ = api_client
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()

    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["explainer_ready"] is True
    assert body["model_version"] == "1"
    assert body["model_alias"] == "champion"
    assert body["model_name"] == "xgboost"


def test_predict_returns_decision_top3_shap_reasons_and_writes_log(
    api_client: tuple[TestClient, Path],
) -> None:
    client, log_file = api_client
    resp = client.post("/api/v1/predict", json=SAMPLE_APPLICATION)
    assert resp.status_code == 200
    body = resp.json()

    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["decision"] in {"APPROVE", "MANUAL_REVIEW", "BLOCK"}
    assert body["model_version"] == "1"
    assert body["latency_ms"] >= 0.0

    reasons = body["top_reasons"]
    assert len(reasons) == 3
    mags = [abs(r["shap_value"]) for r in reasons]
    assert mags == sorted(mags, reverse=True)
    for reason in reasons:
        assert reason["impact"] in {"increases_risk", "decreases_risk"}
        assert "fraud risk" in reason["description"]

    # Verify JSONL monitoring log
    assert log_file.exists()
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    logged = json.loads(lines[0])
    assert logged["request_id"] == body["request_id"]
    assert logged["decision"] == body["decision"]
    assert "prediction" in logged


def test_predict_batch_scores_multiple_records(
    api_client: tuple[TestClient, Path],
) -> None:
    client, log_file = api_client
    second_app = {**SAMPLE_APPLICATION, "credit_risk_score": 310, "device_os": "windows"}
    resp = client.post(
        "/api/v1/predict/batch",
        json={"applications": [SAMPLE_APPLICATION, second_app]},
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    assert all(len(p["top_reasons"]) == 3 for p in body["predictions"])

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


def test_predict_rejects_unknown_or_invalid_fields(
    api_client: tuple[TestClient, Path],
) -> None:
    client, _ = api_client
    bad_payload = {**SAMPLE_APPLICATION, "unexpected_field": 123}
    resp = client.post("/api/v1/predict", json=bad_payload)
    assert resp.status_code == 422