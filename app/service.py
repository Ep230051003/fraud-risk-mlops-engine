from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from sklearn.pipeline import Pipeline

from app.explainer import ShapReasonExplainer
from app.schemas import ApplicationFeatures, BatchPredictResponse, PredictResponse
from src.config import FEATURE_COLS, settings
from src.threshold import decide_action


class FraudScoringService:
    """In-memory scoring, SHAP explainability, and JSONL prediction logging engine."""

    def __init__(
        self,
        pipeline: Pipeline,
        registered_model_name: str,
        model_alias: str,
        model_version: str,
        model_name: str,
        review_threshold: float,
        block_threshold: float,
        prediction_log_path: Path | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.registered_model_name = registered_model_name
        self.model_alias = model_alias
        self.model_version = model_version
        self.model_name = model_name
        self.review_threshold = review_threshold
        self.block_threshold = block_threshold
        self.prediction_log_path = prediction_log_path or settings.prediction_log_path
        self.explainer = ShapReasonExplainer(pipeline)
        self._log_lock = threading.Lock()

    @classmethod
    def from_mlflow(
        cls,
        tracking_uri: str | None = None,
        registered_model_name: str | None = None,
        alias: str | None = None,
        prediction_log_path: Path | None = None,
    ) -> FraudScoringService:
        """Load the @champion pipeline, concrete version, and threshold tags from MLflow."""
        uri = tracking_uri or settings.mlflow_tracking_uri
        reg_name = registered_model_name or settings.registered_model_name
        model_alias = alias or settings.model_alias

        mlflow.set_tracking_uri(uri)
        client = MlflowClient(tracking_uri=uri)
        mv = client.get_model_version_by_alias(name=reg_name, alias=model_alias)

        tags = mv.tags or {}
        if "review_threshold" not in tags or "block_threshold" not in tags:
            raise ValueError(
                f"Model {reg_name} v{mv.version} (@{model_alias}) is missing "
                "required 'review_threshold' / 'block_threshold' tags."
            )

        model_uri = f"models:/{reg_name}@{model_alias}"
        pipeline = mlflow.sklearn.load_model(model_uri)

        return cls(
            pipeline=pipeline,
            registered_model_name=reg_name,
            model_alias=model_alias,
            model_version=str(mv.version),
            model_name=tags.get("model_name", "unknown"),
            review_threshold=float(tags["review_threshold"]),
            block_threshold=float(tags["block_threshold"]),
            prediction_log_path=prediction_log_path or settings.prediction_log_path,
        )

    def _to_dataframe(self, applications: list[ApplicationFeatures]) -> pd.DataFrame:
        records = [app.model_dump() for app in applications]
        return pd.DataFrame.from_records(records, columns=list(FEATURE_COLS))

    def _append_logs(self, entries: list[dict[str, object]]) -> None:
        self.prediction_log_path.parent.mkdir(parents=True, exist_ok=True)
        payload = "\n".join(json.dumps(entry) for entry in entries) + "\n"
        with self._log_lock, self.prediction_log_path.open("a", encoding="utf-8") as fh:
            fh.write(payload)

    def predict_one(self, application: ApplicationFeatures) -> PredictResponse:
        batch_res = self.predict_batch([application])
        return batch_res.predictions[0]

    def predict_batch(self, applications: list[ApplicationFeatures]) -> BatchPredictResponse:
        t0 = time.perf_counter()
        df = self._to_dataframe(applications)

        probs = self.pipeline.predict_proba(df)[:, 1]
        reasons_list = self.explainer.explain_top_k(df, top_k=3)

        total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        per_item_latency_ms = round(total_latency_ms / len(applications), 2)
        timestamp_utc = datetime.now(UTC).isoformat()

        responses: list[PredictResponse] = []
        log_entries: list[dict[str, object]] = []

        for app, prob, reasons in zip(applications, probs, reasons_list, strict=True):
            req_id = str(uuid.uuid4())
            prob_f = float(prob)
            decision = decide_action(prob_f, self.review_threshold, self.block_threshold)

            responses.append(
                PredictResponse(
                    request_id=req_id,
                    fraud_probability=round(prob_f, 6),
                    decision=decision,
                    review_threshold=self.review_threshold,
                    block_threshold=self.block_threshold,
                    top_reasons=reasons,
                    model_version=self.model_version,
                    model_alias=self.model_alias,
                    model_name=self.model_name,
                    latency_ms=per_item_latency_ms,
                )
            )
            log_entries.append(
                {
                    "timestamp_utc": timestamp_utc,
                    "request_id": req_id,
                    "model_version": self.model_version,
                    "model_name": self.model_name,
                    "prediction": prob_f,
                    "decision": decision,
                    "latency_ms": per_item_latency_ms,
                    **app.model_dump(),
                }
            )

        self._append_logs(log_entries)

        return BatchPredictResponse(
            count=len(responses),
            model_version=self.model_version,
            model_alias=self.model_alias,
            model_name=self.model_name,
            latency_ms=total_latency_ms,
            predictions=responses,
        )