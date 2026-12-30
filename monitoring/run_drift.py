from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
from evidently.presets import DataDriftPreset
from sklearn.pipeline import Pipeline

from src.config import CATEGORICAL_COLS, FEATURE_COLS, NUMERIC_COLS, settings
from src.data import load_raw_data, temporal_split

DEFAULT_DRIFT_SHARE: float = 0.50
DEFAULT_SAMPLE_SIZE: int = 25_000
DEFAULT_OUTPUT_DIR: Path = Path("artifacts/monitoring")


@dataclass(frozen=True)
class DriftEvaluationResult:
    """Structured drift summary & retrain-alert gate emitted by Evidently 0.7+."""

    scenario: str
    reference_rows: int
    current_rows: int
    drifted_features_count: int
    drifted_features_share: float
    drift_share_threshold: float
    dataset_drift_detected: bool
    prediction_drift_detected: bool
    prediction_drift_score: float | None
    prediction_drift_method: str | None
    prediction_drift_threshold: float | None
    top_drifted_features: list[dict[str, Any]]
    failed_tests_count: int
    total_tests_count: int
    retrain_alert: bool
    alert_reasons: list[str]
    html_report_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _status_is_fail(status_value: Any) -> bool:
    """Handle both string ('FAIL') and Enum status values in Evidently snapshots."""
    text = str(getattr(status_value, "value", status_value)).upper()
    return text in {"FAIL", "ERROR"} or text.endswith(".FAIL")


def _extract_metric_type(metric_entry: dict[str, Any]) -> str:
    cfg_type = str(metric_entry.get("config", {}).get("type", ""))
    if cfg_type:
        return cfg_type.rsplit(":", 1)[-1].rsplit(".", 1)[-1]
    metric_name = str(metric_entry.get("metric_name", ""))
    return metric_name.split("(", 1)[0].strip()


def _parse_evidently_snapshot(
    snapshot_dict: dict[str, Any],
    scenario: str,
    reference_rows: int,
    current_rows: int,
    drift_share: float,
    html_report_path: Path,
) -> DriftEvaluationResult:
    """Extract dataset drift, prediction drift, and pass/fail test gate from snapshot.dict()."""
    metrics = snapshot_dict.get("metrics", []) or []
    tests = snapshot_dict.get("tests", []) or []

    drifted_count = 0
    drifted_share = 0.0
    pred_score: float | None = None
    pred_method: str | None = None
    pred_threshold: float | None = None
    feature_scores: list[dict[str, Any]] = []

    for m in metrics:
        kind = _extract_metric_type(m)
        cfg = m.get("config", {}) or {}
        val = m.get("value")

        if kind == "DriftedColumnsCount":
            if isinstance(val, dict):
                drifted_count = int(val.get("count", 0))
                drifted_share = float(val.get("share", 0.0))
            elif val is not None:
                drifted_count = int(val)

        elif kind == "ValueDrift":
            col = cfg.get("column")
            score = float(val) if isinstance(val, (int, float, np.number)) else None
            method = str(cfg.get("method")) if cfg.get("method") is not None else None
            thr_raw = cfg.get("threshold")
            thr = float(thr_raw) if isinstance(thr_raw, (int, float, np.number)) else None

            if col == "prediction":
                pred_score = score
                pred_method = method
                pred_threshold = thr
            elif col is not None and score is not None:
                feature_scores.append(
                    {
                        "feature": str(col),
                        "score": round(score, 6),
                        "method": method,
                        "threshold": thr,
                    }
                )

    failed_tests: list[dict[str, Any]] = []
    dataset_drift_test_failed = False
    prediction_drift_test_failed = False
    drifted_feature_names: set[str] = set()

    for t in tests:
        if not _status_is_fail(t.get("status")):
            continue

        failed_tests.append(t)
        metric_cfg = t.get("metric_config", {}) or {}
        params = metric_cfg.get("params", {}) or {}
        test_blob = " ".join(
            [
                str(t.get("name", "")),
                str(t.get("description", "")),
                str(metric_cfg.get("type", "")),
            ]
        )
        col_name = params.get("column")

        if "DriftedColumnsCount" in test_blob or "Share of Drifted Columns" in test_blob:
            dataset_drift_test_failed = True
        elif col_name == "prediction" or "column prediction" in test_blob:
            prediction_drift_test_failed = True
        elif col_name is not None:
            drifted_feature_names.add(str(col_name))

    dataset_drift_detected = dataset_drift_test_failed or (drifted_share >= drift_share)
    prediction_drift_detected = prediction_drift_test_failed

    # Highlight failed features first, then sort by drift magnitude
    for item in feature_scores:
        item["drifted"] = item["feature"] in drifted_feature_names
    feature_scores.sort(
        key=lambda x: (not x["drifted"], -(x["score"] or 0.0)),
    )

    alert_reasons: list[str] = []
    if dataset_drift_detected:
        alert_reasons.append(
            f"Feature drift share {drifted_share:.2%} "
            f"({drifted_count}/{len(FEATURE_COLS)} features) "
            f"breached threshold {drift_share:.0%}."
        )
    if prediction_drift_detected:
        alert_reasons.append(
            f"Prediction score drift detected on 'prediction' "
            f"(score={pred_score}, method={pred_method}, threshold={pred_threshold})."
        )

    return DriftEvaluationResult(
        scenario=scenario,
        reference_rows=reference_rows,
        current_rows=current_rows,
        drifted_features_count=drifted_count,
        drifted_features_share=round(drifted_share, 4),
        drift_share_threshold=drift_share,
        dataset_drift_detected=dataset_drift_detected,
        prediction_drift_detected=prediction_drift_detected,
        prediction_drift_score=round(pred_score, 6) if pred_score is not None else None,
        prediction_drift_method=pred_method,
        prediction_drift_threshold=pred_threshold,
        top_drifted_features=feature_scores[:10],
        failed_tests_count=len(failed_tests),
        total_tests_count=len(tests),
        retrain_alert=bool(alert_reasons),
        alert_reasons=alert_reasons,
        html_report_path=str(html_report_path),
    )


def evaluate_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    scenario: str,
    html_output_path: Path,
    drift_share: float = DEFAULT_DRIFT_SHARE,
) -> DriftEvaluationResult:
    """Run Evidently 0.7+ DataDriftPreset + ValueDrift('prediction') with test gates."""
    required_cols = [*FEATURE_COLS, "prediction"]
    ref_frame = reference_df.loc[:, required_cols].copy()
    cur_frame = current_df.loc[:, required_cols].copy()

    # Cast numeric columns to float64 and categoricals to string for consistent stattests
    for col in (*NUMERIC_COLS, "prediction"):
        ref_frame[col] = ref_frame[col].astype("float64")
        cur_frame[col] = cur_frame[col].astype("float64")
    for col in CATEGORICAL_COLS:
        ref_frame[col] = ref_frame[col].astype(str)
        cur_frame[col] = cur_frame[col].astype(str)

    data_def = DataDefinition(
        numerical_columns=[*NUMERIC_COLS, "prediction"],
        categorical_columns=list(CATEGORICAL_COLS),
    )
    ref_dataset = Dataset.from_pandas(ref_frame, data_definition=data_def)
    cur_dataset = Dataset.from_pandas(cur_frame, data_definition=data_def)

    report = Report(
        [
            DataDriftPreset(columns=list(FEATURE_COLS), drift_share=drift_share),
            ValueDrift(column="prediction"),
        ],
        include_tests=True,
    )
    snapshot = report.run(current_data=cur_dataset, reference_data=ref_dataset)

    html_output_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_output_path))

    return _parse_evidently_snapshot(
        snapshot_dict=snapshot.dict(),
        scenario=scenario,
        reference_rows=len(ref_frame),
        current_rows=len(cur_frame),
        drift_share=drift_share,
        html_report_path=html_output_path,
    )


def apply_covariate_shift_shock(
    df: pd.DataFrame,
    random_state: int = settings.random_state,
) -> pd.DataFrame:
    """Inject a realistic multi-feature covariate shock simulating a fraud attack wave.

    Perturbs >60% of BAF features (velocity burst, degraded credit scores,
    inflated credit limits, synthetic-ID demographics, and shifted device/channel mix)
    so both DataDriftPreset and ValueDrift('prediction') must fire after re-scoring.
    """
    rng = np.random.default_rng(random_state)
    shocked = df.copy()
    n = len(shocked)

    # 1. Coordinated botnet / velocity spike across numeric features
    shocked["velocity_6h"] = shocked["velocity_6h"] * 3.5 + 15_000.0
    shocked["velocity_24h"] = shocked["velocity_24h"] * 3.0 + 12_000.0
    shocked["velocity_4w"] = shocked["velocity_4w"] * 2.5 + 8_000.0
    shocked["zip_count_4w"] = shocked["zip_count_4w"] * 4.0 + 2_500.0
    shocked["bank_branch_count_8w"] = shocked["bank_branch_count_8w"] * 5.0 + 200.0
    shocked["date_of_birth_distinct_emails_4w"] = (
        shocked["date_of_birth_distinct_emails_4w"] + rng.integers(10, 25, size=n)
    )
    shocked["device_distinct_emails_8w"] = rng.integers(2, 5, size=n).astype(float)

    # 2. Credit & application profile deterioration
    shocked["credit_risk_score"] = shocked["credit_risk_score"] - 180.0
    shocked["proposed_credit_limit"] = np.clip(
        shocked["proposed_credit_limit"] * 2.5 + 1_000.0, 500.0, 5_000.0
    )
    shocked["income"] = np.clip(shocked["income"] * 0.35, 0.05, 1.0)
    shocked["name_email_similarity"] = np.clip(shocked["name_email_similarity"] * 0.25, 0.0, 1.0)
    shocked["customer_age"] = np.clip(shocked["customer_age"] + 25.0, 18.0, 90.0)
    shocked["current_address_months_count"] = rng.integers(0, 8, size=n).astype(float)
    shocked["days_since_request"] = shocked["days_since_request"] + 14.0
    shocked["session_length_in_minutes"] = np.clip(
        shocked["session_length_in_minutes"] * 0.2, 0.5, 5.0
    )
    shocked["foreign_request"] = rng.choice([0, 1], size=n, p=[0.05, 0.95])
    shocked["email_is_free"] = rng.choice([0, 1], size=n, p=[0.05, 0.95])
    shocked["phone_home_valid"] = rng.choice([0, 1], size=n, p=[0.95, 0.05])
    shocked["keep_alive_session"] = rng.choice([0, 1], size=n, p=[0.95, 0.05])

    # 3. Categorical channel / OS mix collapse
    shocked["device_os"] = rng.choice(["windows", "other"], size=n, p=[0.85, 0.15])
    shocked["source"] = rng.choice(["TELEAPP", "INTERNET"], size=n, p=[0.75, 0.25])
    shocked["payment_type"] = rng.choice(["AC", "AB"], size=n, p=[0.80, 0.20])
    shocked["housing_status"] = rng.choice(["BA", "BE"], size=n, p=[0.80, 0.20])
    shocked["employment_status"] = rng.choice(["CF", "CC"], size=n, p=[0.75, 0.25])

    return shocked


def _sample_df(df: pd.DataFrame, sample_size: int, random_state: int) -> pd.DataFrame:
    if sample_size <= 0 or len(df) <= sample_size:
        return df.reset_index(drop=True)
    return df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)


def run_drift_suite(
    pipeline: Pipeline | None = None,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    drift_share: float = DEFAULT_DRIFT_SHARE,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Execute natural temporal drift (m5 vs m6-7) + simulated shock test."""
    if pipeline is None:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        model_uri = f"models:/{settings.registered_model_name}@{settings.model_alias}"
        print(f"Loading champion pipeline from {model_uri} ...")
        pipeline = mlflow.sklearn.load_model(model_uri)

    print(f"Loading BAF dataset from {settings.data_path} ...")
    raw_df = load_raw_data()
    splits = temporal_split(raw_df)

    x_val, _ = splits.get_xy("val")
    x_oot, _ = splits.get_xy("oot")

    ref_features = _sample_df(x_val, sample_size, settings.random_state)
    oot_features = _sample_df(x_oot, sample_size, settings.random_state + 1)
    shock_features = apply_covariate_shift_shock(oot_features, settings.random_state + 2)

    print(
        f"Scoring reference (m5, n={len(ref_features):,}), "
        f"natural OOT (m6-7, n={len(oot_features):,}), and shocked batch ..."
    )
    ref_scored = ref_features.copy()
    ref_scored["prediction"] = pipeline.predict_proba(ref_features)[:, 1]

    oot_scored = oot_features.copy()
    oot_scored["prediction"] = pipeline.predict_proba(oot_features)[:, 1]

    shock_scored = shock_features.copy()
    shock_scored["prediction"] = pipeline.predict_proba(shock_features)[:, 1]

    output_dir.mkdir(parents=True, exist_ok=True)
    natural_html = output_dir / "natural_drift_report.html"
    shock_html = output_dir / "shock_drift_report.html"

    print("Running Evidently 0.7+ Natural Temporal Drift report (Month 5 vs Months 6-7) ...")
    natural_res = evaluate_drift(
        reference_df=ref_scored,
        current_df=oot_scored,
        scenario="natural_temporal_m5_vs_m6_7",
        html_output_path=natural_html,
        drift_share=drift_share,
    )

    print("Running Evidently 0.7+ Simulated Covariate-Shift Shock test ...")
    shock_res = evaluate_drift(
        reference_df=ref_scored,
        current_df=shock_scored,
        scenario="simulated_covariate_shift_shock",
        html_output_path=shock_html,
        drift_share=drift_share,
    )

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "model_uri": f"models:/{settings.registered_model_name}@{settings.model_alias}",
        "drift_share_threshold": drift_share,
        "natural_temporal_drift": natural_res.to_dict(),
        "covariate_shift_shock": shock_res.to_dict(),
    }

    summary_path = output_dir / "drift_alert_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for res in (natural_res, shock_res):
        print(
            f"\n[{res.scenario}]\n"
            f"  Drifted features : {res.drifted_features_count}/{len(FEATURE_COLS)} "
            f"({res.drifted_features_share:.1%})\n"
            f"  Prediction drift : detected={res.prediction_drift_detected} "
            f"(score={res.prediction_drift_score}, method={res.prediction_drift_method})\n"
            f"  Tests failed     : {res.failed_tests_count}/{res.total_tests_count}\n"
            f"  RETRAIN ALERT    : {res.retrain_alert}\n"
            f"  HTML report      : {res.html_report_path}"
        )

    print(f"\nSaved JSON drift alert summary to {summary_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Evidently 0.7+ natural temporal drift and covariate-shift shock checks."
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help="Rows sampled per window (0 = use full split; default: 25000).",
    )
    parser.add_argument(
        "--drift-share",
        type=float,
        default=DEFAULT_DRIFT_SHARE,
        help="Share of drifted features that triggers dataset drift alert (default: 0.50).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for HTML reports and drift_alert_summary.json.",
    )
    args = parser.parse_args()
    run_drift_suite(
        sample_size=args.sample_size,
        drift_share=args.drift_share,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()