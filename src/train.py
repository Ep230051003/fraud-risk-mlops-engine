from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature

from src.config import NUMERIC_COLS, settings
from src.data import load_raw_data, temporal_split
from src.features import build_model_pipeline
from src.threshold import (
    DEFAULT_FN_COST,
    DEFAULT_FP_COST,
    ThresholdPolicy,
    compute_classification_metrics,
    evaluate_cost_at_threshold,
    optimize_thresholds,
)

ModelName = Literal["logistic_regression", "lightgbm", "xgboost"]
CANDIDATE_MODELS: tuple[ModelName, ...] = (
    "logistic_regression",
    "lightgbm",
    "xgboost",
)


@dataclass(frozen=True)
class BenchmarkResult:
    model_name: ModelName
    run_id: str
    model_uri: str
    val_metrics: dict[str, float]
    oot_metrics: dict[str, float]
    policy: ThresholdPolicy
    oot_cost: float
    train_seconds: float


def run_benchmark() -> BenchmarkResult:
    """Train, benchmark, and register the champion fraud model in MLflow 3.x."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    print(f"Loading dataset from {settings.data_path} ...")
    raw_df = load_raw_data()
    splits = temporal_split(raw_df)

    x_train, y_train = splits.get_xy("train")
    x_val, y_val = splits.get_xy("val")
    x_oot, y_oot = splits.get_xy("oot")
    input_example = x_train.head(5).copy()
    for col in NUMERIC_COLS:
        input_example[col] = input_example[col].astype("float64")

    results: list[BenchmarkResult] = []

    for model_name in CANDIDATE_MODELS:
        print(f"\n=== Training {model_name} ===")
        pipeline, params = build_model_pipeline(model_name)

        t0 = time.perf_counter()
        pipeline.fit(x_train, y_train)
        train_seconds = time.perf_counter() - t0

        val_probs = pipeline.predict_proba(x_val)[:, 1]
        oot_probs = pipeline.predict_proba(x_oot)[:, 1]

        val_metrics = compute_classification_metrics(y_val.to_numpy(), val_probs)
        oot_metrics = compute_classification_metrics(y_oot.to_numpy(), oot_probs)

        # Tune thresholds strictly on Month 5 validation predictions
        policy = optimize_thresholds(
            y_val.to_numpy(),
            val_probs,
            fn_cost=DEFAULT_FN_COST,
            fp_cost=DEFAULT_FP_COST,
        )

        # Evaluate frozen Month 5 threshold on Out-of-Time Months 6-7
        oot_cost_stats = evaluate_cost_at_threshold(
            y_oot.to_numpy(),
            oot_probs,
            threshold=policy.review_threshold,
            fn_cost=DEFAULT_FN_COST,
            fp_cost=DEFAULT_FP_COST,
        )

        model_family = "linear" if model_name == "logistic_regression" else "tree"
        signature = infer_signature(
            input_example,
            pipeline.predict_proba(input_example)[:, 1],
        )

        with mlflow.start_run(run_name=model_name) as run:
            mlflow.set_tags(
                {
                    "model_name": model_name,
                    "model_family": model_family,
                    "dataset": "baf-base",
                    "split_strategy": "temporal_m0-4_val_m5_oot_m6-7",
                }
            )
            mlflow.log_params(
                {
                    "model_name": model_name,
                    "train_rows": len(x_train),
                    "val_rows": len(x_val),
                    "oot_rows": len(x_oot),
                    "fn_cost": DEFAULT_FN_COST,
                    "fp_cost": DEFAULT_FP_COST,
                    **params,
                }
            )
            mlflow.log_metrics(
                {
                    "train_seconds": train_seconds,
                    "val_pr_auc": val_metrics["pr_auc"],
                    "val_roc_auc": val_metrics["roc_auc"],
                    "val_recall_at_5pct_fpr": val_metrics["recall_at_5pct_fpr"],
                    "val_brier_score": val_metrics["brier_score"],
                    "val_review_threshold": policy.review_threshold,
                    "val_block_threshold": policy.block_threshold,
                    "val_min_cost": policy.val_min_cost,
                    "val_default_05_cost": policy.val_default_05_cost,
                    "val_cost_savings_vs_default": policy.val_cost_savings_vs_default,
                    "val_recall_at_review": policy.val_recall_at_review,
                    "val_fpr_at_review": policy.val_fpr_at_review,
                    "val_precision_at_block": policy.val_precision_at_block,
                    "oot_pr_auc": oot_metrics["pr_auc"],
                    "oot_roc_auc": oot_metrics["roc_auc"],
                    "oot_recall_at_5pct_fpr": oot_metrics["recall_at_5pct_fpr"],
                    "oot_brier_score": oot_metrics["brier_score"],
                    "oot_total_cost": oot_cost_stats["total_cost"],
                    "oot_recall_at_review": oot_cost_stats["recall"],
                    "oot_fpr_at_review": oot_cost_stats["fpr"],
                }
            )
            mlflow.log_dict(policy.to_dict(), "threshold_policy.json")

            # MLflow 3.x: use name= instead of deprecated artifact_path=
            # Use cloudpickle so sklearn Pipelines wrapping custom transformers,
            # LightGBM, and XGBoost serialize cleanly across all 3 candidates.
            model_info = mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                signature=signature,
                input_example=input_example,
                serialization_format="cloudpickle",
            )

        res = BenchmarkResult(
            model_name=model_name,
            run_id=run.info.run_id,
            model_uri=model_info.model_uri,
            val_metrics=val_metrics,
            oot_metrics=oot_metrics,
            policy=policy,
            oot_cost=oot_cost_stats["total_cost"],
            train_seconds=train_seconds,
        )
        results.append(res)
        print(
            f"  Done in {train_seconds:.1f}s | "
            f"Val PR-AUC={val_metrics['pr_auc']:.4f}, "
            f"Recall@5%FPR={val_metrics['recall_at_5pct_fpr']:.4f}, "
            f"Brier={val_metrics['brier_score']:.5f} | "
            f"Thr(rev={policy.review_threshold:.3f}, blk={policy.block_threshold:.3f}) | "
            f"Val Cost=${policy.val_min_cost:,.0f} (vs $0.5=${policy.val_default_05_cost:,.0f}) | "
            f"OOT PR-AUC={oot_metrics['pr_auc']:.4f}"
        )

    # Select champion strictly on Validation (Month 5) PR-AUC, tie-breaking on Recall@5% FPR
    winner = max(
        results,
        key=lambda r: (r.val_metrics["pr_auc"], r.val_metrics["recall_at_5pct_fpr"]),
    )

    print(
        f"\n=== Promoting Champion: {winner.model_name} "
        f"(Val PR-AUC={winner.val_metrics['pr_auc']:.4f}) ==="
    )
    mv = mlflow.register_model(
        model_uri=winner.model_uri,
        name=settings.registered_model_name,
    )

    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    client.set_registered_model_alias(
        name=settings.registered_model_name,
        alias="champion",
        version=mv.version,
    )

    version_tags = {
        "model_name": winner.model_name,
        "model_family": "linear" if winner.model_name == "logistic_regression" else "tree",
        "review_threshold": f"{winner.policy.review_threshold:.6f}",
        "block_threshold": f"{winner.policy.block_threshold:.6f}",
        "fn_cost": f"{winner.policy.fn_cost:.2f}",
        "fp_cost": f"{winner.policy.fp_cost:.2f}",
        "val_pr_auc": f"{winner.val_metrics['pr_auc']:.6f}",
        "val_recall_at_5pct_fpr": f"{winner.val_metrics['recall_at_5pct_fpr']:.6f}",
        "val_brier_score": f"{winner.val_metrics['brier_score']:.6f}",
        "oot_pr_auc": f"{winner.oot_metrics['pr_auc']:.6f}",
        "oot_recall_at_5pct_fpr": f"{winner.oot_metrics['recall_at_5pct_fpr']:.6f}",
    }
    for key, val in version_tags.items():
        client.set_model_version_tag(
            name=settings.registered_model_name,
            version=mv.version,
            key=key,
            value=val,
        )

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    summary_path = artifacts_dir / "champion_summary.json"
    summary_payload = {
        "registered_model_name": settings.registered_model_name,
        "alias": "champion",
        "version": mv.version,
        "model_name": winner.model_name,
        "run_id": winner.run_id,
        "val_metrics": winner.val_metrics,
        "oot_metrics": winner.oot_metrics,
        "threshold_policy": winner.policy.to_dict(),
        "oot_total_cost": winner.oot_cost,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(
        f"Registered models:/{settings.registered_model_name}@champion "
        f"(version {mv.version}) and wrote {summary_path}"
    )
    return winner


if __name__ == "__main__":
    run_benchmark()