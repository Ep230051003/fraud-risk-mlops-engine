from __future__ import annotations

import numpy as np
import pytest

from src.features import build_model_pipeline
from src.threshold import (
    compute_classification_metrics,
    compute_recall_at_fpr,
    decide_action,
    evaluate_cost_at_threshold,
    optimize_thresholds,
)
from tests.test_data import _make_synthetic_baf


def test_recall_at_5pct_fpr_perfect_separation() -> None:
    y_true = np.array([0] * 95 + [1] * 5)
    y_prob = np.array([0.05] * 95 + [0.90] * 5)

    assert compute_recall_at_fpr(y_true, y_prob, max_fpr=0.05) == pytest.approx(1.0)


def test_cost_optimizer_beats_default_05_threshold_under_asymmetric_costs() -> None:
    rng = np.random.default_rng(7)
    n_neg, n_pos = 4000, 100
    y_val = np.array([0] * n_neg + [1] * n_pos)
    # Well-separated but low-probability fraud scores (typical of ~2.5% base rate)
    neg_probs = rng.beta(1.0, 40.0, size=n_neg)
    pos_probs = rng.beta(2.5, 10.0, size=n_pos)
    y_prob = np.concatenate([neg_probs, pos_probs])

    policy = optimize_thresholds(y_val, y_prob, fn_cost=500.0, fp_cost=15.0)
    opt_stats = evaluate_cost_at_threshold(y_val, y_prob, policy.review_threshold, 500.0, 15.0)

    assert policy.review_threshold < 0.25
    assert policy.block_threshold > policy.review_threshold
    assert opt_stats["total_cost"] < policy.val_default_05_cost
    assert policy.val_cost_savings_vs_default > 0.0


def test_decide_action_routes_three_tiers_correctly() -> None:
    assert decide_action(0.01, review_threshold=0.03, block_threshold=0.30) == "APPROVE"
    assert decide_action(0.03, review_threshold=0.03, block_threshold=0.30) == "MANUAL_REVIEW"
    assert decide_action(0.29, review_threshold=0.03, block_threshold=0.30) == "MANUAL_REVIEW"
    assert decide_action(0.30, review_threshold=0.03, block_threshold=0.30) == "BLOCK"

    with pytest.raises(ValueError, match="Thresholds must satisfy"):
        decide_action(0.5, review_threshold=0.40, block_threshold=0.20)


def test_classification_metrics_keys_and_bounds() -> None:
    y_true = np.array([0, 0, 0, 1, 1])
    y_prob = np.array([0.05, 0.10, 0.20, 0.60, 0.85])
    metrics = compute_classification_metrics(y_true, y_prob)

    assert set(metrics) == {"pr_auc", "roc_auc", "recall_at_5pct_fpr", "brier_score"}
    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert metrics["pr_auc"] == pytest.approx(1.0)


def test_pipeline_handles_sentinels_and_unseen_categories_without_error() -> None:
    df = _make_synthetic_baf(rows_per_month=8)
    x_train = df.loc[df["month"] < 5].drop(columns=["fraud_bool", "month", "device_fraud_count"])
    y_train = df.loc[df["month"] < 5, "fraud_bool"].astype(int)

    x_test = df.loc[df["month"] == 5].drop(columns=["fraud_bool", "month", "device_fraud_count"])
    x_test = x_test.copy()
    x_test.loc[x_test.index[0], "prev_address_months_count"] = -1
    x_test.loc[x_test.index[0], "device_os"] = "unseen_os_xyz"

    pipe, _ = build_model_pipeline("lightgbm")
    pipe.set_params(model__n_estimators=10, model__min_child_samples=2)
    pipe.fit(x_train, y_train)
    probs = pipe.predict_proba(x_test)[:, 1]

    assert probs.shape == (len(x_test),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))