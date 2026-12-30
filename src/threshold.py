from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

DecisionAction = Literal["APPROVE", "MANUAL_REVIEW", "BLOCK"]

DEFAULT_FN_COST: float = 500.0
DEFAULT_FP_COST: float = 15.0
DEFAULT_TARGET_BLOCK_PRECISION: float = 0.35


@dataclass(frozen=True)
class ThresholdPolicy:
    """Business-cost calibrated thresholds for 3-tier fraud decisioning."""

    review_threshold: float
    block_threshold: float
    fn_cost: float
    fp_cost: float
    val_min_cost: float
    val_default_05_cost: float
    val_approve_all_cost: float
    val_cost_savings_vs_default: float
    val_recall_at_review: float
    val_fpr_at_review: float
    val_precision_at_block: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def compute_recall_at_fpr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_fpr: float = 0.05,
) -> float:
    """Compute maximum recall (TPR) achievable at or below max_fpr (BAF benchmark)."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = fpr <= max_fpr
    if not np.any(valid):
        return 0.0
    return float(np.max(tpr[valid]))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    """Compute primary BAF ranking, operating-point, and calibration metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    return {
        "pr_auc": float(average_precision_score(y_true_arr, y_prob_arr)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_prob_arr)),
        "recall_at_5pct_fpr": compute_recall_at_fpr(y_true_arr, y_prob_arr, max_fpr=0.05),
        "brier_score": float(brier_score_loss(y_true_arr, y_prob_arr)),
    }


def evaluate_cost_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    fn_cost: float = DEFAULT_FN_COST,
    fp_cost: float = DEFAULT_FP_COST,
) -> dict[str, float]:
    """Compute confusion counts, total dollar cost, recall, precision, and FPR."""
    y_t = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)

    tp = int(np.sum((y_t == 1) & (y_pred == 1)))
    fn = int(np.sum((y_t == 1) & (y_pred == 0)))
    fp = int(np.sum((y_t == 0) & (y_pred == 1)))
    tn = int(np.sum((y_t == 0) & (y_pred == 0)))

    total_cost = float(fn * fn_cost + fp * fp_cost)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "total_cost": total_cost,
        "recall": float(recall),
        "precision": float(precision),
        "fpr": float(fpr),
        "tp": float(tp),
        "fn": float(fn),
        "fp": float(fp),
        "tn": float(tn),
    }


def optimize_thresholds(
    y_val: np.ndarray,
    y_prob_val: np.ndarray,
    fn_cost: float = DEFAULT_FN_COST,
    fp_cost: float = DEFAULT_FP_COST,
    target_block_precision: float = DEFAULT_TARGET_BLOCK_PRECISION,
) -> ThresholdPolicy:
    """Find optimal review_threshold (min dollar cost) and block_threshold (high precision).

    Run strictly on Validation (month 5) probabilities, then freeze for OOT and serving.
    """
    y_t = np.asarray(y_val, dtype=int)
    probs = np.asarray(y_prob_val, dtype=float)

    # Dense grid concentrated in the low-probability fraud region plus full tail
    low_grid = np.linspace(0.002, 0.20, 200)
    high_grid = np.linspace(0.205, 0.95, 150)
    grid = np.unique(np.concatenate([low_grid, high_grid]))

    best_thr = 0.5
    best_stats: dict[str, float] | None = None
    best_cost = float("inf")

    for thr in grid:
        stats = evaluate_cost_at_threshold(y_t, probs, float(thr), fn_cost, fp_cost)
        if stats["total_cost"] < best_cost:
            best_cost = stats["total_cost"]
            best_thr = float(thr)
            best_stats = stats

    assert best_stats is not None

    # Find lowest threshold strictly above review_threshold meeting block precision target
    upper_grid = grid[grid > best_thr]
    block_thr = min(0.95, max(best_thr + 0.10, float(np.quantile(probs, 0.995))))
    block_prec = evaluate_cost_at_threshold(y_t, probs, block_thr, fn_cost, fp_cost)["precision"]

    for thr in upper_grid:
        stats = evaluate_cost_at_threshold(y_t, probs, float(thr), fn_cost, fp_cost)
        flagged = stats["tp"] + stats["fp"]
        if flagged >= 20 and stats["precision"] >= target_block_precision:
            block_thr = float(thr)
            block_prec = stats["precision"]
            break

    default_05_cost = evaluate_cost_at_threshold(y_t, probs, 0.5, fn_cost, fp_cost)["total_cost"]
    approve_all_cost = float(np.sum(y_t == 1) * fn_cost)

    return ThresholdPolicy(
        review_threshold=round(best_thr, 6),
        block_threshold=round(block_thr, 6),
        fn_cost=fn_cost,
        fp_cost=fp_cost,
        val_min_cost=best_cost,
        val_default_05_cost=default_05_cost,
        val_approve_all_cost=approve_all_cost,
        val_cost_savings_vs_default=default_05_cost - best_cost,
        val_recall_at_review=best_stats["recall"],
        val_fpr_at_review=best_stats["fpr"],
        val_precision_at_block=block_prec,
    )


def decide_action(
    probability: float,
    review_threshold: float,
    block_threshold: float,
) -> DecisionAction:
    """Route a predicted fraud probability into a 3-tier operational decision."""
    if not (0.0 <= review_threshold <= block_threshold <= 1.0):
        raise ValueError(
            f"Thresholds must satisfy 0 <= review ({review_threshold}) "
            f"<= block ({block_threshold}) <= 1."
        )
    if probability >= block_threshold:
        return "BLOCK"
    if probability >= review_threshold:
        return "MANUAL_REVIEW"
    return "APPROVE"