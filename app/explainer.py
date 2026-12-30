from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from app.schemas import ReasonCode
from src.config import CATEGORICAL_COLS

FEATURE_LABELS: dict[str, str] = {
    "income": "Applicant income decile",
    "name_email_similarity": "Name-to-email similarity",
    "prev_address_months_count": "Months at previous address",
    "current_address_months_count": "Months at current address",
    "customer_age": "Applicant age",
    "days_since_request": "Days since application request",
    "intended_balcon_amount": "Intended balance transfer amount",
    "zip_count_4w": "Applications from same ZIP (4w)",
    "velocity_6h": "Application velocity (6h)",
    "velocity_24h": "Application velocity (24h)",
    "velocity_4w": "Application velocity (4w)",
    "bank_branch_count_8w": "Applications at same bank branch (8w)",
    "date_of_birth_distinct_emails_4w": "Distinct emails for same DOB (4w)",
    "credit_risk_score": "Internal credit risk score",
    "email_is_free": "Free email domain indicator",
    "phone_home_valid": "Home phone validity",
    "phone_mobile_valid": "Mobile phone validity",
    "bank_months_count": "Age of previous bank account (months)",
    "has_other_cards": "Existing cards with same bank",
    "proposed_credit_limit": "Proposed credit limit",
    "foreign_request": "Foreign origin request indicator",
    "session_length_in_minutes": "Application session length (minutes)",
    "keep_alive_session": "Session keep-alive preference",
    "device_distinct_emails_8w": "Distinct emails on device (8w)",
    "payment_type": "Payment plan type",
    "employment_status": "Employment status",
    "housing_status": "Housing status",
    "source": "Application channel",
    "device_os": "Device operating system",
    "prev_address_missing": "Missing previous address history",
    "intended_balcon_missing": "Missing balance transfer amount",
    "bank_months_missing": "Missing previous bank account history",
    "velocity_ratio_6h_24h": "Short-term velocity spike (6h/24h)",
    "velocity_ratio_24h_4w": "Recent velocity ratio (24h/4w)",
    "credit_limit_to_income": "Proposed credit limit to income ratio",
}


def _map_transformed_to_parent(transformed_name: str) -> str:
    """Map an encoded feature name (e.g., device_os_windows) back to its parent feature."""
    for cat_col in CATEGORICAL_COLS:
        if transformed_name.startswith(f"{cat_col}_"):
            return cat_col
    return transformed_name


def _extract_positive_class_shap(raw_values: object) -> np.ndarray:
    """Normalize SHAP output across XGBoost, LightGBM, and SHAP versions to shape (n, f)."""
    if isinstance(raw_values, list):
        arr = np.asarray(raw_values[1] if len(raw_values) > 1 else raw_values[0], dtype=float)
    else:
        arr = np.asarray(raw_values, dtype=float)

    if arr.ndim == 3:
        return arr[:, :, 1]
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr


class ShapReasonExplainer:
    """Cached TreeExplainer wrapper generating top-k banking reason codes."""

    def __init__(self, pipeline: Pipeline) -> None:
        self._preprocess = Pipeline(pipeline.steps[:-1])
        self._estimator = pipeline.named_steps["model"]
        preprocessor = pipeline.named_steps["preprocessor"]

        self._transformed_names = [str(c) for c in preprocessor.get_feature_names_out()]
        self._parent_names = [_map_transformed_to_parent(c) for c in self._transformed_names]

        try:
            self._explainer = shap.TreeExplainer(self._estimator)
        except Exception as exc:
            raise RuntimeError(
                "Failed to initialize shap.TreeExplainer for champion estimator. "
                "If using XGBoost >= 3.0, upgrade SHAP to >= 0.51.0."
            ) from exc

    def explain_top_k(
        self,
        raw_df: pd.DataFrame,
        top_k: int = 3,
    ) -> list[list[ReasonCode]]:
        """Compute top-k human-readable SHAP reason codes for each row in raw_df."""
        x_transformed = self._preprocess.transform(raw_df)
        raw_shap = self._explainer.shap_values(x_transformed)
        shap_matrix = _extract_positive_class_shap(raw_shap)

        all_reasons: list[list[ReasonCode]] = []
        for row_idx in range(len(raw_df)):
            # Aggregate one-hot columns back to parent feature via SHAP additivity
            grouped: dict[str, float] = {}
            for col_idx, parent_name in enumerate(self._parent_names):
                grouped[parent_name] = grouped.get(parent_name, 0.0) + float(
                    shap_matrix[row_idx, col_idx]
                )

            ranked = sorted(grouped.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
            row_reasons: list[ReasonCode] = []

            for feat_name, shap_val in ranked:
                impact = "increases_risk" if shap_val >= 0.0 else "decreases_risk"
                label = FEATURE_LABELS.get(feat_name, feat_name)
                verb = "increases" if shap_val >= 0.0 else "decreases"

                if feat_name in raw_df.columns:
                    raw_val = raw_df.iloc[row_idx][feat_name]
                    val_str = f"{raw_val:.2f}" if isinstance(raw_val, float) else str(raw_val)
                    desc = f"{label} ({val_str}) {verb} fraud risk ({shap_val:+.3f} log-odds)"
                else:
                    desc = f"{label} {verb} fraud risk ({shap_val:+.3f} log-odds)"

                row_reasons.append(
                    ReasonCode(
                        feature=feat_name,
                        impact=impact,
                        shap_value=round(shap_val, 5),
                        description=desc,
                    )
                )
            all_reasons.append(row_reasons)

        return all_reasons