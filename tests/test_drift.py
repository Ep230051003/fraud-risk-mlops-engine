from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from monitoring.run_drift import apply_covariate_shift_shock, evaluate_drift
from src.config import CATEGORICAL_COLS, FEATURE_COLS, NUMERIC_COLS
from src.features import build_model_pipeline


def _make_stationary_batch(n_rows: int, seed: int) -> pd.DataFrame:
    """Create a realistic IID synthetic BAF feature frame for drift gate testing."""
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {}
    binary_cols = {
        "email_is_free",
        "phone_home_valid",
        "phone_mobile_valid",
        "has_other_cards",
        "foreign_request",
        "keep_alive_session",
    }

    for col in NUMERIC_COLS:
        if col in binary_cols:
            data[col] = rng.integers(0, 2, size=n_rows)
        elif col in {"income", "name_email_similarity"}:
            data[col] = rng.uniform(0.1, 0.9, size=n_rows)
        elif col == "customer_age":
            data[col] = rng.uniform(20.0, 60.0, size=n_rows)
        elif col == "credit_risk_score":
            data[col] = rng.normal(150.0, 40.0, size=n_rows)
        elif col == "proposed_credit_limit":
            data[col] = rng.choice([200.0, 500.0, 1000.0, 1500.0], size=n_rows)
        else:
            data[col] = rng.uniform(1.0, 100.0, size=n_rows)

    cat_choices = {
        "payment_type": ["AA", "AB", "AD"],
        "employment_status": ["CA", "CB", "CD"],
        "housing_status": ["BB", "BC", "BD"],
        "source": ["INTERNET", "TELEAPP"],
        "device_os": ["linux", "macintosh", "windows"],
    }
    for col in CATEGORICAL_COLS:
        data[col] = rng.choice(cat_choices[col], size=n_rows)

    return pd.DataFrame(data, columns=list(FEATURE_COLS))


def test_drift_gate_passes_on_stationary_data_and_fires_on_shock(tmp_path: Path) -> None:
    ref_x = _make_stationary_batch(n_rows=300, seed=10)
    cur_clean_x = _make_stationary_batch(n_rows=300, seed=11)
    cur_shock_x = apply_covariate_shift_shock(cur_clean_x, random_state=12)

    # Fit a fast synthetic XGBoost pipeline so prediction probabilities respond to feature shifts
    rng = np.random.default_rng(42)
    y_train = (
        (ref_x["velocity_6h"] > 75.0).astype(int)
        | (ref_x["credit_risk_score"] < 100.0).astype(int)
        | (rng.random(len(ref_x)) < 0.05)
    ).astype(int)

    pipe, _ = build_model_pipeline("xgboost")
    pipe.set_params(model__n_estimators=15, model__max_depth=3, model__min_child_weight=1)
    pipe.fit(ref_x, y_train)

    ref_df = ref_x.assign(prediction=pipe.predict_proba(ref_x)[:, 1])
    clean_df = cur_clean_x.assign(prediction=pipe.predict_proba(cur_clean_x)[:, 1])
    shock_df = cur_shock_x.assign(prediction=pipe.predict_proba(cur_shock_x)[:, 1])

    clean_html = tmp_path / "clean_drift.html"
    clean_res = evaluate_drift(
        reference_df=ref_df,
        current_df=clean_df,
        scenario="stationary_baseline",
        html_output_path=clean_html,
        drift_share=0.50,
    )
    assert clean_html.exists()
    assert clean_res.dataset_drift_detected is False
    assert clean_res.prediction_drift_detected is False
    assert clean_res.retrain_alert is False
    assert clean_res.drifted_features_share < 0.30

    shock_html = tmp_path / "shock_drift.html"
    shock_res = evaluate_drift(
        reference_df=ref_df,
        current_df=shock_df,
        scenario="covariate_shock",
        html_output_path=shock_html,
        drift_share=0.50,
    )
    assert shock_html.exists()
    assert shock_res.dataset_drift_detected is True
    assert shock_res.prediction_drift_detected is True
    assert shock_res.retrain_alert is True
    assert shock_res.drifted_features_share >= 0.50
    assert len(shock_res.alert_reasons) >= 1