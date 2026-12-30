from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import CATEGORICAL_COLS, NUMERIC_COLS, settings
from src.data import BAFMissingValueSanitizer

ENGINEERED_NUMERIC_COLS: tuple[str, ...] = (
    "prev_address_missing",
    "intended_balcon_missing",
    "bank_months_missing",
    "velocity_ratio_6h_24h",
    "velocity_ratio_24h_4w",
    "credit_limit_to_income",
)

ALL_NUMERIC_COLS: tuple[str, ...] = NUMERIC_COLS + ENGINEERED_NUMERIC_COLS


class BAFFeatureEngineer(BaseEstimator, TransformerMixin):
    """Row-wise, stateless domain feature engineering for BAF applications.

    Must run after BAFMissingValueSanitizer so missingness indicators capture
    converted sentinel NaNs before median imputation.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> BAFFeatureEngineer:
        self.input_columns_ = list(X.columns)
        self.feature_names_out_ = np.asarray(
            [*self.input_columns_, *ENGINEERED_NUMERIC_COLS],
            dtype=object,
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("BAFFeatureEngineer expects a pandas DataFrame.")

        out = X.copy()
        out["prev_address_missing"] = out["prev_address_months_count"].isna().astype(float)
        out["intended_balcon_missing"] = out["intended_balcon_amount"].isna().astype(float)
        out["bank_months_missing"] = out["bank_months_count"].isna().astype(float)

        # Short-term burst ratios using safe denominators (velocity can be negative)
        out["velocity_ratio_6h_24h"] = out["velocity_6h"] / (out["velocity_24h"].abs() + 1.0)
        out["velocity_ratio_24h_4w"] = out["velocity_24h"] / (out["velocity_4w"].abs() + 1.0)
        out["credit_limit_to_income"] = out["proposed_credit_limit"] / (
            out["income"].clip(lower=0.0) + 0.05
        )
        return out

    def get_feature_names_out(self, input_features: np.ndarray | None = None) -> np.ndarray:
        return self.feature_names_out_


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Build a leakage-free ColumnTransformer emitting dense, named features."""
    num_steps: list[tuple[str, BaseEstimator]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps: list[tuple[str, BaseEstimator]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), list(ALL_NUMERIC_COLS)),
            ("cat", Pipeline(cat_steps), list(CATEGORICAL_COLS)),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )


def build_model_pipeline(
    model_name: Literal["logistic_regression", "lightgbm", "xgboost"],
    random_state: int = settings.random_state,
) -> tuple[Pipeline, dict[str, object]]:
    """Construct an end-to-end raw-input sklearn Pipeline and its MLflow params."""
    if model_name == "logistic_regression":
        params: dict[str, object] = {
            "alpha": 1.0,
            "class_weight": "balanced",
            "max_iter": 500,
            "solver": "lbfgs",
            "random_state": random_state,
        }
        estimator = LogisticRegression(**params)
        preprocessor = build_preprocessor(scale_numeric=True)

    elif model_name == "lightgbm":
        params = {
            "n_estimators": 400,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": 50,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "n_jobs": -1,
            "random_state": random_state,
            "verbose": -1,
        }
        estimator = LGBMClassifier(**params)
        preprocessor = build_preprocessor(scale_numeric=False)

    elif model_name == "xgboost":
        params = {
            "n_estimators": 400,
            "learning_rate": 0.05,
            "max_depth": 6,
            "min_child_weight": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "eval_metric": "logloss",
            "n_jobs": -1,
            "random_state": random_state,
        }
        estimator = XGBClassifier(**params)
        preprocessor = build_preprocessor(scale_numeric=False)

    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    pipeline = Pipeline(
        steps=[
            ("sanitizer", BAFMissingValueSanitizer()),
            ("features", BAFFeatureEngineer()),
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )
    return pipeline, params