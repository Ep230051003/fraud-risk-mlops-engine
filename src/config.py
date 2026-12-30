from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Core target, time index, and constant drop columns
TARGET_COL: str = "fraud_bool"
TIME_COL: str = "month"
DROP_COLS: tuple[str, ...] = ("device_fraud_count",)

# Temporal split boundaries (strictly disjoint, chronological)
TRAIN_MONTHS: tuple[int, ...] = (0, 1, 2, 3, 4)
VAL_MONTHS: tuple[int, ...] = (5,)
OOT_MONTHS: tuple[int, ...] = (6, 7)

# 5 categorical predictors in BAF Base.csv
CATEGORICAL_COLS: tuple[str, ...] = (
    "payment_type",
    "employment_status",
    "housing_status",
    "source",
    "device_os",
)

# 24 numeric/binary predictors (32 total - target - month - device_fraud_count - 5 categorical)
NUMERIC_COLS: tuple[str, ...] = (
    "income",
    "name_email_similarity",
    "prev_address_months_count",
    "current_address_months_count",
    "customer_age",
    "days_since_request",
    "intended_balcon_amount",
    "zip_count_4w",
    "velocity_6h",
    "velocity_24h",
    "velocity_4w",
    "bank_branch_count_8w",
    "date_of_birth_distinct_emails_4w",
    "credit_risk_score",
    "email_is_free",
    "phone_home_valid",
    "phone_mobile_valid",
    "bank_months_count",
    "has_other_cards",
    "proposed_credit_limit",
    "foreign_request",
    "session_length_in_minutes",
    "keep_alive_session",
    "device_distinct_emails_8w",
)

FEATURE_COLS: tuple[str, ...] = NUMERIC_COLS + CATEGORICAL_COLS
EXPECTED_RAW_COLS: frozenset[str] = frozenset(
    (TARGET_COL, TIME_COL, *DROP_COLS, *FEATURE_COLS)
)

# Columns where -1 explicitly encodes a missing value
MINUS_ONE_SENTINEL_COLS: tuple[str, ...] = (
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
)

# Columns where any negative value (< 0) encodes a missing value
# (Valid negatives in credit_risk_score and velocity_6h are intentionally retained)
NEGATIVE_SENTINEL_COLS: tuple[str, ...] = ("intended_balcon_amount",)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_path: Path = Path("data/raw/Base.csv")
    mlflow_tracking_uri: str = "http://127.0.0.1:5000"
    mlflow_experiment_name: str = "baf-fraud-risk"
    registered_model_name: str = "fraud-risk-model"
    model_alias: str = "champion"
    prediction_log_path: Path = Path("artifacts/prediction_logs.jsonl")
    random_state: int = 42


settings = Settings()