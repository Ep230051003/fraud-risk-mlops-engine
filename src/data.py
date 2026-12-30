from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import (
    CATEGORICAL_COLS,
    EXPECTED_RAW_COLS,
    FEATURE_COLS,
    MINUS_ONE_SENTINEL_COLS,
    NEGATIVE_SENTINEL_COLS,
    NUMERIC_COLS,
    OOT_MONTHS,
    TARGET_COL,
    TIME_COL,
    TRAIN_MONTHS,
    VAL_MONTHS,
    settings,
)


@dataclass(frozen=True)
class TemporalSplit:
    """Container for strictly ordered Train, Validation, and Out-of-Time splits."""

    train: pd.DataFrame
    val: pd.DataFrame
    oot: pd.DataFrame

    def get_xy(self, split_name: str) -> tuple[pd.DataFrame, pd.Series]:
        """Return (X, y) for a given split with leakage columns excluded."""
        split_map = {"train": self.train, "val": self.val, "oot": self.oot}
        if split_name not in split_map:
            raise ValueError(f"Unknown split '{split_name}'. Expected one of {tuple(split_map)}.")

        df = split_map[split_name]
        x = df.loc[:, list(FEATURE_COLS)].copy()
        y = df[TARGET_COL].astype(int).copy()
        return x, y


class BAFMissingValueSanitizer(BaseEstimator, TransformerMixin):
    """Replace BAF sentinel missing values with NaN inside an sklearn Pipeline.

    Stateless transformer so raw inference payloads undergo the exact same
    missing-value normalization as training data without train/serve skew.
    """

    def __init__(
        self,
        minus_one_cols: tuple[str, ...] = MINUS_ONE_SENTINEL_COLS,
        negative_cols: tuple[str, ...] = NEGATIVE_SENTINEL_COLS,
    ) -> None:
        self.minus_one_cols = minus_one_cols
        self.negative_cols = negative_cols

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> BAFMissingValueSanitizer:
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("BAFMissingValueSanitizer expects a pandas DataFrame.")

        out = X.copy()
        for col in self.minus_one_cols:
            if col in out.columns:
                out[col] = out[col].astype(float).mask(out[col] == -1, np.nan)

        for col in self.negative_cols:
            if col in out.columns:
                out[col] = out[col].astype(float).mask(out[col] < 0, np.nan)

        return out

    def get_feature_names_out(self, input_features: np.ndarray | None = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_


def validate_raw_schema(df: pd.DataFrame) -> None:
    """Verify exact BAF Base.csv column schema, target domain, and month bounds."""
    actual_cols = frozenset(df.columns)
    missing = EXPECTED_RAW_COLS - actual_cols
    extra = actual_cols - EXPECTED_RAW_COLS
    if missing or extra:
        raise ValueError(
            f"Schema mismatch. Missing columns: {sorted(missing)}; "
            f"Unexpected columns: {sorted(extra)}."
        )

    unique_targets = set(df[TARGET_COL].dropna().unique())
    if not unique_targets.issubset({0, 1}):
        raise ValueError(f"Target '{TARGET_COL}' must be binary {{0, 1}}, got {unique_targets}.")

    if df[TIME_COL].isna().any():
        raise ValueError(f"Time column '{TIME_COL}' contains missing values.")


def load_raw_data(path: Path | str | None = None) -> pd.DataFrame:
    """Load BAF Base.csv with explicit dtypes for lower memory usage on CPU laptops."""
    csv_path = Path(path) if path is not None else settings.data_path
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path.resolve()}'. "
            "Download NeurIPS 2022 BAF Base.csv into data/raw/Base.csv first."
        )

    dtype_map: dict[str, str] = {col: "object" for col in CATEGORICAL_COLS}
    dtype_map[TARGET_COL] = "int8"
    dtype_map[TIME_COL] = "int8"

    df = pd.read_csv(csv_path, dtype=dtype_map)
    validate_raw_schema(df)
    return df


def temporal_split(
    df: pd.DataFrame,
    train_months: tuple[int, ...] = TRAIN_MONTHS,
    val_months: tuple[int, ...] = VAL_MONTHS,
    oot_months: tuple[int, ...] = OOT_MONTHS,
) -> TemporalSplit:
    """Split dataset strictly by calendar month with runtime anti-leakage checks."""
    train_set, val_set, oot_set = set(train_months), set(val_months), set(oot_months)
    if (train_set & val_set) or (train_set & oot_set) or (val_set & oot_set):
        raise ValueError("Month ranges across train, val, and oot must be strictly disjoint.")

    if not (max(train_set) < min(val_set) and max(val_set) < min(oot_set)):
        raise ValueError(
            "Temporal splits must be strictly ordered: "
            "max(train) < min(val) and max(val) < min(oot)."
        )

    train_df = df.loc[df[TIME_COL].isin(train_months)].reset_index(drop=True)
    val_df = df.loc[df[TIME_COL].isin(val_months)].reset_index(drop=True)
    oot_df = df.loc[df[TIME_COL].isin(oot_months)].reset_index(drop=True)

    for name, subset in (("train", train_df), ("val", val_df), ("oot", oot_df)):
        if subset.empty:
            raise ValueError(f"Split '{name}' is empty. Check month values in dataset.")

    # Hard runtime assertion guaranteeing zero temporal leakage
    assert int(train_df[TIME_COL].max()) < int(val_df[TIME_COL].min())
    assert int(val_df[TIME_COL].max()) < int(oot_df[TIME_COL].min())

    return TemporalSplit(train=train_df, val=val_df, oot=oot_df)


def summarize_dataset(df: pd.DataFrame, splits: TemporalSplit) -> None:
    """Print dataset integrity, split fraud rates, and sentinel missingness audit."""
    print(f"Loaded Base.csv: {len(df):,} rows x {df.shape[1]} columns")
    print(
        f"Feature count: {len(FEATURE_COLS)} "
        f"({len(NUMERIC_COLS)} numeric, {len(CATEGORICAL_COLS)} categorical)"
    )
    print(f"device_fraud_count unique values: {df['device_fraud_count'].unique().tolist()}")
    print("\n--- Temporal Split Summary ---")
    split_items = (
        ("Train (m0-4)", splits.train),
        ("Val   (m5)  ", splits.val),
        ("OOT   (m6-7)", splits.oot),
    )
    for name, subset in split_items:
        months = sorted(subset[TIME_COL].unique().tolist())
        fraud_rate = subset[TARGET_COL].mean() * 100
        print(
            f"{name} | months={months} | rows={len(subset):>7,} | "
            f"frauds={int(subset[TARGET_COL].sum()):>5,} ({fraud_rate:.2f}%)"
        )

    print("\n--- Sentinel Missingness (Train Split) ---")
    sanitizer = BAFMissingValueSanitizer()
    x_train, _ = splits.get_xy("train")
    x_clean = sanitizer.fit_transform(x_train)
    for col in (*MINUS_ONE_SENTINEL_COLS, *NEGATIVE_SENTINEL_COLS):
        pct = x_clean[col].isna().mean() * 100
        print(f"  {col:<30s}: {pct:5.2f}% missing")


if __name__ == "__main__":
    raw_df = load_raw_data()
    data_splits = temporal_split(raw_df)
    summarize_dataset(raw_df, data_splits)