from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import (
    CATEGORICAL_COLS,
    DROP_COLS,
    EXPECTED_RAW_COLS,
    MINUS_ONE_SENTINEL_COLS,
    NUMERIC_COLS,
    TARGET_COL,
    TIME_COL,
)
from src.data import BAFMissingValueSanitizer, temporal_split, validate_raw_schema


def _make_synthetic_baf(rows_per_month: int = 10) -> pd.DataFrame:
    """Build a lightweight synthetic DataFrame matching the exact 32-column BAF schema."""
    rng = np.random.default_rng(42)
    records: dict[str, list[object]] = {col: [] for col in sorted(EXPECTED_RAW_COLS)}

    for month in range(8):
        for i in range(rows_per_month):
            records[TARGET_COL].append(1 if i == 0 else 0)
            records[TIME_COL].append(month)
            for col in DROP_COLS:
                records[col].append(0)
            for col in CATEGORICAL_COLS:
                records[col].append("AA")
            for col in NUMERIC_COLS:
                records[col].append(float(rng.uniform(0.0, 10.0)))

    return pd.DataFrame(records)


def test_temporal_split_enforces_strict_chronological_order() -> None:
    df = _make_synthetic_baf(rows_per_month=12)
    splits = temporal_split(df)

    assert set(splits.train[TIME_COL].unique()) == {0, 1, 2, 3, 4}
    assert set(splits.val[TIME_COL].unique()) == {5}
    assert set(splits.oot[TIME_COL].unique()) == {6, 7}
    assert splits.train[TIME_COL].max() < splits.val[TIME_COL].min()
    assert splits.val[TIME_COL].max() < splits.oot[TIME_COL].min()


def test_get_xy_excludes_target_time_and_constant_columns() -> None:
    df = _make_synthetic_baf(rows_per_month=5)
    splits = temporal_split(df)
    x_train, y_train = splits.get_xy("train")

    assert TARGET_COL not in x_train.columns
    assert TIME_COL not in x_train.columns
    for dropped in DROP_COLS:
        assert dropped not in x_train.columns
    assert len(x_train) == len(y_train) == 25


def test_temporal_split_rejects_overlapping_or_out_of_order_months() -> None:
    df = _make_synthetic_baf(rows_per_month=5)

    with pytest.raises(ValueError, match="disjoint"):
        temporal_split(df, train_months=(0, 1, 5), val_months=(5,), oot_months=(6, 7))

    with pytest.raises(ValueError, match="strictly ordered"):
        temporal_split(df, train_months=(0, 1, 6), val_months=(5,), oot_months=(7,))


def test_sentinel_sanitizer_converts_only_documented_missing_sentinels() -> None:
    df = _make_synthetic_baf(rows_per_month=2)
    splits = temporal_split(df)
    x_train, _ = splits.get_xy("train")

    # Inject documented sentinels in row 0
    for col in MINUS_ONE_SENTINEL_COLS:
        x_train.loc[0, col] = -1
    x_train.loc[0, "intended_balcon_amount"] = -1.45

    # Inject valid negative values that MUST be preserved
    x_train.loc[0, "credit_risk_score"] = -120.0
    x_train.loc[0, "velocity_6h"] = -45.2

    cleaned = BAFMissingValueSanitizer().fit_transform(x_train)

    for col in MINUS_ONE_SENTINEL_COLS:
        assert np.isnan(cleaned.loc[0, col]), f"Expected NaN for sentinel column {col}"
    assert np.isnan(cleaned.loc[0, "intended_balcon_amount"])
    assert cleaned.loc[0, "credit_risk_score"] == -120.0
    assert cleaned.loc[0, "velocity_6h"] == -45.2


def test_validate_raw_schema_catches_missing_column() -> None:
    df = _make_synthetic_baf(rows_per_month=2).drop(columns=["income"])
    with pytest.raises(ValueError, match="Schema mismatch"):
        validate_raw_schema(df)