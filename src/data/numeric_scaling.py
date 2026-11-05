"""Leakage-conscious numeric scaling utilities for fraud detection."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data.categorical_encoding import (
    NUMERIC_CATEGORICAL_COLUMNS,
    infer_categorical_columns,
)


def infer_numeric_columns(
    train_X: pd.DataFrame,
    excluded_columns: Sequence[str] = ("TransactionID", "isFraud"),
) -> tuple[list[str], list[str]]:
    """Identify continuous numeric columns using training data only.

    Returns:
        numeric_columns: Usable continuous numeric columns.
        all_missing_columns: Numeric columns with no observed training values.

    Numeric-coded categorical fields follow the existing Phase 9 rules.
    """
    if not isinstance(train_X, pd.DataFrame):
        raise TypeError("train_X must be a pandas DataFrame.")

    low_cat, high_cat, _ = infer_categorical_columns(train_X)
    categorical_columns = (
        set(low_cat) | set(high_cat) | set(NUMERIC_CATEGORICAL_COLUMNS)
    )
    excluded = set(excluded_columns) | categorical_columns

    numeric_candidates = [
        column
        for column in train_X.columns
        if column not in excluded
        and pd.api.types.is_numeric_dtype(train_X[column].dtype)
        and not pd.api.types.is_bool_dtype(train_X[column].dtype)
    ]

    all_missing_columns = [
        column for column in numeric_candidates if not train_X[column].notna().any()
    ]
    all_missing_set = set(all_missing_columns)

    numeric_columns = [
        column for column in numeric_candidates if column not in all_missing_set
    ]

    return numeric_columns, all_missing_columns


def build_numeric_preprocessor(
    train_X: pd.DataFrame,
    scale: bool = True,
    excluded_columns: Sequence[str] = ("TransactionID", "isFraud"),
) -> tuple[ColumnTransformer, list[str], list[str]]:
    """Build a numeric-only preprocessing transformer.

    Median imputation is always applied. When scale=True, StandardScaler is
    applied after imputation.

    Fit the returned transformer on training rows only and reuse it unchanged
    for validation/test data. Categorical fields are excluded and must be
    handled by the Phase 9 categorical encoder.

    Returns:
        preprocessor, numeric_columns, all_missing_numeric_columns
    """
    if not isinstance(train_X, pd.DataFrame):
        raise TypeError("train_X must be a pandas DataFrame.")

    numeric_columns, all_missing_columns = infer_numeric_columns(
        train_X,
        excluded_columns=excluded_columns,
    )

    if not numeric_columns:
        raise ValueError(
            "No usable continuous numeric columns were identified for scaling."
        )

    steps = [("imputer", SimpleImputer(strategy="median"))]

    if scale:
        steps.append(("scaler", StandardScaler()))  # type: ignore

    numeric_pipeline = Pipeline(steps)

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )

    return preprocessor, numeric_columns, all_missing_columns
