"""Error-analysis utilities for binary fraud detection."""

from __future__ import annotations

import numpy as np
import pandas as pd


def annotate_prediction_errors(
    df: pd.DataFrame,
    target_column: str = "isFraud",
    prediction_column: str = "prediction",
) -> pd.DataFrame:
    """Label each transaction as TP, FP, TN or FN."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    required = {target_column, prediction_column}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    y_true = df[target_column].to_numpy()
    y_pred = df[prediction_column].to_numpy()

    if pd.isna(y_true).any() or pd.isna(y_pred).any():
        raise ValueError("Labels and predictions must not contain missing values.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError("Predictions must contain only 0 and 1.")

    result = df.copy()

    conditions = [
        (y_true == 1) & (y_pred == 1),
        (y_true == 0) & (y_pred == 1),
        (y_true == 0) & (y_pred == 0),
        (y_true == 1) & (y_pred == 0),
    ]

    result["ErrorType"] = np.select(
        conditions,
        ["TP", "FP", "TN", "FN"],
        default="UNKNOWN",
    )

    return result


def summarize_error_slices(
    df: pd.DataFrame,
    group_column: str,
) -> pd.DataFrame:
    """Summarize classification errors and metrics for each feature group."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    required = {
        group_column,
        "isFraud",
        "prediction",
        "ErrorType",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        return pd.DataFrame()

    global_fp = int((df["ErrorType"] == "FP").sum())
    global_fn = int((df["ErrorType"] == "FN").sum())

    rows = []

    for group_value, group in df.groupby(
        group_column,
        dropna=False,
        observed=True,
        sort=False,
    ):
        tp = int((group["ErrorType"] == "TP").sum())
        fp = int((group["ErrorType"] == "FP").sum())
        tn = int((group["ErrorType"] == "TN").sum())
        fn = int((group["ErrorType"] == "FN").sum())

        total = len(group)
        fraud_count = tp + fn
        predicted_fraud = tp + fp

        rows.append(
            {
                "Feature": group_column,
                "Group": ("__MISSING__" if pd.isna(group_value) else str(group_value)),
                "Transactions": int(total),
                "FraudCount": int(fraud_count),
                "FraudRate": (fraud_count / total if total else 0.0),
                "TruePositives": tp,
                "FalsePositives": fp,
                "TrueNegatives": tn,
                "FalseNegatives": fn,
                "Precision": (tp / predicted_fraud if predicted_fraud else 0.0),
                "Recall": (tp / fraud_count if fraud_count else 0.0),
                "FalsePositiveRate": (fp / (fp + tn) if (fp + tn) else 0.0),
                "FalsePositiveShare": (fp / global_fp if global_fp else 0.0),
                "FalseNegativeShare": (fn / global_fn if global_fn else 0.0),
            }
        )

    return pd.DataFrame(rows)


def select_error_examples(
    df: pd.DataFrame,
    error_type: str,
    probability_column: str,
    n: int = 20,
) -> pd.DataFrame:
    """Return representative errors ranked by prediction confidence.

    False positives: highest fraud probabilities first.
    False negatives: lowest fraud probabilities first.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if error_type not in {"FP", "FN"}:
        raise ValueError("error_type must be 'FP' or 'FN'.")

    if probability_column not in df.columns:
        raise ValueError(f"Missing probability column: {probability_column}")

    if "ErrorType" not in df.columns:
        raise ValueError("DataFrame must contain ErrorType.")

    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer.")

    candidates = df.loc[df["ErrorType"] == error_type].copy()

    if candidates[probability_column].isna().any():
        raise ValueError("Error probabilities must not be missing.")

    if error_type == "FP":
        candidates = candidates.sort_values(
            probability_column,
            ascending=False,
        )
    else:
        candidates = candidates.sort_values(
            probability_column,
            ascending=True,
        )

    return candidates.head(n).reset_index(drop=True)
