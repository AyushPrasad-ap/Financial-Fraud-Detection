"""Threshold optimization utilities for binary fraud detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def _validate_inputs(y_true, y_score):
    """Validate binary labels and predicted probabilities."""
    labels = np.asarray(y_true)
    scores = np.asarray(y_score, dtype=float)

    if labels.ndim != 1 or scores.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if len(labels) == 0 or len(labels) != len(scores):
        raise ValueError("Inputs must be non-empty and have equal lengths.")

    if pd.isna(labels).any():
        raise ValueError("y_true must not contain missing labels.")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("y_true must contain only binary labels 0 and 1.")

    if len(np.unique(labels)) != 2:
        raise ValueError("Both classes must be present in y_true.")

    if not np.isfinite(scores).all():
        raise ValueError("y_score must contain finite probabilities.")

    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be between 0 and 1.")

    return labels.astype(int), scores


def calculate_threshold_metrics(
    y_true,
    y_score,
    threshold: float,
) -> dict:
    """Calculate classification metrics at one probability threshold."""
    labels, scores = _validate_inputs(y_true, y_score)

    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")

    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    fpr = fp / (fp + tn) if fp + tn else 0.0

    return {
        "Threshold": float(threshold),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "FalsePositiveRate": float(fpr),
        "TruePositives": int(tp),
        "FalsePositives": int(fp),
        "TrueNegatives": int(tn),
        "FalseNegatives": int(fn),
        "Alerts": int(predictions.sum()),
        "AlertRate": float(predictions.mean()),
    }


def build_threshold_table(
    y_true,
    y_score,
    thresholds=None,
) -> pd.DataFrame:
    """Evaluate multiple thresholds and return an ordered comparison table."""
    labels, scores = _validate_inputs(y_true, y_score)

    if thresholds is None:
        thresholds = np.round(
            np.arange(0.05, 1.00, 0.05),
            2,
        )

    threshold_values = np.asarray(
        list(thresholds),
        dtype=float,
    )

    if threshold_values.ndim != 1 or len(threshold_values) == 0:
        raise ValueError("At least one threshold is required.")

    if not np.isfinite(threshold_values).all():
        raise ValueError("Thresholds must be finite.")

    if (threshold_values < 0).any() or (threshold_values > 1).any():
        raise ValueError("Thresholds must be between 0 and 1.")

    if len(np.unique(threshold_values)) != len(threshold_values):
        raise ValueError("Thresholds must not contain duplicates.")

    rows = [
        calculate_threshold_metrics(
            labels,
            scores,
            threshold,
        )
        for threshold in threshold_values
    ]

    return pd.DataFrame(rows).sort_values("Threshold").reset_index(drop=True)


def select_best_f1_threshold(
    threshold_table: pd.DataFrame,
) -> pd.Series:
    """Select maximum F1; break ties using recall, then higher threshold."""
    required = {
        "Threshold",
        "Precision",
        "Recall",
        "F1",
        "FalsePositiveRate",
        "Alerts",
    }

    missing = required - set(threshold_table.columns)

    if missing:
        raise ValueError(f"Threshold table is missing columns: {sorted(missing)}")

    if threshold_table.empty:
        raise ValueError("Threshold table must not be empty.")

    return threshold_table.sort_values(
        ["F1", "Recall", "Threshold"],
        ascending=[False, False, False],
    ).iloc[0]


def select_threshold_under_fpr(
    threshold_table: pd.DataFrame,
    max_fpr: float = 0.01,
) -> pd.Series:
    """Select highest recall subject to a maximum false-positive rate.

    Ties are resolved by higher precision and then the higher threshold.
    """
    if not np.isfinite(max_fpr) or not 0 <= max_fpr <= 1:
        raise ValueError("max_fpr must be between 0 and 1.")

    required = {
        "Threshold",
        "Precision",
        "Recall",
        "FalsePositiveRate",
        "Alerts",
    }

    missing = required - set(threshold_table.columns)

    if missing:
        raise ValueError(f"Threshold table is missing columns: {sorted(missing)}")

    eligible = threshold_table.loc[threshold_table["FalsePositiveRate"] <= max_fpr]

    if eligible.empty:
        raise ValueError("No evaluated threshold satisfies the maximum FPR constraint.")

    return eligible.sort_values(
        ["Recall", "Precision", "Threshold"],
        ascending=[False, False, False],
    ).iloc[0]
