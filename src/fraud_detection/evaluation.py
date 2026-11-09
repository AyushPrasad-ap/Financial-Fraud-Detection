"""Evaluation metrics for binary fraud detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _validate_predictions(y_true, y_score):
    """Validate binary labels and probability predictions."""
    labels = np.asarray(y_true)
    scores = np.asarray(y_score, dtype=float)

    if labels.ndim != 1 or scores.ndim != 1:
        raise ValueError("y_true and y_score must be one-dimensional.")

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
        raise ValueError("y_score values must be between 0 and 1.")

    return labels.astype(int), scores


def evaluate_binary_predictions(
    y_true,
    y_score,
    threshold: float = 0.5,
    k: int = 100,
) -> dict:
    """Calculate threshold, ranking, top-K and calibration metrics.

    Precision/recall/F1/FPR use the supplied threshold.
    Precision@K/Recall@K rank all transactions by predicted probability.
    """
    labels, scores = _validate_predictions(y_true, y_score)

    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")

    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer.")

    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    # Overall transaction-level top-K ranking.
    top_count = min(int(k), len(labels))
    top_indices = np.argsort(-scores, kind="stable")[:top_count]
    top_fraud_caught = int(labels[top_indices].sum())
    total_fraud = int(labels.sum())

    return {
        "Threshold": float(threshold),
        "Accuracy": float(accuracy_score(labels, predictions)),
        "Precision": float(precision_score(labels, predictions, zero_division=0)),
        "Recall": float(recall_score(labels, predictions, zero_division=0)),
        "F1": float(f1_score(labels, predictions, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(labels, scores)),
        "AveragePrecision": float(average_precision_score(labels, scores)),
        "FalsePositiveRate": float(fp / (fp + tn) if (fp + tn) else 0.0),
        "BrierScore": float(brier_score_loss(labels, scores)),
        "TruePositives": int(tp),
        "FalsePositives": int(fp),
        "TrueNegatives": int(tn),
        "FalseNegatives": int(fn),
        "TotalFraud": total_fraud,
        "AlertsAtThreshold": int(predictions.sum()),
        "K": int(k),
        "TopKTransactions": int(top_count),
        "FraudCaughtAtK": top_fraud_caught,
        "PrecisionAtK": float(top_fraud_caught / top_count if top_count else 0.0),
        "RecallAtK": float(top_fraud_caught / total_fraud if total_fraud else 0.0),
    }


def daily_top_k_metrics(
    y_true,
    y_score,
    day_groups,
    k: int = 100,
) -> pd.DataFrame:
    """Calculate transaction-level Precision@K and Recall@K per day.

    Each day contributes its highest-scoring min(K, daily transaction count)
    transactions. A day with fewer than K transactions uses all its rows.
    """
    labels, scores = _validate_predictions(y_true, y_score)
    groups = np.asarray(day_groups)

    if groups.ndim != 1 or len(groups) != len(labels):
        raise ValueError("day_groups must be one-dimensional and match y_true.")

    if pd.isna(groups).any():
        raise ValueError("day_groups must not contain missing values.")

    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer.")

    rows = []

    for day in pd.unique(groups):
        positions = np.flatnonzero(groups == day)

        day_labels = labels[positions]
        day_scores = scores[positions]

        selected_count = min(int(k), len(positions))
        selected_positions = np.argsort(
            -day_scores,
            kind="stable",
        )[:selected_count]

        fraud_caught = int(day_labels[selected_positions].sum())
        daily_fraud = int(day_labels.sum())

        rows.append(
            {
                "Day": day,
                "Transactions": int(len(positions)),  # noqa: RUF046
                "FraudCount": daily_fraud,
                "AlertsAtK": int(selected_count),
                "FraudCaughtAtK": fraud_caught,
                "PrecisionAtK": float(
                    fraud_caught / selected_count if selected_count else 0.0
                ),
                "RecallAtK": float(fraud_caught / daily_fraud if daily_fraud else 0.0),
            }
        )

    return pd.DataFrame(rows)


def build_calibration_table(
    y_true,
    y_score,
    n_bins: int = 10,
    strategy: str = "quantile",
) -> pd.DataFrame:
    """Return data for a reliability/calibration curve."""
    labels, scores = _validate_predictions(y_true, y_score)

    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or n_bins < 2:
        raise ValueError("n_bins must be an integer of at least 2.")

    if strategy not in {"uniform", "quantile"}:
        raise ValueError("strategy must be 'uniform' or 'quantile'.")

    observed, predicted = calibration_curve(
        labels,
        scores,
        n_bins=n_bins,
        strategy=strategy,  # type: ignore
    )

    return pd.DataFrame(
        {
            "MeanPredictedProbability": predicted,
            "ObservedFraudRate": observed,
        }
    )
