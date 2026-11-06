"""Training-only class-imbalance utilities for fraud detection."""

from __future__ import annotations

import numpy as np
import pandas as pd


def random_undersample_indices(
    y: np.ndarray | pd.Series,
    majority_to_minority_ratio: float = 1.0,
    random_state: int = 42,
) -> np.ndarray:
    """Return training-row indices after random majority-class undersampling.

    All minority-class rows are retained. Majority-class rows are sampled
    to achieve the requested approximate majority/minority ratio.

    The function returns indices only: apply them exclusively to training
    features and labels. Never apply them to validation or test data.
    """
    labels = np.asarray(y)

    if labels.ndim != 1:
        raise ValueError("y must be a one-dimensional target array.")

    if len(labels) == 0:
        raise ValueError("y must not be empty.")

    if pd.isna(labels).any():
        raise ValueError("y must not contain missing labels.")

    if not np.isfinite(majority_to_minority_ratio) or (majority_to_minority_ratio <= 0):
        raise ValueError("majority_to_minority_ratio must be a positive finite number.")

    classes, counts = np.unique(labels, return_counts=True)

    # First validate that exactly two classes exist.
    if len(classes) != 2:
        raise ValueError("Exactly two target classes are required.")

    # If the supplied data is already balanced, leave it unchanged.
    if counts[0] == counts[1]:
        return np.arange(len(labels), dtype=np.int64)

    minority_class = classes[np.argmin(counts)]
    majority_class = classes[np.argmax(counts)]

    minority_indices = np.flatnonzero(labels == minority_class)
    majority_indices = np.flatnonzero(labels == majority_class)

    # Retain every minority observation.
    # Sample only the majority observations.
    desired_majority_count = int(
        np.floor(majority_to_minority_ratio * len(minority_indices))
    )

    desired_majority_count = max(
        1,
        min(desired_majority_count, len(majority_indices)),
    )

    rng = np.random.default_rng(random_state)

    selected_majority = rng.choice(
        majority_indices,
        size=desired_majority_count,
        replace=False,
    )

    # Sort to preserve the relative input order of selected transactions.
    selected_indices = np.sort(np.concatenate([minority_indices, selected_majority]))

    return selected_indices.astype(np.int64)


def compute_scale_pos_weight(
    y: np.ndarray | pd.Series,
    positive_label: int = 1,
) -> float:
    """Calculate XGBoost's negative-to-positive class ratio.

    scale_pos_weight = number of negative examples / number of positive examples
    """
    labels = np.asarray(y)

    if labels.ndim != 1:
        raise ValueError("y must be a one-dimensional target array.")

    if len(labels) == 0:
        raise ValueError("y must not be empty.")

    if pd.isna(labels).any():
        raise ValueError("y must not contain missing labels.")

    classes = np.unique(labels)

    if len(classes) != 2:
        raise ValueError("Exactly two target classes are required.")

    if positive_label not in classes:
        raise ValueError(f"Positive label {positive_label} is not present in y.")

    positive_count = int(np.sum(labels == positive_label))
    negative_count = len(labels) - positive_count

    if positive_count == 0 or negative_count == 0:
        raise ValueError("Both positive and negative classes are required.")

    return float(negative_count / positive_count)
