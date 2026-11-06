"""Timestamp-safe expanding-window cross-validation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_expanding_time_folds(
    df: pd.DataFrame,
    timestamp_column: str = "TransactionDT",
    n_splits: int = 4,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate expanding chronological folds without splitting timestamp batches.

    The unique timestamps are divided into n_splits + 1 consecutive blocks.

    For each fold:
        - Training uses all blocks up to the current block.
        - Validation uses the immediately following block.

    Returned arrays contain positional row indices, not DataFrame index labels.
    The input DataFrame must already be sorted chronologically.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if timestamp_column not in df.columns:
        raise ValueError(f"Missing required timestamp column: {timestamp_column}")

    if not isinstance(n_splits, int) or isinstance(n_splits, bool):
        raise TypeError("n_splits must be an integer.")

    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    if len(df) == 0:
        raise ValueError("df must not be empty.")

    timestamps = pd.to_numeric(
        df[timestamp_column],
        errors="coerce",
    ).to_numpy(dtype="float64", na_value=np.nan)

    if not np.isfinite(timestamps).all():
        raise ValueError(f"{timestamp_column} must contain finite numeric values.")

    if (timestamps < 0).any():
        raise ValueError(f"{timestamp_column} must not contain negative values.")

    if np.any(np.diff(timestamps) < 0):
        raise ValueError(f"{timestamp_column} must be sorted in ascending order.")

    unique_timestamps = np.unique(timestamps)

    if len(unique_timestamps) < n_splits + 1:
        raise ValueError("Not enough distinct timestamps for the requested folds.")

    # Split unique timestamp values, never individual transaction rows.
    timestamp_blocks = np.array_split(
        unique_timestamps,
        n_splits + 1,
    )

    folds = []

    for fold_number in range(n_splits):
        train_end_time = timestamp_blocks[fold_number][-1]

        validation_times = timestamp_blocks[fold_number + 1]
        validation_start_time = validation_times[0]
        validation_end_time = validation_times[-1]

        train_end_position = np.searchsorted(
            timestamps,
            train_end_time,
            side="right",
        )

        validation_start_position = np.searchsorted(
            timestamps,
            validation_start_time,
            side="left",
        )

        validation_end_position = np.searchsorted(
            timestamps,
            validation_end_time,
            side="right",
        )

        train_indices = np.arange(
            train_end_position,
            dtype=np.int64,
        )

        validation_indices = np.arange(
            validation_start_position,
            validation_end_position,
            dtype=np.int64,
        )

        if len(train_indices) == 0 or len(validation_indices) == 0:
            raise ValueError(f"Fold {fold_number + 1} produced an empty partition.")

        # Explicitly enforce strict chronological separation.
        train_max_time = timestamps[train_indices[-1]]
        validation_min_time = timestamps[validation_indices[0]]

        if train_max_time >= validation_min_time:
            raise RuntimeError(f"Temporal leakage detected in fold {fold_number + 1}.")

        folds.append((train_indices, validation_indices))

    return folds
