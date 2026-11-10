"""Model explainability utilities for fraud detection."""

from __future__ import annotations

import numpy as np
import pandas as pd


def summarize_shap_importance(
    feature_names,
    shap_values,
) -> pd.DataFrame:
    """Rank features by mean absolute SHAP contribution."""
    names = np.asarray(feature_names, dtype=object)
    values = np.asarray(shap_values, dtype=float)

    if names.ndim != 1:
        raise ValueError("feature_names must be one-dimensional.")

    if values.ndim != 2:
        raise ValueError("shap_values must be a two-dimensional array.")

    if values.shape[1] != len(names):
        raise ValueError("SHAP feature count must match feature_names.")

    if not np.isfinite(values).all():
        raise ValueError("SHAP values must be finite.")

    result = pd.DataFrame(
        {
            "Feature": names,
            "MeanAbsSHAP": np.abs(values).mean(axis=0),
            "MeanSHAP": values.mean(axis=0),
        }
    )

    return result.sort_values(
        "MeanAbsSHAP",
        ascending=False,
    ).reset_index(drop=True)


def select_local_explanation_cases(
    df: pd.DataFrame,
    probability_column: str,
    threshold: float = 0.25,
    target_column: str = "isFraud",
    transaction_id_column: str = "TransactionID",
) -> pd.DataFrame:
    """Select four distinct representative validation transactions.

    Cases:
      1. High-confidence fraud: actual fraud with highest probability.
      2. False positive: legitimate transaction flagged as fraud,
         selecting the highest probability.
      3. False negative: actual fraud missed by the model, selecting
         the highest probability below the threshold.
      4. Borderline: remaining transaction closest to the threshold.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    required = {
        target_column,
        probability_column,
        transaction_id_column,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("df must not be empty.")

    labels = df[target_column].to_numpy()
    probabilities = df[probability_column].to_numpy(dtype=float)

    if pd.isna(labels).any():
        raise ValueError("Target must not contain missing values.")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Target must contain binary labels.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilities must be finite.")

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities must be between 0 and 1.")

    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")

    if df[transaction_id_column].duplicated().any():
        raise ValueError("Transaction IDs must be unique.")

    working = df.copy()
    working["_probability"] = probabilities

    fraud = working.loc[working[target_column] == 1]
    legitimate = working.loc[working[target_column] == 0]

    high_confidence = fraud.sort_values(
        "_probability",
        ascending=False,
    ).head(1)

    false_positives = (
        legitimate.loc[legitimate["_probability"] >= threshold]
        .sort_values(
            "_probability",
            ascending=False,
        )
        .head(1)
    )

    false_negatives = (
        fraud.loc[fraud["_probability"] < threshold]
        .sort_values(
            "_probability",
            ascending=False,
        )
        .head(1)
    )

    selected = [
        ("High-confidence fraud", high_confidence),
        ("False positive", false_positives),
        ("False negative", false_negatives),
    ]

    for case_name, frame in selected:
        if frame.empty:
            raise ValueError(
                f"Could not identify a validation example for: {case_name}"
            )

    selected_ids = {frame[transaction_id_column].iloc[0] for _, frame in selected}

    borderline_candidates = working.loc[
        ~working[transaction_id_column].isin(selected_ids)
    ].copy()

    if borderline_candidates.empty:
        raise ValueError("No transaction remains for borderline analysis.")

    borderline_candidates["_distance"] = np.abs(
        borderline_candidates["_probability"] - threshold
    )

    borderline = borderline_candidates.nsmallest(
        1,
        "_distance",
    )

    selected.append(("Borderline transaction", borderline))

    result_frames = []

    for case_name, frame in selected:
        output = frame.drop(
            columns=["_probability", "_distance"],
            errors="ignore",
        ).copy()

        output["ExplanationCase"] = case_name
        result_frames.append(output)

    return pd.concat(
        result_frames,
        ignore_index=True,
    )
