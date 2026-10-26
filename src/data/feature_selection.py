"""Leakage-conscious feature-selection diagnostics for financial fraud detection."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

CATEGORICAL_HINTS = {
    "ProductCD",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
    "addr1",
    "addr2",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "M1",
    "M2",
    "M3",
    "M4",
    "M5",
    "M6",
    "M7",
    "M8",
    "M9",
    "time_bucket",
    "amount_bucket",
    "card1_addr1",
    "card1_email_domain",
    "card1_product",
    "device_product",
}

BASE_METADATA = {
    "elapsed_day": (
        "TransactionDT",
        "floor(TransactionDT / 86400)",
        "Low",
        "Elapsed-day index, not a calendar date.",
    ),
    "elapsed_hour": (
        "TransactionDT",
        "Hour index within elapsed 24-hour cycle",
        "Low",
        "Not an actual clock hour.",
    ),
    "time_bucket": (
        "TransactionDT",
        "Six-hour elapsed-time category",
        "Low",
        "Relative to the unknown time reference.",
    ),
    "log_transaction_amount": (
        "TransactionAmt",
        "log1p for non-negative amounts",
        "Low",
        "Negative/missing values remain missing.",
    ),
    "amount_decimal_part": (
        "TransactionAmt",
        "Absolute fractional part rounded to 3 decimals",
        "Low",
        "Row-level transformation.",
    ),
    "amount_bucket": (
        "TransactionAmt",
        "Fixed EDA-informed amount bands",
        "Low",
        "Missing/negative values have explicit categories.",
    ),
    "num_missing_features": (
        "Raw predictors",
        "Count missing raw predictor values",
        "Low",
        "Excludes identifiers, target, timestamp and known engineered fields.",
    ),
    "identity_available": (
        "id_* columns",
        "1 if any available identity field is observed",
        "Low",
        "Availability indicator, not a causal explanation.",
    ),
    "num_missing_identity_features": (
        "id_* columns",
        "Count missing identity fields",
        "Low",
        "Uses available identity columns.",
    ),
    "num_missing_card_features": (
        "card1-card6",
        "Count missing card fields",
        "Low",
        "Uses available card columns.",
    ),
    "card1_addr1": (
        "card1 + addr1",
        "Concatenate components with explicit missing markers",
        "Medium",
        "Categorical combination; encoding belongs to Phase 9.",
    ),
    "card1_email_domain": (
        "card1 + P_emaildomain",
        "Concatenate components with explicit missing markers",
        "Medium",
        "Potentially high cardinality; encoding belongs to Phase 9.",
    ),
    "card1_product": (
        "card1 + ProductCD",
        "Concatenate components with explicit missing markers",
        "Medium",
        "Categorical combination; encoding belongs to Phase 9.",
    ),
    "device_product": (
        "DeviceType + DeviceInfo + ProductCD",
        "Concatenate components with explicit missing markers",
        "Medium",
        "Categorical combination; encoding belongs to Phase 9.",
    ),
    "card1_past_frequency": (
        "card1",
        "Prior count / all transactions at earlier timestamps",
        "Medium",
        "Must remain strictly past-only.",
    ),
    "P_emaildomain_past_frequency": (
        "P_emaildomain",
        "Prior count / all transactions at earlier timestamps",
        "Medium",
        "Must remain strictly past-only.",
    ),
    "DeviceType_past_count": (
        "DeviceType",
        "Count matching values at earlier timestamps",
        "Medium",
        "Must remain strictly past-only.",
    ),
    "DeviceType_past_frequency": (
        "DeviceType",
        "Prior count / all transactions at earlier timestamps",
        "Medium",
        "Must remain strictly past-only.",
    ),
    "DeviceInfo_past_count": (
        "DeviceInfo",
        "Count matching values at earlier timestamps",
        "Medium",
        "Must remain strictly past-only.",
    ),
    "DeviceInfo_past_frequency": (
        "DeviceInfo",
        "Prior count / all transactions at earlier timestamps",
        "Medium",
        "Must remain strictly past-only.",
    ),
}


def _feature_type(name: str, series: pd.Series) -> str:
    """Determine a useful audit type without treating card IDs as continuous."""
    if name in CATEGORICAL_HINTS or name.startswith(
        ("card1_addr1", "card1_email_domain")
    ):
        return "categorical"

    if (
        pd.api.types.is_object_dtype(series.dtype)
        or pd.api.types.is_string_dtype(series.dtype)
        or isinstance(series.dtype, pd.CategoricalDtype)
    ):
        return "categorical"

    if pd.api.types.is_bool_dtype(series.dtype):
        return "binary"

    return "numeric" if pd.api.types.is_numeric_dtype(series.dtype) else "categorical"


def _metadata_for_feature(
    column: str,
    series: pd.Series,
) -> tuple[str, str, str, str]:
    """Return source, transformation, leakage risk and notes for the catalogue."""
    if column in BASE_METADATA:
        return BASE_METADATA[column]

    # The more specific card+address prefix must be checked before card1.
    for prefix, entity in (
        ("card1_addr1", "card1 + addr1"),
        ("card1", "card1"),
        ("device", "DeviceType + DeviceInfo"),
        ("email_domain", "P_emaildomain"),
    ):
        if column.startswith(prefix + "_"):
            if column.endswith("_prev_txn_count"):
                return (
                    entity,
                    "Count transactions at strictly earlier timestamps",
                    "Medium",
                    "Past-only history feature.",
                )
            if column.endswith("_prev_avg_amount"):
                return (
                    entity,
                    "Mean of previous non-missing transaction amounts",
                    "Medium",
                    "Past-only history feature.",
                )
            if column.endswith("_prev_max_amount"):
                return (
                    entity,
                    "Maximum of previous non-missing transaction amounts",
                    "Medium",
                    "Past-only history feature.",
                )
            if column.endswith("_seconds_since_prev"):
                return (
                    entity,
                    "Seconds since previous distinct entity timestamp",
                    "Medium",
                    "Past-only history feature.",
                )
            if column.endswith("_prev_txn_count_24h"):
                return (
                    entity,
                    "Prior transaction count in [t - 86400, t)",
                    "Medium",
                    "Past-only 24-hour window.",
                )

    return (
        "Raw",
        "Raw value; unchanged",
        "Low",
        "Assess quality, redundancy, usefulness and temporal stability.",
    )


def build_feature_quality_report(
    df: pd.DataFrame,
    target_column: str = "isFraud",
    identifier_columns: Sequence[str] = ("TransactionID",),
    extreme_missing_threshold: float = 0.95,
    near_constant_threshold: float = 0.995,
) -> pd.DataFrame:
    """Flag constants, near-constants and extreme missingness without auto-dropping."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not 0 < extreme_missing_threshold <= 1:
        raise ValueError("extreme_missing_threshold must be in (0, 1].")
    if not 0 < near_constant_threshold <= 1:
        raise ValueError("near_constant_threshold must be in (0, 1].")

    identifiers = set(identifier_columns)
    rows = []
    n_rows = len(df)

    for column in df.columns:
        series = df[column]
        missing_count = int(series.isna().sum())
        missing_rate = float(missing_count / n_rows) if n_rows else np.nan
        nunique = int(series.nunique(dropna=True))
        non_missing = series.dropna()

        dominant = (
            float(non_missing.value_counts(normalize=True).iloc[0])
            if len(non_missing)
            else np.nan
        )

        constant = nunique <= 1
        near_constant = bool(
            nunique > 1
            and np.isfinite(dominant)
            and dominant >= near_constant_threshold
        )
        extreme_missing = bool(
            np.isfinite(missing_rate) and missing_rate >= extreme_missing_threshold
        )

        if column in identifiers:
            role = "identifier"
            action = "Exclude from predictors; retain for traceability/joins."
        elif column == target_column:
            role = "target"
            action = "Target only; never include as a predictor."
        else:
            role, flags = "predictor candidate", []
            if constant:
                flags.append("constant/all-missing: review for exclusion")
            if near_constant:
                flags.append("near-constant: review, do not auto-drop")
            if extreme_missing:
                flags.append("extreme missingness: review against signal value")
            action = (
                "; ".join(flags)
                if flags
                else "Candidate; assess redundancy, usefulness, and stability."
            )

        rows.append(
            {
                "Feature": column,
                "Type": _feature_type(str(column), series),
                "Role": role,
                "Dtype": str(series.dtype),
                "MissingCount": missing_count,
                "MissingRate": missing_rate,
                "UniqueNonMissing": nunique,
                "DominantValueShare": dominant,
                "IsConstantOrAllMissing": bool(constant),
                "IsNearConstant": near_constant,
                "IsExtremeMissingness": extreme_missing,
                "SuggestedAction": action,
            }
        )

    return pd.DataFrame(rows)


def find_highly_correlated_numeric_pairs(
    df: pd.DataFrame,
    target_column: str = "isFraud",
    identifier_columns: Sequence[str] = ("TransactionID",),
    categorical_columns: Sequence[str] = (),
    threshold: float = 0.95,
    sample_size: int = 50_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Find highly correlated numeric pairs using a training-only sample."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1].")
    if sample_size < 2:
        raise ValueError("sample_size must be at least 2.")

    excluded = (
        set(identifier_columns)
        | {target_column}
        | set(categorical_columns)
        | CATEGORICAL_HINTS
    )
    columns = [
        column
        for column in df.select_dtypes(include=np.number).columns
        if column not in excluded and df[column].nunique(dropna=True) > 1
    ]

    output_columns = [
        "FeatureA",
        "FeatureB",
        "SpearmanCorrelation",
        "AbsoluteCorrelation",
        "ReviewRecommendation",
        "RowsUsed",
    ]
    if len(columns) < 2:
        return pd.DataFrame(columns=output_columns)

    sample = df[columns]
    if len(sample) > sample_size:
        sample = sample.sample(
            n=sample_size,
            random_state=random_state,
        )

    correlations = sample.replace([np.inf, -np.inf], np.nan).corr(
        method="spearman", min_periods=2
    )

    pairs = []
    for i, first in enumerate(correlations.columns):
        for second, value in correlations[first].iloc[i + 1 :].items():
            if pd.notna(value) and abs(float(value)) >= threshold:
                pairs.append(
                    {
                        "FeatureA": first,
                        "FeatureB": second,
                        "SpearmanCorrelation": float(value),
                        "AbsoluteCorrelation": abs(float(value)),
                        "ReviewRecommendation": (
                            "Review redundancy; do not automatically drop either feature."
                        ),
                        "RowsUsed": len(sample),
                    }
                )

    if not pairs:
        return pd.DataFrame(columns=output_columns)

    return (
        pd.DataFrame(pairs, columns=output_columns)
        .sort_values("AbsoluteCorrelation", ascending=False)
        .reset_index(drop=True)
    )


def rank_mutual_information(
    train_df: pd.DataFrame,
    target_column: str = "isFraud",
    identifier_columns: Sequence[str] = ("TransactionID",),
    sample_size: int = 50_000,
    max_categories: int = 500,
    random_state: int = 42,
) -> pd.DataFrame:
    """Rank feature-target MI using training data only.

    High-cardinality categorical features are marked as skipped instead of
    receiving unstable MI scores from very large contingency tables.
    Pass the chronological training split, not validation or test data.
    """
    if not isinstance(train_df, pd.DataFrame):
        raise TypeError("train_df must be a pandas DataFrame.")
    if target_column not in train_df.columns:
        raise ValueError(f"Missing required target column: {target_column}")
    if sample_size < 2 or max_categories < 2:
        raise ValueError("sample_size and max_categories must be at least 2.")

    data = train_df.loc[train_df[target_column].notna()]
    if data[target_column].nunique() < 2:
        raise ValueError(
            "Target must contain at least two classes for mutual information."
        )
    if len(data) > sample_size:
        data = data.sample(n=sample_size, random_state=random_state)

    y = data[target_column].to_numpy()
    candidates = [
        column
        for column in data.columns
        if column != target_column and column not in set(identifier_columns)
    ]

    matrices, discrete, accepted, statuses = [], [], [], {}

    for column in candidates:
        series = data[column]
        kind = _feature_type(str(column), series)
        unique_count = int(series.nunique(dropna=True))

        if not series.notna().any():
            statuses[column] = (
                kind,
                unique_count,
                "Skipped: all values missing in MI sample",
            )
            continue

        if unique_count <= 1:
            statuses[column] = (
                kind,
                unique_count,
                "Constant in MI sample; score set to 0",
            )
            accepted.append(column)
            matrices.append(np.zeros(len(data), dtype=float))
            discrete.append(kind != "numeric")
            continue

        if kind == "numeric":
            values = pd.to_numeric(series, errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            median = values.median()
            if pd.isna(median):
                statuses[column] = (
                    kind,
                    unique_count,
                    "Skipped: no finite numeric values in MI sample",
                )
                continue

            matrices.append(values.fillna(median).to_numpy(dtype=float))
            discrete.append(False)
            accepted.append(column)
            statuses[column] = (kind, unique_count, "Scored")
        else:
            codes, categories = pd.factorize(
                series.astype("string").fillna("__MI_MISSING__"),
                sort=True,
            )
            if len(categories) > max_categories:
                statuses[column] = (
                    kind,
                    unique_count,
                    (
                        f"Skipped: {len(categories)} categories exceeds "
                        f"max_categories={max_categories}"
                    ),
                )
                continue

            matrices.append(codes.astype(float))
            discrete.append(True)
            accepted.append(column)
            statuses[column] = (kind, unique_count, "Scored")

    scores = {}
    if matrices:
        values = mutual_info_classif(
            np.column_stack(matrices),
            y,
            discrete_features=np.asarray(discrete, dtype=bool),
            random_state=random_state,
        )
        scores = {name: float(score) for name, score in zip(accepted, values)}

    rows = []
    for column in candidates:
        kind, unique_count, status = statuses.get(
            column,
            (
                _feature_type(str(column), data[column]),
                int(data[column].nunique(dropna=True)),
                "Skipped",
            ),
        )
        score = scores.get(
            column,
            0.0 if "score set to 0" in status else np.nan,
        )
        rows.append(
            {
                "Feature": column,
                "Type": kind,
                "MutualInformation": score,
                "UniqueNonMissingInSample": unique_count,
                "SampleRows": len(data),
                "Status": status,
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(
            ["Status", "MutualInformation"],
            ascending=[True, False],
            na_position="last",
        )
        .reset_index(drop=True)
    )


def build_feature_catalogue(
    df: pd.DataFrame,
    target_column: str = "isFraud",
    identifier_columns: Sequence[str] = ("TransactionID",),
) -> pd.DataFrame:
    """Build a feature catalogue without making final keep/drop decisions."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    identifiers = set(identifier_columns)
    rows = []

    for column in df.columns:
        if column in identifiers:
            kind, source, transform, risk, used, notes = (
                "Identifier",
                "Raw",
                "Retain for traceability/joins; exclude from predictors",
                "High if used as predictor",
                "No — excluded",
                "Unique transaction key.",
            )
        elif column == target_column:
            kind, source, transform, risk, used, notes = (
                "Target",
                "Label",
                "Supervised target only",
                "Critical",
                "Target only",
                "Never include in feature matrix.",
            )
        else:
            source, transform, risk, notes = _metadata_for_feature(
                str(column), df[column]
            )
            kind = _feature_type(str(column), df[column])
            used = "Candidate — not finalized"

            if column == "TransactionDT":
                kind = "Numeric time"
                notes = (
                    "Elapsed seconds from unknown reference point; "
                    "not a calendar timestamp."
                )
            elif column == "TransactionAmt":
                kind = "Numeric"
                notes = (
                    "Original transaction amount retained; "
                    "transformations are separate candidates."
                )

        rows.append(
            {
                "Feature": str(column),
                "Type": kind,
                "Source": source,
                "Transformation": transform,
                "Leakage risk": risk,
                "Used?": used,
                "Notes": notes,
            }
        )

    return pd.DataFrame(rows)


def summarize_feature_stability(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    feature_columns: Sequence[str],
    target_column: str = "isFraud",
    identifier_columns: Sequence[str] = ("TransactionID",),
) -> pd.DataFrame:
    """Compare train/validation feature distributions without using labels."""
    rows = []
    identifiers = set(identifier_columns)

    for split_name, frame in (
        ("train", train_df),
        ("validation", validation_df),
    ):
        for column in feature_columns:
            if (
                column not in frame.columns
                or column == target_column
                or column in identifiers
            ):
                continue

            series = frame[column]
            row = {
                "Split": split_name,
                "Feature": column,
                "Rows": len(frame),
                "MissingRate": float(series.isna().mean()),
                "UniqueNonMissing": int(series.nunique(dropna=True)),
            }

            if (
                pd.api.types.is_numeric_dtype(series.dtype)
                and _feature_type(str(column), series) == "numeric"
            ):
                values = (
                    pd.to_numeric(series, errors="coerce")
                    .replace([np.inf, -np.inf], np.nan)
                    .dropna()
                )

                row.update(
                    {
                        "Mean": float(values.mean()) if len(values) else np.nan,
                        "Median": float(values.median()) if len(values) else np.nan,
                        "P90": (
                            float(values.quantile(0.90)) if len(values) else np.nan
                        ),
                        "DominantValueShare": np.nan,
                    }
                )
            else:
                values = series.dropna()
                row.update(
                    {
                        "Mean": np.nan,
                        "Median": np.nan,
                        "P90": np.nan,
                        "DominantValueShare": (
                            float(values.value_counts(normalize=True).iloc[0])
                            if len(values)
                            else np.nan
                        ),
                    }
                )

            rows.append(row)

    return pd.DataFrame(rows)
