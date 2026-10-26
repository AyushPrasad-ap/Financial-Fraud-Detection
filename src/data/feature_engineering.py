"""Leakage-conscious feature engineering utilities for fraud detection."""

import numpy as np
import pandas as pd

SECONDS_PER_DAY = 86_400
SECONDS_PER_HOUR = 3_600
TIME_BUCKET_LABELS = ["00-05", "06-11", "12-17", "18-23"]
AMOUNT_BUCKET_LABELS = [
    "negative",
    "<10",
    "10-<50",
    "50-<100",
    "100-<500",
    "500-<1000",
    "1000+",
    "missing",
]


def add_time_features(
    df: pd.DataFrame,
    timestamp_column: str = "TransactionDT",
) -> pd.DataFrame:
    """Return a copy of ``df`` with elapsed-day/hour and six-hour bucket features.

    ``TransactionDT`` is treated as elapsed seconds, not a real calendar timestamp.
    No target values or fitted statistics are used.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if timestamp_column not in df.columns:
        raise ValueError(f"Missing required timestamp column: {timestamp_column}")

    timestamps = pd.to_numeric(df[timestamp_column], errors="coerce")
    values = timestamps.to_numpy(dtype="float64", na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError(f"{timestamp_column} must contain only finite numeric values.")
    if (values < 0).any():
        raise ValueError(f"{timestamp_column} must not contain negative values.")

    result = df.copy()
    elapsed_seconds = timestamps.astype("int64")
    elapsed_day = elapsed_seconds // SECONDS_PER_DAY
    elapsed_hour = (elapsed_seconds % SECONDS_PER_DAY) // SECONDS_PER_HOUR
    bucket_index = (elapsed_hour // 6).astype("int64")

    result["elapsed_day"] = elapsed_day.astype("int64")
    result["elapsed_hour"] = elapsed_hour.astype("int64")
    result["time_bucket"] = pd.Categorical.from_codes(
        bucket_index.to_numpy(),
        categories=TIME_BUCKET_LABELS,  # type: ignore
        ordered=True,
    )
    return result


def add_amount_features(
    df: pd.DataFrame,
    amount_column: str = "TransactionAmt",
) -> pd.DataFrame:
    """Return a copy with amount-derived features, preserving missing/negative cases.

    Adds:
      * ``log_transaction_amount``: log1p for finite, non-negative amounts; otherwise NaN.
      * ``amount_decimal_part``: absolute fractional component rounded to 3 decimals.
      * ``amount_bucket``: EDA-informed fixed bins with explicit negative/missing labels.

    Amount bins are fixed (not learned from the full dataset), so this function does
    not estimate split-dependent cut points. No target or historical values are used.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
        ValueError: If the amount column is missing, contains non-numeric text, or
            contains infinite values. Missing values are preserved as missing features.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if amount_column not in df.columns:
        raise ValueError(f"Missing required amount column: {amount_column}")

    original_amounts = df[amount_column]
    amounts = pd.to_numeric(original_amounts, errors="coerce")
    nonnumeric_mask = original_amounts.notna() & amounts.isna()
    if nonnumeric_mask.any():
        raise ValueError(
            f"{amount_column} must contain numeric values or missing values."
        )

    values = amounts.to_numpy(dtype="float64", na_value=np.nan)
    finite_mask = np.isfinite(values)
    missing_mask = np.isnan(values)
    if ((~finite_mask) & (~missing_mask)).any():
        raise ValueError(f"{amount_column} must not contain infinite values.")

    # Do not manufacture valid logarithms from negative amounts. Retain them in the
    # data and let the bucket feature identify them explicitly.
    log_amount = np.full(values.shape, np.nan, dtype="float64")
    valid_for_log = finite_mask & (values >= 0)
    log_amount[valid_for_log] = np.log1p(values[valid_for_log])

    # Use the absolute fractional component so the feature is well-defined for
    # negative amounts too; round first to suppress floating-point representation noise.
    amount_decimal_part = np.full(values.shape, np.nan, dtype="float64")
    valid_for_decimal = finite_mask
    rounded_magnitude = np.round(np.abs(values[valid_for_decimal]), 3)
    amount_decimal_part[valid_for_decimal] = np.round(
        rounded_magnitude - np.floor(rounded_magnitude), 3
    )

    bucket_values = np.full(values.shape, "missing", dtype=object)
    bucket_values[finite_mask & (values < 0)] = "negative"
    nonnegative_mask = finite_mask & (values >= 0)
    bins = [0, 10, 50, 100, 500, 1_000, np.inf]
    nonnegative_buckets = pd.cut(
        values[nonnegative_mask],
        bins=bins,
        labels=AMOUNT_BUCKET_LABELS[1:7],
        right=False,
        include_lowest=True,
    )
    bucket_values[nonnegative_mask] = np.asarray(
        nonnegative_buckets.astype(object), dtype=object
    )

    result = df.copy()
    result["log_transaction_amount"] = pd.Series(
        log_amount, index=df.index, dtype="float64"
    )
    result["amount_decimal_part"] = pd.Series(
        amount_decimal_part, index=df.index, dtype="float64"
    )
    result["amount_bucket"] = pd.Categorical(
        bucket_values, categories=AMOUNT_BUCKET_LABELS, ordered=True
    )
    return result


def add_missingness_features(
    df: pd.DataFrame,
    target_column: str = "isFraud",
    transaction_id_column: str = "TransactionID",
    timestamp_column: str = "TransactionDT",
) -> pd.DataFrame:
    """Return a copy with row-level missingness indicators and counts.

    Adds:
      - num_missing_features
      - identity_available
      - num_missing_identity_features
      - num_missing_card_features

    The generic missing count excludes identifiers, the target, the timestamp,
    and Phase 8.1/8.2 derived features. Identity counts use available id_* fields;
    card counts use available card1 through card6 fields.

    No target values or learned statistics are used. Input rows and values
    are preserved; missingness is measured, not imputed.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    # Exclude metadata, existing missingness outputs, and prior derived features
    # so they do not inflate the raw-predictor missing count.
    derived_columns = {
        "elapsed_day",
        "elapsed_hour",
        "time_bucket",
        "log_transaction_amount",
        "amount_decimal_part",
        "amount_bucket",
        "num_missing_features",
        "identity_available",
        "num_missing_identity_features",
        "num_missing_card_features",
    }

    excluded_columns = derived_columns | {
        transaction_id_column,
        timestamp_column,
        target_column,
    }

    # Use raw predictor columns only for the overall missing-value count.
    source_feature_columns = [
        column for column in df.columns if column not in excluded_columns
    ]

    # The identity-specific features are based on available id_* columns.
    identity_columns = [
        column for column in df.columns if str(column).startswith("id_")
    ]

    # Count only the card fields that actually exist in the input DataFrame.
    card_columns = [
        f"card{number}" for number in range(1, 7) if f"card{number}" in df.columns
    ]

    result = df.copy()

    # 1. Overall missingness across raw predictor columns.
    if source_feature_columns:
        result["num_missing_features"] = (
            df[source_feature_columns].isna().sum(axis=1).astype("int64")
        )
    else:
        result["num_missing_features"] = pd.Series(0, index=df.index, dtype="int64")

    # 2. Identity availability and 3. missing identity field count.
    if identity_columns:
        result["identity_available"] = (
            df[identity_columns].notna().any(axis=1).astype("int64")
        )

        result["num_missing_identity_features"] = (
            df[identity_columns].isna().sum(axis=1).astype("int64")
        )
    else:
        # Handle datasets or test samples without any id_* columns.
        result["identity_available"] = pd.Series(0, index=df.index, dtype="int64")
        result["num_missing_identity_features"] = pd.Series(
            0, index=df.index, dtype="int64"
        )

    # 4. Missing card field count.
    if card_columns:
        result["num_missing_card_features"] = (
            df[card_columns].isna().sum(axis=1).astype("int64")
        )
    else:
        result["num_missing_card_features"] = pd.Series(
            0, index=df.index, dtype="int64"
        )

    return result


def add_frequency_features(
    df: pd.DataFrame,
    timestamp_column: str = "TransactionDT",
) -> pd.DataFrame:
    """Add leakage-safe, strictly past-only categorical frequency features.

    Frequency is calculated as:

        previous occurrences of the category
        -------------------------------------
        all transactions at earlier timestamps

    Supported source columns:
      - card1: past frequency
      - P_emaildomain: past frequency
      - DeviceType: past count and frequency
      - DeviceInfo: past count and frequency

    Rows with missing category values receive NaN for that category's
    frequency features. An observed category with no past occurrences
    receives zero. Transactions at the same timestamp cannot see one another.

    The function does not use the target column and does not modify the
    input DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if timestamp_column not in df.columns:
        raise ValueError(f"Missing required timestamp column: {timestamp_column}")

    numeric_times = pd.to_numeric(
        df[timestamp_column],
        errors="coerce",
    )
    times = numeric_times.to_numpy(
        dtype="float64",
        na_value=np.nan,
    )

    if not np.isfinite(times).all():
        raise ValueError(f"{timestamp_column} must contain finite numeric values.")

    if (times < 0).any():
        raise ValueError(f"{timestamp_column} must not contain negative values.")

    result = df.copy()

    # Total number of transactions at each timestamp.
    # The denominator for a timestamp excludes that timestamp itself.
    timestamp_counts = pd.Series(times).value_counts(sort=False).sort_index()

    prior_total_by_time = timestamp_counts.cumsum().shift(1).fillna(0).astype("int64")

    feature_specs = [
        ("card1", False),
        ("P_emaildomain", False),
        ("DeviceType", True),
        ("DeviceInfo", True),
    ]

    row_positions = np.arange(len(df), dtype=np.int64)

    for source_column, include_count in feature_specs:
        # Do not create features for source columns that are unavailable.
        if source_column not in df.columns:
            continue

        count_feature = f"{source_column}_past_count"
        frequency_feature = f"{source_column}_past_frequency"

        valid = pd.DataFrame(
            {
                "_row_position": row_positions,
                "_time": times,
                "_category": df[source_column].to_numpy(dtype=object),
            }
        )

        # Missing category values are not treated as a shared entity.
        valid = valid.loc[valid["_category"].notna()].copy()

        if valid.empty:
            if include_count:
                result[count_feature] = np.nan
            result[frequency_feature] = np.nan
            continue

        # Collapse each category's transactions at the same timestamp
        # into one event. This prevents same-time leakage.
        events = (
            valid.groupby(
                ["_category", "_time"],
                sort=False,
                dropna=True,
            )
            .size()
            .rename("_event_count")
            .reset_index()
        )

        # Process each category chronologically.
        events = events.sort_values(
            "_time",
            kind="mergesort",
        ).reset_index(drop=True)

        # Cumulative count minus current event count gives the number
        # of occurrences strictly before the current timestamp.
        events["_prior_count"] = (
            events.groupby(
                "_category",
                sort=False,
            )["_event_count"].cumsum()
            - events["_event_count"]
        )

        # Join the timestamp-level historical count back to individual
        # transactions, preserving the original row order.
        matched = valid.merge(
            events[["_category", "_time", "_prior_count"]],
            on=["_category", "_time"],
            how="left",
            validate="many_to_one",
            sort=False,
        ).sort_values(
            "_row_position",
            kind="mergesort",
        )

        positions = matched["_row_position"].to_numpy(dtype=np.int64)
        prior_counts = matched["_prior_count"].to_numpy(dtype=np.int64)
        prior_totals = (
            matched["_time"].map(prior_total_by_time).to_numpy(dtype=np.int64)
        )

        if include_count:
            count_values = np.full(
                len(df),
                np.nan,
                dtype="float64",
            )
            count_values[positions] = prior_counts.astype("float64")
            result[count_feature] = count_values

        # For the first timestamp, no transactions exist in the past.
        # Therefore, a known category receives a frequency of zero.
        frequency_values = np.divide(
            prior_counts.astype("float64"),
            prior_totals,
            out=np.zeros(len(prior_counts), dtype="float64"),
            where=prior_totals > 0,
        )

        frequency_output = np.full(
            len(df),
            np.nan,
            dtype="float64",
        )
        frequency_output[positions] = frequency_values

        result[frequency_feature] = frequency_output

    return result


def add_categorical_combinations(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Add the four selected categorical combinations for Phase 8.5.

    Generated columns, when their source columns are available:
      - card1_addr1: card1 + addr1
      - card1_email_domain: card1 + P_emaildomain
      - card1_product: card1 + ProductCD
      - device_product: DeviceType + DeviceInfo + ProductCD

    Missing components are represented explicitly by "<MISSING>".

    These features remain categorical candidates for Phase 9.
    This function does not encode them into numeric values.

    The function does not use target values or fit statistics.
    It preserves the original DataFrame and row order. A composite
    is skipped if any of its required source columns is unavailable.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    composite_specs = {
        "card1_addr1": ("card1", "addr1"),
        "card1_email_domain": ("card1", "P_emaildomain"),
        "card1_product": ("card1", "ProductCD"),
        "device_product": (
            "DeviceType",
            "DeviceInfo",
            "ProductCD",
        ),
    }

    missing_component_label = "<MISSING>"
    result = df.copy()

    for output_column, source_columns in composite_specs.items():
        # Create a composite only when every required source exists.
        if not all(column in df.columns for column in source_columns):
            continue

        # Convert each component to text and represent missing values
        # explicitly. NumPy arrays avoid index-alignment issues when
        # the input DataFrame has duplicate index labels.
        component_arrays = [
            (
                df[column]
                .astype("string")
                .fillna(missing_component_label)
                .to_numpy(dtype=str)
            )
            for column in source_columns
        ]

        # Combine the components in a fixed order.
        combined_values = component_arrays[0]

        for component_values in component_arrays[1:]:
            combined_values = np.char.add(
                np.char.add(combined_values, "::"),
                component_values,
            )

        result[output_column] = combined_values.astype(object)

    return result


def add_historical_features(
    df: pd.DataFrame,
    timestamp_column: str = "TransactionDT",
    amount_column: str = "TransactionAmt",
) -> pd.DataFrame:
    """Add strictly past-only behavioral history features.

    Entity proxies:
      - card1
      - card1 + addr1
      - DeviceType + DeviceInfo
      - P_emaildomain

    For each available proxy, add:
      - *_prev_txn_count
      - *_prev_avg_amount
      - *_prev_max_amount
      - *_seconds_since_prev
      - *_prev_txn_count_24h

    Transactions at equal timestamps are processed as one batch.
    No target information is used. Input rows and index are preserved.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if timestamp_column not in df.columns:
        raise ValueError(f"Missing required timestamp column: {timestamp_column}")
    if amount_column not in df.columns:
        raise ValueError(f"Missing required amount column: {amount_column}")

    # Validate elapsed-time values.
    timestamp_numeric = pd.to_numeric(df[timestamp_column], errors="coerce")
    times = timestamp_numeric.to_numpy(dtype="float64", na_value=np.nan)

    if not np.isfinite(times).all():
        raise ValueError(f"{timestamp_column} must contain finite numeric values.")
    if (times < 0).any():
        raise ValueError(f"{timestamp_column} must not contain negative values.")

    # Validate amounts. Missing amounts are allowed; invalid text and
    # infinite values are not silently converted into usable amounts.
    original_amounts = df[amount_column]
    amount_numeric = pd.to_numeric(original_amounts, errors="coerce")
    invalid_amount_text = original_amounts.notna() & amount_numeric.isna()
    if invalid_amount_text.any():
        raise ValueError(
            f"{amount_column} must contain numeric values or missing values."
        )

    amounts = amount_numeric.to_numpy(dtype="float64", na_value=np.nan)
    if np.isinf(amounts).any():
        raise ValueError(
            f"{amount_column} must contain finite values or missing values."
        )

    result = df.copy()

    # Proxy name, key columns, and columns that must be observed.
    # DeviceType may be missing, but DeviceInfo must be available.
    specs = [
        ("card1", ("card1",), ("card1",)),
        (
            "card1_addr1",
            ("card1", "addr1"),
            ("card1", "addr1"),
        ),
        (
            "device",
            ("DeviceType", "DeviceInfo"),
            ("DeviceInfo",),
        ),
        (
            "email_domain",
            ("P_emaildomain",),
            ("P_emaildomain",),
        ),
    ]

    window_seconds = 86_400

    suffixes = (
        "prev_txn_count",
        "prev_avg_amount",
        "prev_max_amount",
        "seconds_since_prev",
        "prev_txn_count_24h",
    )

    # An object sentinel distinguishes a missing key component from
    # any literal string in the source data.
    missing_entity_component = object()

    for prefix, key_columns, required_observed_columns in specs:
        # Skip a proxy when its required source columns are unavailable.
        if not all(column in df.columns for column in key_columns):
            continue

        output_columns = [f"{prefix}_{suffix}" for suffix in suffixes]

        valid_mask = df[list(required_observed_columns)].notna().all(axis=1).to_numpy()
        row_positions = np.flatnonzero(valid_mask)

        # Keep a predictable schema if source columns exist but all
        # entity keys are missing in this input.
        if len(row_positions) == 0:
            for column in output_columns:
                result[column] = np.full(len(df), np.nan, dtype="float64")
            continue

        # Build collision-safe keys. This also allows missing DeviceType
        # to be part of a valid (DeviceType, DeviceInfo) entity.
        key_frame = df.iloc[row_positions][list(key_columns)].astype(object).copy()

        for key_column in key_columns:
            values = key_frame[key_column].to_numpy(
                dtype=object,
                copy=True,
            )
            values[pd.isna(values)] = missing_entity_component
            key_frame[key_column] = values

        entity_codes = pd.factorize(
            pd.MultiIndex.from_frame(key_frame),
            sort=False,
        )[0].astype(np.int64, copy=False)

        rows = pd.DataFrame(
            {
                "_row_position": row_positions,
                "entity_id": entity_codes,
                "time": times[row_positions],
                "amount": amounts[row_positions],
            }
        )

        # Collapse each entity's transactions at the same timestamp
        # into one event, preventing same-timestamp leakage.
        events = (
            rows.groupby(
                ["entity_id", "time"],
                as_index=False,
                sort=True,
            )
            .agg(
                event_count=("_row_position", "size"),
                amount_sum=("amount", "sum"),
                amount_count=("amount", "count"),
                amount_max=("amount", "max"),
            )
            .sort_values(
                ["entity_id", "time"],
                kind="mergesort",
            )
            .reset_index(drop=True)
        )

        grouped = events.groupby("entity_id", sort=False)

        # 1. Number of transactions at strictly earlier timestamps.
        events["prev_txn_count"] = (
            grouped["event_count"].cumsum() - events["event_count"]
        ).astype("float64")

        # 2. Average amount over previous transactions with valid amounts.
        events["_prior_amount_sum"] = (
            events.groupby("entity_id", sort=False)["amount_sum"].cumsum()
            - events["amount_sum"]
        )
        events["_prior_amount_count"] = (
            events.groupby("entity_id", sort=False)["amount_count"].cumsum()
            - events["amount_count"]
        )

        events["prev_avg_amount"] = events["_prior_amount_sum"].div(
            events["_prior_amount_count"].where(events["_prior_amount_count"] > 0)
        )

        # 3. Maximum valid previous amount.
        # Shift by one event so current-timestamp amounts are excluded.
        running_max = events.groupby("entity_id", sort=False)["amount_max"].cummax()
        running_max = running_max.groupby(events["entity_id"], sort=False).ffill()

        events["prev_max_amount"] = running_max.groupby(
            events["entity_id"], sort=False
        ).shift(1)

        # 4. Seconds since the previous distinct entity timestamp.
        previous_time = events.groupby("entity_id", sort=False)["time"].shift(1)
        events["seconds_since_prev"] = events["time"] - previous_time

        # 5. Prior transaction count in [t - 86400, t).
        # searchsorted includes the left boundary but excludes the
        # current timestamp batch.
        window_counts = np.zeros(len(events), dtype=np.int64)
        event_times = events["time"].to_numpy(dtype="float64")
        event_counts = events["event_count"].to_numpy(dtype=np.int64)

        for positions in events.groupby("entity_id", sort=False).indices.values():
            entity_times = event_times[positions]
            entity_counts = event_counts[positions]

            prefix_counts = np.concatenate(
                (
                    np.array([0], dtype=np.int64),
                    np.cumsum(entity_counts, dtype=np.int64),
                )
            )

            left_positions = np.searchsorted(
                entity_times,
                entity_times - window_seconds,
                side="left",
            )

            current_positions = np.arange(len(positions), dtype=np.int64)

            window_counts[positions] = (
                prefix_counts[current_positions] - prefix_counts[left_positions]
            )

        events["prev_txn_count_24h"] = window_counts.astype("float64")

        # Attach event-level features to every original row in the batch.
        event_feature_columns = ["entity_id", "time", *suffixes]

        matched = rows.merge(
            events[event_feature_columns],
            on=["entity_id", "time"],
            how="left",
            validate="many_to_one",
            sort=False,
        ).sort_values(
            "_row_position",
            kind="mergesort",
        )

        matched_positions = matched["_row_position"].to_numpy(dtype=np.int64)

        # Assign by position rather than index label so duplicate
        # DataFrame indices are preserved correctly.
        for suffix in suffixes:
            values = np.full(len(df), np.nan, dtype="float64")
            values[matched_positions] = matched[suffix].to_numpy(dtype="float64")

            result[f"{prefix}_{suffix}"] = values

    return result
