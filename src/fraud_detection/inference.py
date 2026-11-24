"""Raw-transaction inference for the persisted IEEE-CIS fraud model.

The model artifact contains fitted preprocessing and the classifier. Phase 8
feature engineering runs here before the serialized pipeline is called.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import ConfigDict, Field, create_model

from data.feature_engineering import (
    add_amount_features,
    add_categorical_combinations,
    add_missingness_features,
    add_time_features,
)
from fraud_detection.persistence import load_model_artifacts

# The 40 columns added in Phase 8.
PHASE8_FEATURE_COLUMNS = [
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
    "card1_past_frequency",
    "P_emaildomain_past_frequency",
    "DeviceType_past_count",
    "DeviceType_past_frequency",
    "DeviceInfo_past_count",
    "DeviceInfo_past_frequency",
    "card1_addr1",
    "card1_email_domain",
    "card1_product",
    "device_product",
    *[
        f"{prefix}_{suffix}"
        for prefix in ("card1", "card1_addr1", "device", "email_domain")
        for suffix in (
            "prev_txn_count",
            "prev_avg_amount",
            "prev_max_amount",
            "seconds_since_prev",
            "prev_txn_count_24h",
        )
    ],
]

CATEGORY_COLUMNS = ("card1", "P_emaildomain", "DeviceType", "DeviceInfo")

INTEGER_CATEGORICAL_COLUMNS = {"card1"}

COMPOSITE_NUMERIC_COLUMNS = {"addr1"}

ENTITY_KEY_COLUMNS = {
    "card1": ("card1",),
    "card1_addr1": ("card1", "addr1"),
    "device": ("DeviceType", "DeviceInfo"),
    "email_domain": ("P_emaildomain",),
}

ENTITY_REQUIRED_COLUMNS = {
    "card1": ("card1",),
    "card1_addr1": ("card1", "addr1"),
    "device": ("DeviceInfo",),
    "email_domain": ("P_emaildomain",),
}

HISTORY_SOURCE_COLUMNS = (
    "TransactionDT",
    "TransactionAmt",
    "card1",
    "addr1",
    "P_emaildomain",
    "DeviceType",
    "DeviceInfo",
)

WINDOW_SECONDS = 86_400.0

RawScalar = str | int | float | bool | None


def _is_missing(value: Any) -> bool:
    if value is None:
        return True

    try:
        missing = pd.isna(value)
        return bool(missing) if np.isscalar(missing) else False
    except (TypeError, ValueError):
        return False


def _key_component(value: Any) -> tuple[str, str] | None:
    """Normalize numeric identifiers so integer and float forms match."""

    if _is_missing(value):
        return None

    if isinstance(value, (bool, np.bool_)):
        return ("bool", str(bool(value)))

    if isinstance(value, (int, np.integer)):
        return ("number", str(int(value)))

    if isinstance(value, (float, np.floating)):
        numeric = float(value)

        if not isfinite(numeric):
            return None

        if numeric.is_integer():
            return ("number", str(int(numeric)))

        return ("number", format(numeric, ".15g"))

    return ("text", str(value))


def build_transaction_payload_model(
    raw_feature_columns: list[str],
    numeric_columns: set[str],
):
    """Build a strict Pydantic v2 schema from the fitted feature contract."""

    fields: dict[str, tuple[Any, Any]] = {
        "TransactionID": (int, Field(..., ge=0)),
        "TransactionDT": (float, Field(..., ge=0, allow_inf_nan=False)),
    }

    for column in raw_feature_columns:
        if column in {"TransactionID", "TransactionDT"}:
            continue

        # card1 is an integer-valued categorical identifier.
        # Preserve its original integer representation for Phase 8 composites.
        if column in INTEGER_CATEGORICAL_COLUMNS:
            fields[column] = (
                int | None,
                None,
            )

        elif (
            column == "TransactionAmt"
            or column in numeric_columns
            or column in COMPOSITE_NUMERIC_COLUMNS
        ):
            fields[column] = (
                float | None,
                Field(default=None, allow_inf_nan=False),
            )

        else:
            fields[column] = (
                RawScalar,
                None,
            )

    return create_model(
        "RawTransactionPayload",
        __config__=ConfigDict(extra="forbid"),
        **fields,  # type: ignore
    )


@dataclass
class _EntityHistory:
    transaction_count: int = 0
    amount_sum: float = 0.0
    amount_count: int = 0
    amount_max: float | None = None
    last_timestamp: float | None = None
    recent_events: deque[tuple[float, int]] = field(default_factory=deque)
    recent_count: int = 0


class PastTransactionState:
    """In-memory, strictly past-only transaction history."""

    def __init__(self) -> None:

        self.previous_transaction_count = 0

        self.category_counts: dict[str, Counter] = {
            column: Counter() for column in CATEGORY_COLUMNS
        }

        self.entity_history: dict[str, dict[tuple, _EntityHistory]] = {
            prefix: {} for prefix in ENTITY_KEY_COLUMNS
        }

        self._pending_timestamp: float | None = None
        self._pending_rows: list[dict[str, Any]] = []
        self._last_committed_timestamp: float | None = None
        self._has_warm_started = False

    @property
    def latest_timestamp(self) -> float | None:

        if self._pending_timestamp is not None:
            return self._pending_timestamp

        return self._last_committed_timestamp

    def prepare(self, timestamp: float) -> None:
        """Commit only transactions at strictly earlier timestamps."""

        timestamp = float(timestamp)

        if not isfinite(timestamp) or timestamp < 0:
            raise ValueError("TransactionDT must be finite and non-negative.")

        if self._pending_timestamp is not None:
            if timestamp < self._pending_timestamp:
                raise ValueError(
                    "Out-of-order transaction: TransactionDT is earlier "
                    "than the current pending timestamp."
                )

            if timestamp > self._pending_timestamp:
                self._commit_pending()

        elif (
            self._last_committed_timestamp is not None
            and timestamp <= self._last_committed_timestamp
        ):
            raise ValueError(
                "TransactionDT must be later than the latest "
                "warm-started or committed timestamp."
            )

    def stage(self, row: dict[str, Any]) -> None:
        """Stage a successfully scored transaction."""

        timestamp = float(row["TransactionDT"])

        if self._pending_timestamp is None:
            if (
                self._last_committed_timestamp is not None
                and timestamp <= self._last_committed_timestamp
            ):
                raise ValueError(
                    "Cannot stage a transaction at or before committed history."
                )

            self._pending_timestamp = timestamp

        elif timestamp != self._pending_timestamp:
            raise ValueError("Call prepare() before staging a different timestamp.")

        self._pending_rows.append(row)

    @staticmethod
    def _entity_key(
        row: dict[str, Any],
        prefix: str,
    ) -> tuple | None:

        key_columns = ENTITY_KEY_COLUMNS[prefix]
        required_columns = ENTITY_REQUIRED_COLUMNS[prefix]

        if any(_is_missing(row.get(column)) for column in required_columns):
            return None

        return tuple(_key_component(row.get(column)) for column in key_columns)

    def _commit_pending(self) -> None:

        if self._pending_timestamp is None:
            return

        timestamp = self._pending_timestamp
        rows = self._pending_rows

        self.previous_transaction_count += len(rows)

        # Update categorical frequency counts.
        for row in rows:
            for column in CATEGORY_COLUMNS:
                key = _key_component(row.get(column))

                if key is not None:
                    self.category_counts[column][key] += 1

        # Aggregate entities at this timestamp as one event.
        for prefix in ENTITY_KEY_COLUMNS:
            grouped: dict[tuple, list[dict[str, Any]]] = defaultdict(list)

            for row in rows:
                key = self._entity_key(row, prefix)

                if key is not None:
                    grouped[key].append(row)

            for key, entity_rows in grouped.items():
                summary = self.entity_history[prefix].setdefault(
                    key,
                    _EntityHistory(),
                )

                amounts = [
                    float(row["TransactionAmt"])
                    for row in entity_rows
                    if not _is_missing(row.get("TransactionAmt"))
                ]

                summary.transaction_count += len(entity_rows)

                if amounts:
                    summary.amount_sum += sum(amounts)
                    summary.amount_count += len(amounts)

                    batch_max = max(amounts)

                    summary.amount_max = (
                        batch_max
                        if summary.amount_max is None
                        else max(summary.amount_max, batch_max)
                    )

                summary.last_timestamp = timestamp

                summary.recent_events.append((timestamp, len(entity_rows)))

                summary.recent_count += len(entity_rows)

        self._last_committed_timestamp = timestamp
        self._pending_timestamp = None
        self._pending_rows = []

    def features_for(
        self,
        row: dict[str, Any],
    ) -> dict[str, float]:
        """Calculate the past-only Phase 8 frequency and history features."""

        timestamp = float(row["TransactionDT"])
        features: dict[str, float] = {}

        # -------------------------------------------------
        # Past categorical frequencies
        # -------------------------------------------------

        for column in CATEGORY_COLUMNS:
            key = _key_component(row.get(column))

            if key is None:
                if column in {"DeviceType", "DeviceInfo"}:
                    features[f"{column}_past_count"] = np.nan

                features[f"{column}_past_frequency"] = np.nan
                continue

            count = int(self.category_counts[column].get(key, 0))

            frequency = (
                count / self.previous_transaction_count
                if self.previous_transaction_count
                else 0.0
            )

            if column in {"DeviceType", "DeviceInfo"}:
                features[f"{column}_past_count"] = float(count)

            features[f"{column}_past_frequency"] = float(frequency)

        # -------------------------------------------------
        # Historical behavioral features
        # -------------------------------------------------

        for prefix in ENTITY_KEY_COLUMNS:
            key = self._entity_key(row, prefix)

            output_names = [
                f"{prefix}_prev_txn_count",
                f"{prefix}_prev_avg_amount",
                f"{prefix}_prev_max_amount",
                f"{prefix}_seconds_since_prev",
                f"{prefix}_prev_txn_count_24h",
            ]

            if key is None:
                features.update({name: np.nan for name in output_names})

                continue

            summary = self.entity_history[prefix].get(key)

            if summary is None:
                features.update(
                    {
                        output_names[0]: 0.0,
                        output_names[1]: np.nan,
                        output_names[2]: np.nan,
                        output_names[3]: np.nan,
                        output_names[4]: 0.0,
                    }
                )

                continue

            # Use the inclusive interval [t - 86,400, t).
            while (
                summary.recent_events
                and summary.recent_events[0][0] < timestamp - WINDOW_SECONDS
            ):
                _, expired_count = summary.recent_events.popleft()
                summary.recent_count -= expired_count

            features[output_names[0]] = float(summary.transaction_count)

            features[output_names[1]] = (
                summary.amount_sum / summary.amount_count
                if summary.amount_count
                else np.nan
            )

            features[output_names[2]] = (
                summary.amount_max if summary.amount_max is not None else np.nan
            )

            features[output_names[3]] = (
                timestamp - summary.last_timestamp
                if summary.last_timestamp is not None
                else np.nan
            )

            features[output_names[4]] = float(summary.recent_count)

        return features

    def warm_start(self, history: pd.DataFrame) -> None:
        """Initialize state using existing past transactions.

        Accepts the raw merged dataset or Phase 8 development dataset.
        Only the seven history source columns are read. Fraud labels are
        never used.
        """

        if (
            self._has_warm_started
            or self.previous_transaction_count
            or self._pending_rows
        ):
            raise RuntimeError("History state has already been initialized or used.")

        missing = sorted(set(HISTORY_SOURCE_COLUMNS) - set(history.columns))

        if missing:
            raise ValueError(f"Warm-start data is missing columns: {missing}")

        selected = history.loc[:, list(HISTORY_SOURCE_COLUMNS)].copy()

        times = pd.to_numeric(
            selected["TransactionDT"],
            errors="coerce",
        )

        time_values = times.to_numpy(
            dtype="float64",
            na_value=np.nan,
        )

        if not np.isfinite(time_values).all() or (time_values < 0).any():
            raise ValueError(
                "Warm-start TransactionDT values must be finite and non-negative."
            )

        original_amounts = selected["TransactionAmt"]

        amounts = pd.to_numeric(
            original_amounts,
            errors="coerce",
        )

        invalid_amounts = original_amounts.notna() & amounts.isna()

        amount_values = amounts.to_numpy(
            dtype="float64",
            na_value=np.nan,
        )

        if invalid_amounts.any() or np.isinf(amount_values).any():
            raise ValueError("Warm-start TransactionAmt must be finite or missing.")

        selected["TransactionDT"] = time_values
        selected["TransactionAmt"] = amount_values

        selected = selected.sort_values(
            "TransactionDT",
            kind="mergesort",
        )

        # Leave the final history timestamp pending. Incoming transactions
        # sharing that timestamp must not see one another as prior events.
        for timestamp, group in selected.groupby(
            "TransactionDT",
            sort=True,
        ):
            if self._pending_timestamp is not None:
                self._commit_pending()

            self._pending_timestamp = float(timestamp)  # type: ignore
            self._pending_rows = group.to_dict(orient="records")  # type: ignore

        self._has_warm_started = True


class FraudInferenceEngine:
    """Validate raw JSON, rebuild Phase 8 features and score with Phase 22."""

    def __init__(
        self,
        artifacts_dir: str | Path = "artifacts",
    ) -> None:

        self.model, self.metadata, self.threshold_config = load_model_artifacts(
            artifacts_dir,
            verify_checksum=True,
        )

        self.model_version = str(self.metadata["model_version"])

        self.threshold = float(self.threshold_config["threshold"])

        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("Persisted threshold must be between 0 and 1.")

        self.feature_columns = list(self.metadata["features"])

        missing_phase8 = sorted(set(PHASE8_FEATURE_COLUMNS) - set(self.feature_columns))

        if missing_phase8:
            raise ValueError(
                f"Persisted schema is missing Phase 8 features: {missing_phase8}"
            )

        phase8_set = set(PHASE8_FEATURE_COLUMNS)

        self.raw_feature_columns = [
            column for column in self.feature_columns if column not in phase8_set
        ]

        if (
            "TransactionDT" not in self.raw_feature_columns
            or "TransactionAmt" not in self.raw_feature_columns
        ):
            raise ValueError(
                "Persisted schema must include TransactionDT and TransactionAmt."
            )

        preprocessor = self.model.named_steps.get("preprocessor")

        if preprocessor is None or not hasattr(preprocessor, "numeric_columns_"):
            raise ValueError(
                "Persisted model does not contain the expected fitted preprocessor."
            )

        fitted_schema = list(preprocessor.feature_names_in_)

        if fitted_schema != self.feature_columns:
            raise ValueError(
                "Metadata feature order does not match the fitted pipeline schema."
            )

        numeric_columns = set(preprocessor.numeric_columns_)

        self.payload_model = build_transaction_payload_model(
            self.raw_feature_columns,
            numeric_columns,
        )

        self.history = PastTransactionState()

        classes = np.asarray(self.model.classes_)

        positive_indices = np.flatnonzero(classes == 1)

        if len(positive_indices) != 1:
            raise ValueError(
                "Persisted model must expose exactly one positive class labelled 1."
            )

        self.positive_class_index = int(positive_indices[0])

    def warm_start(self, history: pd.DataFrame) -> None:
        """Seed history from earlier development transactions."""

        self.history.warm_start(history)

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Score one raw transaction and stage it for future history."""

        validated = self.payload_model.model_validate(payload)

        transaction_id = int(validated.TransactionID)

        raw_row = validated.model_dump(exclude={"TransactionID"})

        raw_df = pd.DataFrame(
            [raw_row],
            columns=self.raw_feature_columns,
        )

        timestamp = float(raw_row["TransactionDT"])

        # Commit only transactions at strictly earlier timestamps.
        self.history.prepare(timestamp)

        # Reuse existing stateless Phase 8 transformations.
        engineered = add_time_features(raw_df)
        engineered = add_amount_features(engineered)
        engineered = add_missingness_features(engineered)
        engineered = add_categorical_combinations(engineered)

        # Stateful past-only features.
        history_features = self.history.features_for(raw_row)

        for column, value in history_features.items():
            engineered[column] = value

        missing_features = sorted(set(self.feature_columns) - set(engineered.columns))

        if missing_features:
            raise ValueError(
                f"Inference feature generation missed columns: {missing_features}"
            )

        # The persisted model requires the original fitted column order.
        model_input = engineered.loc[:, self.feature_columns]

        probabilities = self.model.predict_proba(model_input)

        probability = float(probabilities[0, self.positive_class_index])

        if not isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise RuntimeError("The model returned an invalid fraud probability.")

        decision = "FLAG" if probability >= self.threshold else "PASS"

        # Only successfully scored transactions enter future history.
        self.history.stage(raw_row)

        return {
            "transaction_id": transaction_id,
            "fraud_probability": probability,
            "decision": decision,
            "model_version": self.model_version,
        }
