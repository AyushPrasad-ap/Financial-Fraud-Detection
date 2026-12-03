import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from data.feature_engineering import (
    add_frequency_features,
    add_historical_features,
)
from fraud_detection import inference
from fraud_detection.inference import (
    PHASE8_FEATURE_COLUMNS,
    FraudInferenceEngine,
    PastTransactionState,
    build_transaction_payload_model,
)


def make_row(
    timestamp,
    *,
    amount=10.0,
    card1=1001,
    addr1=10,
    email="mail.test",
    device_type="desktop",
    device_info="device-a",
):
    return {
        "TransactionDT": float(timestamp),
        "TransactionAmt": amount,
        "card1": card1,
        "addr1": addr1,
        "P_emaildomain": email,
        "DeviceType": device_type,
        "DeviceInfo": device_info,
    }


def test_history_state_matches_phase8_batch_functions():

    rows = [
        make_row(100, amount=10.0),
        make_row(100, amount=20.0),
        make_row(200, amount=30.0),
        make_row(86_500, amount=40.0, card1=2002),
        make_row(86_501, amount=None),  # type: ignore
    ]

    state = PastTransactionState()
    seen = []

    for current in rows:
        state.prepare(current["TransactionDT"])

        actual = state.features_for(current)

        batch = pd.DataFrame([*seen, current])

        expected = add_frequency_features(batch)
        expected = add_historical_features(expected)

        expected_row = expected.iloc[-1]

        for feature, value in actual.items():
            expected_value = expected_row[feature]

            if pd.isna(expected_value):
                assert pd.isna(value)
            else:
                assert value == pytest.approx(float(expected_value))

        state.stage(current)
        seen.append(current)


def test_same_timestamp_transactions_do_not_leak():

    state = PastTransactionState()

    first = make_row(100, card1=123)
    second = make_row(100, card1=123)
    later = make_row(101, card1=123)

    state.prepare(100)
    first_features = state.features_for(first)
    state.stage(first)

    state.prepare(100)
    second_features = state.features_for(second)
    state.stage(second)

    assert first_features["card1_prev_txn_count"] == 0
    assert second_features["card1_prev_txn_count"] == 0

    assert first_features["card1_past_frequency"] == 0
    assert second_features["card1_past_frequency"] == 0

    state.prepare(101)

    later_features = state.features_for(later)

    assert later_features["card1_prev_txn_count"] == 2
    assert later_features["card1_prev_avg_amount"] == pytest.approx(10)
    assert later_features["card1_prev_txn_count_24h"] == 2


def test_24_hour_window_includes_lower_boundary():

    state = PastTransactionState()

    first = make_row(100, card1=123)

    state.prepare(100)
    state.stage(first)

    current = make_row(86_500, card1=123)

    state.prepare(86_500)

    features = state.features_for(current)

    assert features["card1_prev_txn_count_24h"] == 1


def test_history_rejects_out_of_order_transactions():

    state = PastTransactionState()

    state.prepare(200)
    state.stage(make_row(200))

    with pytest.raises(ValueError, match="Out-of-order"):
        state.prepare(199)


def test_warm_start_preserves_same_timestamp_boundary():

    history = pd.DataFrame(
        [
            make_row(100, amount=10),
            make_row(200, amount=20),
        ]
    )

    # Target must not influence history.
    history["isFraud"] = [0, 1]

    state = PastTransactionState()
    state.warm_start(history)

    # The historical transaction at time 200 must not be
    # visible to another transaction at time 200.
    same_time = make_row(200, amount=40)

    state.prepare(200)

    same_time_features = state.features_for(same_time)

    assert same_time_features["card1_prev_txn_count"] == 1

    # At time 201, both historical timestamps are in the past.
    current = make_row(201, amount=30)

    state.prepare(201)

    features = state.features_for(current)

    assert features["card1_prev_txn_count"] == 2
    assert features["card1_prev_avg_amount"] == pytest.approx(15)
    assert features["card1_prev_max_amount"] == pytest.approx(20)


def test_pydantic_validation():

    payload_model = build_transaction_payload_model(
        [
            "TransactionDT",
            "TransactionAmt",
            "card1",
            "ProductCD",
        ],
        {
            "TransactionDT",
            "TransactionAmt",
        },
    )

    valid = payload_model.model_validate(
        {
            "TransactionID": 10,
            "TransactionDT": 123,
            "TransactionAmt": 12.5,
            "card1": 123,
            "ProductCD": "W",
        }
    )

    assert isinstance(valid.card1, int)

    assert valid.TransactionID == 10

    with pytest.raises(ValidationError):
        payload_model.model_validate(
            {
                "TransactionID": 10,
                "TransactionDT": -1,
            }
        )

    with pytest.raises(ValidationError):
        payload_model.model_validate(
            {
                "TransactionID": 10,
                "TransactionDT": 123,
                "unexpected": "invalid",
            }
        )

    float_card1 = payload_model.model_validate(
        {
            "TransactionID": 11,
            "TransactionDT": 124,
            "TransactionAmt": 12.5,
            "card1": 123.0,
            "ProductCD": "W",
        }
    )

    assert float_card1.card1 == 123
    assert isinstance(float_card1.card1, int)


# Explicitly test invalid numerical inputs
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("TransactionDT", np.inf),
        ("TransactionAmt", np.nan),
        ("TransactionAmt", "not-a-number"),
    ],
)
def test_pydantic_rejects_invalid_numeric_values(field, value):

    payload_model = build_transaction_payload_model(
        ["TransactionDT", "TransactionAmt"],
        {"TransactionDT", "TransactionAmt"},
    )

    payload = {
        "TransactionID": 10,
        "TransactionDT": 123,
        "TransactionAmt": 12.5,
    }

    payload[field] = value

    with pytest.raises(ValidationError):
        payload_model.model_validate(payload)


class FakePreprocessor:
    def __init__(self, feature_columns, numeric_columns):
        self.feature_names_in_ = np.asarray(
            feature_columns,
            dtype=object,
        )
        self.numeric_columns_ = numeric_columns


class FakeModel:
    def __init__(
        self,
        feature_columns,
        numeric_columns,
        probability=0.8,
    ):
        self.named_steps = {
            "preprocessor": FakePreprocessor(
                feature_columns,
                numeric_columns,
            )
        }

        self.classes_ = np.asarray([0, 1])
        self.probability = probability
        self.last_input = None

    def predict_proba(self, frame):

        self.last_input = frame.copy()

        return np.asarray(
            [
                [
                    1 - self.probability,
                    self.probability,
                ]
            ]
        )


@pytest.mark.parametrize(
    ("probability", "expected_decision"),
    [
        (0.209999, "PASS"),
        (0.21, "FLAG"),
        (0.210001, "FLAG"),
    ],
)
def test_inference_engine_end_to_end(
    monkeypatch,
    probability,
    expected_decision,
):

    raw_columns = list(inference.HISTORY_SOURCE_COLUMNS) + ["ProductCD", "C1"]

    feature_columns = raw_columns + PHASE8_FEATURE_COLUMNS

    fake_model = FakeModel(
        feature_columns,
        {
            "TransactionDT",
            "TransactionAmt",
            "C1",
        },
        probability=probability,
    )

    metadata = {
        "model_version": "1.0.0",
        "features": feature_columns,
    }

    threshold = {
        "model_version": "1.0.0",
        "threshold": 0.21,
    }

    monkeypatch.setattr(
        inference,
        "load_model_artifacts",
        lambda *args, **kwargs: (
            fake_model,
            metadata,
            threshold,
        ),
    )

    engine = FraudInferenceEngine("unused")

    result = engine.predict(
        {
            "TransactionID": 123,
            "TransactionDT": 1000,
            "TransactionAmt": 25,
            "card1": 1001,
            "addr1": 10,
            "P_emaildomain": "mail.test",
            "DeviceType": "desktop",
            "DeviceInfo": "device-a",
            "ProductCD": "W",
            "C1": 2,
        }
    )

    assert fake_model.last_input["card1_addr1"].iloc[0] == "1001::10.0"  # type: ignore

    assert fake_model.last_input["card1_email_domain"].iloc[0] == "1001::mail.test"  # type: ignore

    assert fake_model.last_input["card1_product"].iloc[0] == "1001::W"  # type: ignore

    assert result["transaction_id"] == 123
    assert result["fraud_probability"] == pytest.approx(probability)
    assert result["decision"] == expected_decision
    assert result["model_version"] == "1.0.0"

    assert list(fake_model.last_input.columns) == feature_columns  # type: ignore
    assert len(engine.history._pending_rows) == 1


def test_inference_accepts_missing_optional_features(monkeypatch):

    raw_columns = list(inference.HISTORY_SOURCE_COLUMNS) + ["ProductCD", "C1"]

    feature_columns = raw_columns + PHASE8_FEATURE_COLUMNS

    fake_model = FakeModel(
        feature_columns,
        {"TransactionDT", "TransactionAmt", "C1"},
        probability=0.1,
    )

    metadata = {
        "model_version": "1.0.0",
        "features": feature_columns,
    }

    threshold = {
        "model_version": "1.0.0",
        "threshold": 0.21,
    }

    monkeypatch.setattr(
        inference,
        "load_model_artifacts",
        lambda *args, **kwargs: (
            fake_model,
            metadata,
            threshold,
        ),
    )

    engine = FraudInferenceEngine("unused")

    # Only mandatory transaction fields are supplied.
    result = engine.predict(
        {
            "TransactionID": 124,
            "TransactionDT": 1000,
        }
    )

    assert result["transaction_id"] == 124
    assert result["decision"] == "PASS"

    # Optional inputs should be represented as missing.
    assert pd.isna(
        fake_model.last_input["TransactionAmt"].iloc[0]  # type: ignore
    )

    assert (
        fake_model.last_input["card1_addr1"].iloc[0]  # type: ignore
        == "<MISSING>::<MISSING>"
    )

    assert len(engine.history._pending_rows) == 1


def test_failed_prediction_does_not_update_history(monkeypatch):

    raw_columns = list(inference.HISTORY_SOURCE_COLUMNS) + ["ProductCD"]

    feature_columns = raw_columns + PHASE8_FEATURE_COLUMNS

    fake_model = FakeModel(
        feature_columns,
        {"TransactionDT", "TransactionAmt"},
    )

    fake_model.predict_proba = lambda frame: np.asarray([[np.nan, np.nan]])

    metadata = {
        "model_version": "1.0.0",
        "features": feature_columns,
    }

    threshold = {
        "model_version": "1.0.0",
        "threshold": 0.21,
    }

    monkeypatch.setattr(
        inference,
        "load_model_artifacts",
        lambda *args, **kwargs: (
            fake_model,
            metadata,
            threshold,
        ),
    )

    engine = FraudInferenceEngine("unused")

    with pytest.raises(RuntimeError, match="invalid fraud probability"):
        engine.predict(
            {
                "TransactionID": 1,
                "TransactionDT": 100,
                "TransactionAmt": 10,
                "card1": 123,
                "addr1": 10,
                "P_emaildomain": "mail.test",
                "DeviceType": "desktop",
                "DeviceInfo": "device-a",
                "ProductCD": "W",
            }
        )

    assert engine.history._pending_rows == []
