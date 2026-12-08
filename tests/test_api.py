from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field

from app.main import create_app


class FakeTransactionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    TransactionID: int = Field(ge=0)
    TransactionDT: float = Field(
        ge=0,
        allow_inf_nan=False,
    )


class FakeInferenceEngine:
    model_version = "1.0.0"
    threshold = 0.21
    history_mode = "development_warm_start"

    metadata = {  # noqa: RUF012
        "model_name": "HistGradientBoosting",
        "model_version": "1.0.0",
        "training_completed_at_utc": ("2026-11-19T13:42:08.569347+00:00"),
        "dataset_version": "ieee-cis-engineered-v1-test",
    }

    def __init__(self) -> None:
        self.last_timestamp: float | None = None
        self.predicted_payloads: list[dict[str, Any]] = []

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:

        validated = FakeTransactionPayload.model_validate(payload)

        timestamp = float(validated.TransactionDT)

        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            raise ValueError("Out-of-order transaction.")

        self.last_timestamp = timestamp

        self.predicted_payloads.append(payload)

        probability = 0.8

        return {
            "transaction_id": validated.TransactionID,
            "fraud_probability": probability,
            "decision": ("FLAG" if probability >= self.threshold else "PASS"),
            "model_version": self.model_version,
        }


@pytest.fixture
def fake_engine() -> FakeInferenceEngine:
    return FakeInferenceEngine()


@pytest.fixture
def client(fake_engine: FakeInferenceEngine):

    application = create_app(engine_loader=lambda: fake_engine)

    with TestClient(application) as test_client:
        yield test_client


# ---------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------


def test_health_endpoint(client: TestClient):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {"status": "healthy"}


# ---------------------------------------------------------
# Prediction endpoint
# ---------------------------------------------------------


def test_predict_endpoint_returns_expected_response(
    client: TestClient,
):

    response = client.post(
        "/predict",
        json={
            "TransactionID": 123456,
            "TransactionDT": 1000,
        },
    )

    assert response.status_code == 200

    assert response.json() == {
        "transaction_id": 123456,
        "fraud_probability": 0.8,
        "decision": "FLAG",
        "model_version": "1.0.0",
    }


def test_predict_rejects_empty_payload(client: TestClient):

    response = client.post(
        "/predict",
        json={},
    )

    assert response.status_code == 422
    assert response.json()["detail"]


def test_predict_rejects_wrong_datatype(client: TestClient):

    response = client.post(
        "/predict",
        json={
            "TransactionID": 123456,
            "TransactionDT": "not-a-number",
        },
    )

    assert response.status_code == 422


def test_predict_rejects_invalid_numeric_value(client: TestClient):

    response = client.post(
        "/predict",
        json={
            "TransactionID": 123456,
            "TransactionDT": -1,
        },
    )

    assert response.status_code == 422


def test_predict_rejects_unknown_fields(client: TestClient):

    response = client.post(
        "/predict",
        json={
            "TransactionID": 123456,
            "TransactionDT": 1000,
            "unexpected_field": "invalid",
        },
    )

    assert response.status_code == 422


def test_predict_rejects_non_object_json(client: TestClient):

    response = client.post(
        "/predict",
        json=[1, 2, 3],
    )

    assert response.status_code == 422


def test_predict_returns_conflict_for_out_of_order_timestamp(
    client: TestClient,
):

    first = client.post(
        "/predict",
        json={
            "TransactionID": 1,
            "TransactionDT": 1000,
        },
    )

    second = client.post(
        "/predict",
        json={
            "TransactionID": 2,
            "TransactionDT": 999,
        },
    )

    assert first.status_code == 200
    assert second.status_code == 409

    assert "chronological order" in second.json()["detail"]


# ---------------------------------------------------------
# Model information endpoint
# ---------------------------------------------------------


def test_model_info_endpoint(client: TestClient):

    response = client.get("/model-info")

    assert response.status_code == 200

    assert response.json() == {
        "model_version": "1.0.0",
        "training_date": "2026-11-19",
        "feature_schema_version": "ieee-cis-engineered-v1-test",
        "history_mode": "development_warm_start",
    }


# ---------------------------------------------------------
# Automatic API documentation
# ---------------------------------------------------------


def test_openapi_docs_are_available(client: TestClient):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "/health" in paths
    assert "/predict" in paths
    assert "/model-info" in paths


# ---------------------------------------------------------
# Historical context initialization
# ---------------------------------------------------------


def test_runtime_loader_warm_starts_from_development_history(
    tmp_path,
    monkeypatch,
):

    import pandas as pd

    from app import main as api

    history_path = tmp_path / "feature_engineered_development.csv"

    pd.DataFrame(
        {
            "TransactionDT": [100.0, 200.0],
            "TransactionAmt": [10.0, 20.0],
            "card1": [1001, 1002],
            "addr1": [10.0, 11.0],
            "P_emaildomain": ["mail.test", "mail.test"],
            "DeviceType": ["desktop", "mobile"],
            "DeviceInfo": ["device-a", "device-b"],
        }
    ).to_csv(
        history_path,
        index=False,
    )

    class WarmStartEngine:
        metadata = {  # noqa: RUF012
            "split_strategy": {"model_fit_rows": 2}
        }

        def __init__(self):
            self.history = None

        def warm_start(self, history):
            self.history = history.copy()

    fake_engine = WarmStartEngine()

    monkeypatch.setattr(
        api,
        "DEVELOPMENT_HISTORY_PATH",
        history_path,
    )

    monkeypatch.setattr(
        api,
        "FraudInferenceEngine",
        lambda artifacts_dir: fake_engine,
    )

    monkeypatch.setenv("FRAUD_HISTORY_MODE", "warm")

    loaded = api.load_runtime_engine()

    assert loaded is fake_engine
    assert loaded.history is not None
    assert len(loaded.history) == 2  # type: ignore

    assert set(loaded.history.columns) == set(  # type: ignore
        api.HISTORY_SOURCE_COLUMNS
    )

    assert loaded.history_mode == "development_warm_start"  # type: ignore


def test_runtime_loader_cold_starts_without_development_dataset(
    tmp_path,
    monkeypatch,
):
    from app import main as api

    class ColdStartEngine:
        metadata = {}

        def __init__(self):
            self.warm_start_called = False

        def warm_start(self, history):
            self.warm_start_called = True

    fake_engine = ColdStartEngine()

    monkeypatch.setenv("FRAUD_HISTORY_MODE", "cold")

    monkeypatch.setattr(
        api,
        "DEVELOPMENT_HISTORY_PATH",
        tmp_path / "not-present.csv",
    )

    monkeypatch.setattr(
        api,
        "FraudInferenceEngine",
        lambda artifacts_dir: fake_engine,
    )

    loaded = api.load_runtime_engine()

    assert loaded is fake_engine
    assert loaded.history_mode == "cold_start"  # type: ignore
    assert loaded.warm_start_called is False  # type: ignore


def test_runtime_loader_rejects_unknown_history_mode(
    monkeypatch,
):
    from app import main as api

    monkeypatch.setenv(
        "FRAUD_HISTORY_MODE",
        "unknown",
    )

    with pytest.raises(
        ValueError,
        match="FRAUD_HISTORY_MODE",
    ):
        api.load_runtime_engine()
