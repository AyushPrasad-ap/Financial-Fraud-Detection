# Phase 24 — FastAPI Integration

## 1. Objective

Expose the Phase 23 raw-transaction inference engine through a lightweight FastAPI service. The API accepts raw IEEE-CIS transaction information, delegates validation and prediction to the existing inference engine, and returns a fraud-risk probability, threshold-based decision, and model version.

## 2. API Endpoints

| Method | Endpoint | Purpose | Validation result |
|---|---|---|---|
| GET | `/health` | Check that the inference service is initialized | HTTP 200 |
| POST | `/predict` | Validate and score a raw transaction | HTTP 200 for the tested transaction |
| GET | `/model-info` | Return model version, training date, and feature-schema version | HTTP 200 |

FastAPI's OpenAPI schema endpoint was also covered by the automated API tests.

## 3. Model and Inference Configuration

| Parameter | Value |
|---|---|
| Model | HistGradientBoosting |
| Model version | `1.0.0` |
| Training date | `2026-11-19` |
| Feature-schema version | `ieee-cis-engineered-v1-9e44ee3783e91117` |
| Raw transaction input fields | 432 |
| Engineered model input features | 472 total |
| Fraud decision threshold | `0.21` |

The API reuses the Phase 23 `FraudInferenceEngine`; it does not introduce a separate preprocessing or feature-engineering implementation. Historical context is initialized from the development-period data before the service handles predictions.

## 4. Automated Testing

### 4.1 Focused API tests

Command:

```powershell
python -m pytest -q tests/test_api.py
```

Result:

```text
9 passed in 2.40s
```

The API tests cover health status, successful prediction response structure, empty payload rejection, unknown-field rejection, non-object JSON rejection, out-of-order timestamp handling, model information, OpenAPI availability, and development-history initialization.

### 4.2 Complete project regression suite

Command:

```powershell
python -m pytest -q
```

Result:

```text
197 passed in 5.77s
```

No test failures were reported.

## 5. Local Server Execution

Command:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Startup output confirmed:

```text
Uvicorn running on http://127.0.0.1:8000
Waiting for application startup.
Application startup complete.
```

The Uvicorn access log recorded successful HTTP 200 responses for all three required endpoints:

```text
GET /health       200 OK
GET /model-info   200 OK
POST /predict     200 OK
```

## 6. Live Endpoint Validation

The following responses were captured in `notebooks/17_fastapi_validation.ipynb` while calling the running local API.

### 6.1 Health check

Request: `GET /health`

HTTP status: `200`

```json
{
  "status": "healthy"
}
```

### 6.2 Model information

Request: `GET /model-info`

HTTP status: `200`

```json
{
  "model_version": "1.0.0",
  "training_date": "2026-11-19",
  "feature_schema_version": "ieee-cis-engineered-v1-9e44ee3783e91117"
}
```

### 6.3 Fraud prediction

Request: `POST /predict`

The notebook selected an unseen final-test transaction and constructed the request from its 432 raw transaction fields. The transaction ID was `3488959`.

HTTP status: `200`

```json
{
  "transaction_id": 3488959,
  "fraud_probability": 0.003982631850438335,
  "decision": "PASS",
  "model_version": "1.0.0"
}
```

The returned probability is below the persisted decision threshold of `0.21`, so the API correctly returned `PASS`.

## 7. Notebook Validation

Created and executed `notebooks/17_fastapi_validation.ipynb`.

The notebook:

1. Called `/health` and `/model-info` and checked their responses.
2. Loaded one unseen final-test transaction without loading its fraud label.
3. Constructed a raw payload containing the expected 432 transaction fields.
4. Submitted the payload to `/predict`.
5. Verified the returned transaction ID, probability range, decision, and model version.

The three code cells executed successfully. The notebook reported:

```text
HTTP status: 200
API INFERENCE VALIDATION PASSED.
```

## 8. Conclusion

Phase 24 successfully exposed the existing Phase 23 inference pipeline through FastAPI. All three required endpoints started and responded successfully. The focused API tests passed (9/9), and the complete project regression suite passed (197/197). A real unseen transaction was successfully submitted to the running API and returned a valid fraud probability and threshold-based decision.

**Phase 24 Status: COMPLETED**

Next Phase: Phase 25 — Testing.
