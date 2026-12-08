# Phase 28 — Cloud Deployment

## 1. Objective

Deploy the existing Dockerized IEEE-CIS financial fraud inference API to a publicly accessible hosting platform while keeping the deployment cost at **₹0** and without uploading the Kaggle competition data or the development-history CSV.

## 2. Hosting Platform and Configuration

| Setting | Deployed value |
|---|---|
| Platform | Render |
| Service | `financial-fraud-detection-api` |
| Service type | Docker Web Service |
| Plan | Free |
| Region | Singapore (configured in `render.yaml`) |
| Repository | `AyushPrasad-ap/Financial-Fraud-Detection` |
| Branch | `main` |
| Deployed commit | `87e7770` |
| Deployment status | Live |
| Public URL | https://financial-fraud-detection-api-8qsa.onrender.com |
| Deployment duration | 1 minute 22 seconds |
| Health-check path | `/health` |

The deployment uses the existing Dockerfile and persisted model artifacts. The service is configured for cold-start demonstration mode, so it does not require the IEEE-CIS development-history CSV at startup.

## 3. Zero-Cost and Data-Handling Decisions

- Render dashboard identified the service plan as **Free**.
- No paid disk or database was provisioned for this deployment.
- The `data/` directory remains excluded from the Docker build context.
- The Kaggle raw data and derived development-history CSV were not uploaded to Render.
- `FRAUD_HISTORY_MODE=cold` starts the inference engine with empty historical state; it does not reproduce the Phase 23 development-warmed inference configuration.
- Historical state accumulated during runtime is in memory and can reset when the free service sleeps or restarts.

Render displays a free-instance spin-down warning. Requests after inactivity may therefore have a cold-start delay. The free plan shown in the dashboard is the plan used for this deployment; no paid upgrade was selected.

## 4. Local Validation Before Deployment

### 4.1 Dependency installation

The editable project installation completed successfully with the development dependencies, including Ruff 0.17.6.

### 4.2 Linting

Command:

```powershell
ruff check app src tests
```

Result:

```text
All checks passed!
```

### 4.3 Automated tests

Focused API tests:

```text
13 passed in 1.97s
```

Complete test suite:

```text
207 passed in 4.43s
```

### 4.4 Docker build

Command:

```powershell
docker build -t financial-fraud-detection:phase28 .
```

Result:

```text
[+] Building 2.3s (14/14) FINISHED
```

The build used cached layers where available and produced the `financial-fraud-detection:phase28` image.

### 4.5 Local cold-start container validation

The container was started without mounting the development-history CSV:

```powershell
docker run --rm `
    --name fraud-api-phase28 `
    -p 8000:8000 `
    -e FRAUD_HISTORY_MODE=cold `
    -e PORT=8000 `
    financial-fraud-detection:phase28
```

Startup output confirmed:

```text
Starting in COLD-START demo mode. No IEEE-CIS development history is loaded.
Initial historical features will be empty.
This mode does not reproduce Phase 23's development-warmed inference state.
INFO: Application startup complete.
INFO: Uvicorn running on http://0.0.0.0:8000
```

The container logs recorded HTTP 200 responses for:

- `GET /health`
- `GET /model-info`
- `POST /predict`

The container was subsequently stopped. The log message `got 3 SIGTERM/SIGINTs, forcefully exiting` appeared during shutdown; the supplied log does not establish an application startup or request failure.

## 5. Git Integration

The Phase 28 deployment changes were committed and pushed successfully:

```text
[main 87e7770] Add phase 28 - prepare zero-cost cloud deployment
```

Push confirmation:

```text
cbea3d5..87e7770  main -> main
```

Render's service dashboard showed commit `87e7770` as the live deployment.

## 6. Public Deployment Validation

Public service:

https://financial-fraud-detection-api-8qsa.onrender.com

Interactive API documentation:

https://financial-fraud-detection-api-8qsa.onrender.com/docs

A synthetic transaction was submitted to the live `POST /predict` endpoint:

```json
{
  "TransactionID": 900000001,
  "TransactionDT": 18000000,
  "TransactionAmt": 149.99,
  "ProductCD": "W",
  "card1": 999991,
  "addr1": 999.0,
  "P_emaildomain": "example.test",
  "DeviceType": "desktop",
  "DeviceInfo": "synthetic-demo-device"
}
```

Actual response supplied from Render:

```json
{
  "transaction_id": 900000001,
  "fraud_probability": 0.03428109833979493,
  "decision": "PASS",
  "model_version": "1.0.0"
}
```

The returned fraud probability was approximately **3.4281%**. It was below the configured threshold of **0.21**, so the API returned `PASS`.

This is a functional smoke test using a synthetic transaction. It is not a model-performance evaluation and must not be interpreted as evidence of cloud model accuracy.

## 7. Evidence Availability and Limitations

- The Render dashboard showed the service as **Live** on commit `87e7770`.
- The actual public `POST /predict` response is recorded above.
- Local cold-start container logs recorded HTTP 200 for `/health`, `/model-info`, and `/predict`.
- The current public Render `/health` and `/model-info` response bodies were not included in the supplied execution evidence. The cloud prediction was confirmed; those two public endpoint responses should be captured separately if a complete public-endpoint evidence set is required.
- Cold-start historical features are initially empty. The model's output in this mode is not directly comparable to the Phase 23 warm-start reproducibility experiment or the Phase 21 final-test metrics.
- The Render free service may spin down after inactivity, causing delayed responses on the next request.
- No persistent historical-state store is configured; in-memory history resets when the process restarts.

## 8. Conclusion

Phase 28 successfully deployed the Dockerized FastAPI fraud-inference service to Render's Free Web Service plan. Local validation passed linting, all 207 automated tests, Docker image building, and cold-start container startup without the private development-history dataset. Render reported the service as Live on commit `87e7770`, and a synthetic transaction received a successful public prediction response from the persisted model version `1.0.0`.

**Phase 28 Status: DEPLOYED — functional public prediction verified.**

The public `/health` and `/model-info` response bodies remain to be captured for a fully documented public endpoint smoke test. The deployment uses cold-start demonstration mode and should be presented with that limitation clearly disclosed.
