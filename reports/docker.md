# Phase 26 — Docker Containerization

## 1. Objective

Package the existing Financial Fraud Detection FastAPI inference service, its runtime dependencies, application source, and persisted model artifacts into a Docker image. Validate that the container starts with the historical development data mounted and can serve the existing API endpoints.

## 2. Docker Environment

| Component | Observed value |
|---|---|
| Docker CLI | 29.8.2 |
| Docker Engine | 29.8.2 |
| Docker context | `desktop-linux` |
| Container OS | Linux |
| Architecture | `x86_64` |
| Kernel | WSL2 Linux kernel 6.18.58.1 |
| Available CPUs | 24 |
| Docker-reported memory | 7.616 GiB |

Docker availability was verified with `docker info`, and a basic container execution was verified using `docker run hello-world`.

## 3. Container Build

The image was built with:

```powershell
docker build -t financial-fraud-detection:1.0.0 .
```

Build result: **successful**.

| Build detail | Result |
|---|---:|
| Build duration | 75.6 seconds |
| Build steps | 14/14 completed |
| Build context transferred | 1.55 MB |
| Image tag | `financial-fraud-detection:1.0.0` |
| Image ID (short) | `be7a8fd7b2b6` |
| Docker image disk usage | 666 MB |
| Image content size | 153 MB |
| Base image | `python:3.12-slim` |

The image includes the Python runtime, pinned Docker runtime dependencies, FastAPI application, source modules required by inference, and the persisted artifacts. The dataset directory is excluded from the build context.

## 4. Runtime Import Verification

The following command was executed:

```powershell
docker run --rm --entrypoint python financial-fraud-detection:1.0.0 -c "import fastapi, pandas, sklearn, app.main, fraud_detection.inference; print('Container imports successful')"
```

Output:

```text
Container imports successful
```

This verified that the principal API, inference, and ML runtime imports were available inside the built image.

## 5. Container Startup and Historical Data Mount

The development history file was mounted read-only into the container rather than copied into the Docker image.

The container was started with:

```powershell
docker run --rm `
    --name fraud-api `
    -p 8000:8000 `
    --mount "type=bind,source=$historyPath,target=/app/data/processed/feature_engineered_development.csv,readonly" `
    financial-fraud-detection:1.0.0
```

The Uvicorn startup log confirmed:

```text
INFO:     Started server process [1]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

The container successfully initialized the FastAPI application with the mounted historical development data.

## 6. API Validation Inside the Container

While the container was running, the following requests were served successfully:

| Request | HTTP status |
|---|---:|
| `GET /docs` | 200 |
| `GET /openapi.json` | 200 |
| `GET /health` | 200 |
| `GET /model-info` | 200 |
| `POST /predict` | 200 |

The container log recorded successful responses for all three required application endpoints.

### 6.1 Health Response

The executed validation notebook returned:

```json
{
  "status": "healthy"
}
```

### 6.2 Model Information Response

The executed validation notebook returned:

```json
{
  "model_version": "1.0.0",
  "training_date": "2026-11-19",
  "feature_schema_version": "ieee-cis-engineered-v1-9e44ee3783e91117"
}
```

### 6.3 Prediction Response

The executed `notebooks/17_fastapi_validation.ipynb` prepared an unseen raw transaction using the persisted model feature metadata and sent it to the API.

Observed response:

```json
{
  "transaction_id": 3488959,
  "fraud_probability": 0.003982631850438335,
  "decision": "PASS",
  "model_version": "1.0.0"
}
```

The notebook verified the transaction ID, probability range, decision value, and model version. It printed:

```text
HTTP status: 200
API INFERENCE VALIDATION PASSED.
```

## 7. Container Shutdown

The container was stopped with the terminal interrupt. Uvicorn completed its application shutdown sequence cleanly:

```text
INFO:     Shutting down
INFO:     Waiting for application shutdown.
INFO:     Application shutdown complete.
INFO:     Finished server process [1]
```

The container was run with `--rm`, so it was removed after shutdown. The Docker image remained available locally as `financial-fraud-detection:1.0.0`.

## 8. Deliverables

- `Dockerfile`
- `.dockerignore`
- `requirements-docker.txt`
- Docker image: `financial-fraud-detection:1.0.0`
- Runtime import verification
- Container startup and API endpoint verification
- `notebooks/17_fastapi_validation.ipynb` executed against the containerized API

## 9. Conclusion

Phase 26 successfully packaged the Financial Fraud Detection inference application into a Docker image. The image built successfully, the required runtime imports were available, and the container started with historical development data mounted read-only. The health, model-information, and prediction endpoints all returned HTTP 200. A real unseen transaction was successfully scored by the containerized API.

**Phase 26 Status: COMPLETED**

Next Phase: Phase 27 — CI/CD with GitHub Actions.
