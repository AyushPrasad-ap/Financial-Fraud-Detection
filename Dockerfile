
# Python runtime compatible with the persisted model.
FROM python:3.12-slim

# Python runtime settings.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    FRAUD_ARTIFACTS_DIR=/app/artifacts \
    FRAUD_HISTORY_PATH=/app/data/processed/feature_engineered_development.csv

WORKDIR /app

# Required system library for scientific Python / OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install lightweight production dependencies.
COPY requirements-docker.txt .

RUN python -m pip install --no-cache-dir -r requirements-docker.txt \
    && python -m pip check

# Copy application code.
COPY app/ ./app/

# Copy existing ML source modules.
COPY src/ ./src/

# Copy persisted model and configuration artifacts.
COPY artifacts/ ./artifacts/

# Create mount location for historical data.
# Run as a non-root user.
RUN mkdir -p /app/data/processed \
    && useradd --system --uid 10001 --create-home appuser \
    && chown -R appuser:appuser /app

USER appuser

# Local Docker uses 8000; Render provides PORT=10000.
EXPOSE 8000 10000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
