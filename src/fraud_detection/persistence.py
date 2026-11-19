"""Model persistence and versioning utilities."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

MODEL_FILENAME = "fraud_model.joblib"
METADATA_FILENAME = "model_metadata.json"
THRESHOLD_FILENAME = "threshold_config.json"


def sha256_file(
    file_path: str | Path,
    chunk_size: int = 8 * 1024 * 1024,
) -> str:
    """Calculate the SHA-256 checksum of a file."""
    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")

    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)

    return digest.hexdigest()


def _json_default(value: Any):
    """Convert common Python/numpy values into JSON-compatible values."""
    if isinstance(value, Path):
        return str(value)

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if hasattr(value, "isoformat"):
        return value.isoformat()

    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def _write_json_temp(
    payload: Mapping[str, Any],
    directory: Path,
    prefix: str,
) -> Path:
    """Write JSON to a temporary file in the destination directory."""
    fd, temporary_name = tempfile.mkstemp(
        prefix=prefix,
        suffix=".tmp",
        dir=directory,
        text=True,
    )

    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(
                payload,
                file,
                indent=4,
                sort_keys=True,
                default=_json_default,
                allow_nan=False,
            )
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return temporary_path


def save_model_artifacts(
    model: Pipeline,
    artifacts_dir: str | Path,
    metadata: Mapping[str, Any],
    threshold_config: Mapping[str, Any],
    compress: int = 3,
) -> dict[str, Any]:
    """Persist the complete fitted sklearn pipeline and its metadata.

    Saves:
      - fraud_model.joblib
      - model_metadata.json
      - threshold_config.json

    The model checksum and serialized size are automatically added
    to model_metadata.json.

    Only fitted sklearn Pipelines with predict_proba are accepted.
    """
    if not isinstance(model, Pipeline):
        raise TypeError(
            "model must be a fitted sklearn Pipeline, not an individual estimator."
        )

    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError(  # noqa: TRY004
            "The fitted pipeline must implement predict_proba."
        )

    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping.")

    if not isinstance(threshold_config, Mapping):
        raise TypeError("threshold_config must be a mapping.")

    model_version = metadata.get("model_version")

    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("metadata must contain a non-empty model_version.")

    threshold_version = threshold_config.get("model_version")

    if threshold_version != model_version:
        raise ValueError("Model versions in metadata and threshold_config must match.")

    raw_threshold = threshold_config.get("threshold")

    if isinstance(raw_threshold, bool):
        raise ValueError("threshold must be a finite number between 0 and 1.")  # noqa: TRY004

    try:
        threshold = float(raw_threshold)  # type: ignore
    except (TypeError, ValueError) as exc:
        raise ValueError("threshold must be a finite number between 0 and 1.") from exc

    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")

    if not isinstance(compress, int) or not 0 <= compress <= 9:
        raise ValueError("compress must be an integer between 0 and 9.")

    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    model_path = artifacts_dir / MODEL_FILENAME
    metadata_path = artifacts_dir / METADATA_FILENAME
    threshold_path = artifacts_dir / THRESHOLD_FILENAME

    temporary_model_path = None
    temporary_metadata_path = None
    temporary_threshold_path = None

    try:
        # ----------------------------------------------------
        # 1. Serialize the complete fitted pipeline.
        # ----------------------------------------------------
        fd, temporary_name = tempfile.mkstemp(
            prefix=".fraud_model_",
            suffix=".joblib.tmp",
            dir=artifacts_dir,
        )
        os.close(fd)

        temporary_model_path = Path(temporary_name)

        joblib.dump(
            model,
            temporary_model_path,
            compress=compress,
            protocol=5,
        )

        # ----------------------------------------------------
        # 2. Calculate the serialized model fingerprint.
        # ----------------------------------------------------
        model_size_bytes = temporary_model_path.stat().st_size
        model_checksum = sha256_file(temporary_model_path)

        metadata_payload = dict(metadata)

        metadata_payload["artifact"] = {
            "filename": MODEL_FILENAME,
            "serialization": "joblib",
            "compression_level": compress,
            "sha256": model_checksum,
            "size_bytes": model_size_bytes,
            "size_mb": round(
                model_size_bytes / (1024**2),
                4,
            ),
        }

        threshold_payload = dict(threshold_config)
        threshold_payload["threshold"] = threshold

        # ----------------------------------------------------
        # 3. Prepare metadata and threshold JSON files.
        # ----------------------------------------------------
        temporary_metadata_path = _write_json_temp(
            metadata_payload,
            artifacts_dir,
            ".model_metadata_",
        )

        temporary_threshold_path = _write_json_temp(
            threshold_payload,
            artifacts_dir,
            ".threshold_config_",
        )

        # ----------------------------------------------------
        # 4. Move completed temporary files into place.
        # ----------------------------------------------------
        os.replace(temporary_model_path, model_path)
        temporary_model_path = None

        os.replace(temporary_metadata_path, metadata_path)
        temporary_metadata_path = None

        os.replace(temporary_threshold_path, threshold_path)
        temporary_threshold_path = None

    finally:
        for temporary_path in [
            temporary_model_path,
            temporary_metadata_path,
            temporary_threshold_path,
        ]:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    return {
        "model_path": model_path,
        "metadata_path": metadata_path,
        "threshold_config_path": threshold_path,
        "model_sha256": model_checksum,
        "model_size_bytes": model_size_bytes,
        "model_size_mb": round(
            model_size_bytes / (1024**2),
            4,
        ),
    }


def load_model_artifacts(
    artifacts_dir: str | Path,
    verify_checksum: bool = True,
) -> tuple[Pipeline, dict, dict]:
    """Load a trusted persisted pipeline and its configuration.

    IMPORTANT:
    joblib uses pickle-based deserialization. Only load artifacts
    generated by you or from a source you fully trust.
    """
    artifacts_dir = Path(artifacts_dir)

    model_path = artifacts_dir / MODEL_FILENAME
    metadata_path = artifacts_dir / METADATA_FILENAME
    threshold_path = artifacts_dir / THRESHOLD_FILENAME

    for path in [model_path, metadata_path, threshold_path]:
        if not path.is_file():
            raise FileNotFoundError(f"Required model artifact is missing: {path}")

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    with threshold_path.open("r", encoding="utf-8") as file:
        threshold_config = json.load(file)

    model_version = metadata.get("model_version")

    if threshold_config.get("model_version") != model_version:
        raise ValueError("Model metadata and threshold configuration versions differ.")

    artifact_info = metadata.get("artifact", {})

    if artifact_info.get("filename") != MODEL_FILENAME:
        raise ValueError("Unexpected model filename in metadata.")

    if verify_checksum:
        expected_checksum = artifact_info.get("sha256")

        if not expected_checksum:
            raise ValueError("Model metadata does not contain a SHA-256 checksum.")

        actual_checksum = sha256_file(model_path)

        if actual_checksum != expected_checksum:
            raise ValueError("Model artifact checksum verification failed.")

    # Only load files that were produced by a trusted source.
    model = joblib.load(model_path)

    if not isinstance(model, Pipeline):
        raise TypeError("Loaded artifact is not an sklearn Pipeline.")

    if not callable(getattr(model, "predict_proba", None)):
        raise TypeError("Loaded pipeline does not implement predict_proba.")

    return model, metadata, threshold_config
