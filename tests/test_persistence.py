import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fraud_detection.persistence import (
    load_model_artifacts,
    save_model_artifacts,
    sha256_file,
)


def make_fitted_pipeline():
    """Create a small fitted pipeline for persistence tests."""
    rng = np.random.default_rng(42)

    X = rng.normal(size=(60, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=42)),
        ]
    )

    model.fit(X, y)

    return model, X


def make_metadata():
    return {
        "model_version": "1.0.0",
        "model_name": "TestPipeline",
        "training_rows": 60,
    }


def make_threshold_config():
    return {
        "model_version": "1.0.0",
        "threshold": 0.21,
        "decision_rule": "Fraud if probability >= threshold",
    }


def test_save_model_artifacts_creates_three_files(tmp_path):
    model, _ = make_fitted_pipeline()

    result = save_model_artifacts(
        model,
        tmp_path,
        make_metadata(),
        make_threshold_config(),
    )

    assert result["model_path"].is_file()
    assert result["metadata_path"].is_file()
    assert result["threshold_config_path"].is_file()

    assert result["model_size_bytes"] > 0
    assert len(result["model_sha256"]) == 64


def test_saved_pipeline_reproduces_predictions_after_loading(tmp_path):
    model, X = make_fitted_pipeline()

    original_probabilities = model.predict_proba(X)[:, 1]

    save_model_artifacts(
        model,
        tmp_path,
        make_metadata(),
        make_threshold_config(),
    )

    loaded_model, metadata, threshold_config = load_model_artifacts(tmp_path)

    loaded_probabilities = loaded_model.predict_proba(X)[:, 1]

    np.testing.assert_allclose(
        original_probabilities,
        loaded_probabilities,
        rtol=1e-12,
        atol=1e-12,
    )

    assert metadata["model_version"] == "1.0.0"
    assert threshold_config["threshold"] == pytest.approx(0.21)


def test_save_rejects_non_pipeline_estimators(tmp_path):
    model = LogisticRegression()

    with pytest.raises(TypeError, match="sklearn Pipeline"):
        save_model_artifacts(
            model,  # type: ignore
            tmp_path,
            make_metadata(),
            make_threshold_config(),
        )


def test_save_rejects_pipeline_without_predict_proba(tmp_path):
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
        ]
    )

    with pytest.raises(ValueError, match="predict_proba"):
        save_model_artifacts(
            model,
            tmp_path,
            make_metadata(),
            make_threshold_config(),
        )


def test_save_rejects_invalid_thresholds(tmp_path):
    model, _ = make_fitted_pipeline()

    invalid_values = [-0.1, 1.1, np.nan, np.inf, True]

    for invalid_threshold in invalid_values:
        threshold_config = make_threshold_config()
        threshold_config["threshold"] = invalid_threshold

        with pytest.raises(ValueError, match="threshold"):
            save_model_artifacts(
                model,
                tmp_path,
                make_metadata(),
                threshold_config,
            )


def test_save_rejects_mismatched_model_versions(tmp_path):
    model, _ = make_fitted_pipeline()

    threshold_config = make_threshold_config()
    threshold_config["model_version"] = "2.0.0"

    with pytest.raises(ValueError, match="versions"):
        save_model_artifacts(
            model,
            tmp_path,
            make_metadata(),
            threshold_config,
        )


def test_load_detects_modified_model_artifact(tmp_path):
    model, _ = make_fitted_pipeline()

    save_model_artifacts(
        model,
        tmp_path,
        make_metadata(),
        make_threshold_config(),
    )

    model_path = tmp_path / "fraud_model.joblib"

    with model_path.open("ab") as file:
        file.write(b"modified")

    with pytest.raises(ValueError, match="checksum"):
        load_model_artifacts(tmp_path)


def test_load_rejects_missing_artifacts(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing"):
        load_model_artifacts(tmp_path)


def test_sha256_file_calculates_expected_checksum(tmp_path):
    import hashlib

    test_file = tmp_path / "sample.txt"
    content = b"financial fraud detection"
    test_file.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert sha256_file(test_file) == expected
