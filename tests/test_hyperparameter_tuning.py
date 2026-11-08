import numpy as np
import pytest
from sklearn.base import clone
from sklearn.utils.validation import check_is_fitted

from fraud_detection.hyperparameter_tuning import (
    FoldAwareXGBClassifier,
)


def test_fold_aware_xgb_has_expected_parameters():
    model = FoldAwareXGBClassifier(
        n_estimators=10,
        learning_rate=0.1,
        max_depth=3,
    )

    params = model.get_params()

    assert params["n_estimators"] == 10
    assert params["learning_rate"] == 0.1
    assert params["max_depth"] == 3


def test_fold_aware_xgb_is_cloneable():
    model = FoldAwareXGBClassifier(
        n_estimators=5,
        max_depth=2,
    )

    cloned = clone(model)

    assert cloned is not model
    assert cloned.get_params() == model.get_params()


def test_xgb_calculates_class_ratio_from_current_training_labels():
    pytest.importorskip("xgboost")

    X = np.random.default_rng(42).normal(size=(40, 3))
    y = np.array([0] * 32 + [1] * 8)

    model = FoldAwareXGBClassifier(
        n_estimators=3,
        max_depth=2,
        n_jobs=1,
    )

    model.fit(X, y)

    assert model.scale_pos_weight_ == pytest.approx(4.0)


def test_xgb_returns_valid_probabilities():
    pytest.importorskip("xgboost")

    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 3))
    y = np.array([0] * 32 + [1] * 8)

    model = FoldAwareXGBClassifier(
        n_estimators=3,
        max_depth=2,
        n_jobs=1,
    )

    model.fit(X[:32], np.array([0] * 24 + [1] * 8))

    probabilities = model.predict_proba(X[32:])

    assert probabilities.shape == (8, 2)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_xgb_rejects_invalid_target():
    model = FoldAwareXGBClassifier()

    with pytest.raises(ValueError, match="exactly classes 0 and 1"):
        model.fit(
            np.ones((4, 2)),
            np.array([0, 0, 0, 0]),
        )


def test_xgb_rejects_invalid_input_shape():
    model = FoldAwareXGBClassifier()

    with pytest.raises(ValueError, match="one-dimensional target"):
        model.fit(
            np.ones((4, 2)),
            np.array([[0], [0], [1], [1]]),
        )


def test_unfitted_xgb_rejects_prediction():
    model = FoldAwareXGBClassifier()

    with pytest.raises(ValueError, match="must be fitted"):
        model.predict_proba(np.ones((2, 3)))
