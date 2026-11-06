import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from fraud_detection.model_experiments import build_model_registry


def test_model_registry_contains_core_sklearn_models():
    models = build_model_registry(include_xgboost=False)

    assert set(models) == {
        "DummyClassifier",
        "LogisticRegression",
        "DecisionTree",
        "RandomForest",
        "HistGradientBoosting",
    }


def test_model_registry_uses_expected_model_types():
    models = build_model_registry(include_xgboost=False)

    assert isinstance(models["DummyClassifier"], DummyClassifier)
    assert isinstance(models["LogisticRegression"], LogisticRegression)
    assert isinstance(models["DecisionTree"], DecisionTreeClassifier)
    assert isinstance(models["RandomForest"], RandomForestClassifier)
    assert isinstance(
        models["HistGradientBoosting"],
        HistGradientBoostingClassifier,
    )


def test_model_registry_uses_expected_baseline_parameters():
    models = build_model_registry(include_xgboost=False)

    assert models["DummyClassifier"].strategy == "most_frequent"
    assert models["LogisticRegression"].class_weight is None
    assert models["DecisionTree"].max_depth == 5
    assert models["RandomForest"].n_estimators == 100
    assert models["HistGradientBoosting"].max_iter == 150


def test_xgboost_requires_positive_training_class_ratio():
    with pytest.raises(ValueError, match="scale_pos_weight"):
        build_model_registry(
            scale_pos_weight=None,
            include_xgboost=True,
        )

    with pytest.raises(ValueError, match="scale_pos_weight"):
        build_model_registry(
            scale_pos_weight=0,
            include_xgboost=True,
        )


def test_xgboost_model_uses_phase11_class_weighting():
    pytest.importorskip("xgboost")

    ratio = 27.1955
    models = build_model_registry(
        scale_pos_weight=ratio,
        include_xgboost=True,
    )

    assert "XGBoost" in models
    assert models["XGBoost"].get_params()["scale_pos_weight"] == ratio
