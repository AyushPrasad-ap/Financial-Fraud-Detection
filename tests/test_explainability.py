import numpy as np
import pandas as pd
import pytest

from fraud_detection.explainability import (
    select_local_explanation_cases,
    summarize_shap_importance,
)


def test_shap_importance_ranks_features_by_mean_absolute_value():
    names = ["feature_a", "feature_b", "feature_c"]

    values = np.array(
        [
            [1.0, -4.0, 0.5],
            [-2.0, 1.0, -0.5],
            [3.0, -2.0, 0.5],
        ]
    )

    result = summarize_shap_importance(names, values)

    assert result.iloc[0]["Feature"] == "feature_b"
    assert result.iloc[1]["Feature"] == "feature_a"
    assert result.iloc[2]["Feature"] == "feature_c"


def test_shap_importance_returns_mean_signed_and_absolute_values():
    names = ["feature_a", "feature_b"]

    values = np.array(
        [
            [2.0, -1.0],
            [4.0, 3.0],
        ]
    )

    result = summarize_shap_importance(names, values).set_index("Feature")

    assert result.loc["feature_a", "MeanAbsSHAP"] == pytest.approx(3.0)
    assert result.loc["feature_a", "MeanSHAP"] == pytest.approx(3.0)
    assert result.loc["feature_b", "MeanAbsSHAP"] == pytest.approx(2.0)
    assert result.loc["feature_b", "MeanSHAP"] == pytest.approx(1.0)


def test_shap_importance_rejects_invalid_dimensions_and_values():
    with pytest.raises(ValueError, match="two-dimensional"):
        summarize_shap_importance(
            ["a", "b"],
            np.array([1.0, 2.0]),
        )

    with pytest.raises(ValueError, match="feature count"):
        summarize_shap_importance(
            ["a", "b"],
            np.ones((3, 1)),
        )

    with pytest.raises(ValueError, match="finite"):
        summarize_shap_importance(
            ["a"],
            np.array([[np.nan], [1.0]]),
        )


def sample_predictions():
    return pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5, 6, 7],
            "isFraud": [1, 0, 1, 1, 0, 0, 0],
            "probability": [0.95, 0.90, 0.20, 0.249, 0.251, 0.10, 0.248],
        }
    )


def test_local_cases_selects_four_distinct_examples():
    result = select_local_explanation_cases(
        sample_predictions(),
        probability_column="probability",
        threshold=0.25,
    )

    assert len(result) == 4
    assert result["TransactionID"].nunique() == 4

    assert result["ExplanationCase"].tolist() == [
        "High-confidence fraud",
        "False positive",
        "False negative",
        "Borderline transaction",
    ]


def test_local_cases_follow_expected_selection_rules():
    result = select_local_explanation_cases(
        sample_predictions(),
        probability_column="probability",
        threshold=0.25,
    ).set_index("ExplanationCase")

    assert result.loc["High-confidence fraud", "TransactionID"] == 1
    assert result.loc["False positive", "TransactionID"] == 2
    assert result.loc["False negative", "TransactionID"] == 4
    assert result.loc["Borderline transaction", "TransactionID"] == 5


def test_local_case_selector_rejects_invalid_inputs():
    df = sample_predictions()

    with pytest.raises(ValueError, match="between 0 and 1"):
        select_local_explanation_cases(
            df,
            probability_column="probability",
            threshold=1.5,
        )

    with pytest.raises(ValueError, match="Missing required columns"):
        select_local_explanation_cases(
            df.drop(columns=["TransactionID"]),
            probability_column="probability",
        )


def test_local_case_selector_requires_each_case_type():
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3],
            "isFraud": [1, 1, 0],
            "probability": [0.9, 0.8, 0.1],
        }
    )

    with pytest.raises(ValueError, match="False positive"):
        select_local_explanation_cases(
            df,
            probability_column="probability",
            threshold=0.5,
        )
