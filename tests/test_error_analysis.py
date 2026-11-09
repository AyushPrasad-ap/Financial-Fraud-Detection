import numpy as np
import pandas as pd
import pytest

from fraud_detection.error_analysis import (
    annotate_prediction_errors,
    select_error_examples,
    summarize_error_slices,
)


def sample_predictions():
    return pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5, 6],
            "isFraud": [0, 0, 1, 1, 0, 1],
            "prediction": [0, 1, 1, 0, 0, 0],
            "probability": [0.1, 0.9, 0.8, 0.2, 0.3, 0.4],
            "ProductCD": ["W", "W", "C", "C", "R", "W"],
        }
    )


def test_annotate_prediction_errors_identifies_all_four_cases():
    result = annotate_prediction_errors(sample_predictions())

    assert result["ErrorType"].tolist() == ["TN", "FP", "TP", "FN", "TN", "FN"]


def test_annotate_prediction_errors_preserves_input():
    df = sample_predictions()
    original = df.copy(deep=True)

    annotate_prediction_errors(df)

    pd.testing.assert_frame_equal(df, original)


def test_annotate_prediction_errors_rejects_invalid_labels():
    df = sample_predictions()
    df.loc[0, "prediction"] = 2

    with pytest.raises(ValueError, match="[Pp]redictions"):
        annotate_prediction_errors(df)


def test_summarize_error_slices_calculates_group_metrics():
    df = annotate_prediction_errors(sample_predictions())

    result = summarize_error_slices(
        df,
        "ProductCD",
    ).set_index("Group")

    assert result.loc["W", "FalsePositives"] == 1
    assert result.loc["C", "TruePositives"] == 1
    assert result.loc["C", "FalseNegatives"] == 1

    assert result.loc["W", "Precision"] == pytest.approx(0.0)
    assert result.loc["C", "Recall"] == pytest.approx(0.5)


def test_summarize_error_slices_calculates_global_error_shares():
    df = annotate_prediction_errors(sample_predictions())

    result = summarize_error_slices(df, "ProductCD")

    assert result["FalsePositiveShare"].sum() == pytest.approx(1.0)
    assert result["FalseNegativeShare"].sum() == pytest.approx(1.0)


def test_summarize_error_slices_retains_missing_groups():
    df = annotate_prediction_errors(sample_predictions())
    df.loc[0, "ProductCD"] = np.nan

    result = summarize_error_slices(df, "ProductCD")

    assert "__MISSING__" in result["Group"].tolist()


def test_select_error_examples_ranks_false_positives_and_negatives():
    df = annotate_prediction_errors(sample_predictions())

    false_positives = select_error_examples(
        df,
        "FP",
        "probability",
        n=5,
    )

    false_negatives = select_error_examples(
        df,
        "FN",
        "probability",
        n=5,
    )

    assert false_positives["probability"].is_monotonic_decreasing
    assert false_negatives["probability"].is_monotonic_increasing

    assert false_positives["ErrorType"].eq("FP").all()
    assert false_negatives["ErrorType"].eq("FN").all()


def test_select_error_examples_rejects_invalid_arguments():
    df = annotate_prediction_errors(sample_predictions())

    with pytest.raises(ValueError, match="error_type"):
        select_error_examples(df, "TP", "probability")

    with pytest.raises(ValueError, match="positive integer"):
        select_error_examples(df, "FP", "probability", n=0)

    with pytest.raises(ValueError, match="Missing probability column"):
        select_error_examples(df, "FP", "missing_column")
