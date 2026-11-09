import numpy as np
import pytest

from fraud_detection.evaluation import (
    build_calibration_table,
    daily_top_k_metrics,
    evaluate_binary_predictions,
)


def test_binary_metrics_calculate_confusion_matrix_metrics():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.7, 0.8, 0.2])

    result = evaluate_binary_predictions(
        y_true,
        y_score,
        threshold=0.5,
    )

    assert result["TrueNegatives"] == 1
    assert result["FalsePositives"] == 1
    assert result["FalseNegatives"] == 1
    assert result["TruePositives"] == 1

    assert result["Precision"] == pytest.approx(0.5)
    assert result["Recall"] == pytest.approx(0.5)
    assert result["F1"] == pytest.approx(0.5)
    assert result["FalsePositiveRate"] == pytest.approx(0.5)


def test_average_precision_and_roc_auc_are_returned():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.3, 0.8, 0.9])

    result = evaluate_binary_predictions(y_true, y_score)

    assert result["AveragePrecision"] == pytest.approx(1.0)
    assert result["ROC_AUC"] == pytest.approx(1.0)


def test_overall_top_k_metrics_use_highest_scoring_transactions():
    y_true = np.array([0, 1, 0, 1, 1])
    y_score = np.array([0.8, 0.9, 0.7, 0.2, 0.1])

    result = evaluate_binary_predictions(
        y_true,
        y_score,
        k=2,
    )

    assert result["TopKTransactions"] == 2
    assert result["FraudCaughtAtK"] == 1
    assert result["PrecisionAtK"] == pytest.approx(0.5)
    assert result["RecallAtK"] == pytest.approx(1 / 3)


def test_daily_top_k_metrics_calculate_each_day_separately():
    y_true = np.array([0, 1, 0, 1, 1, 0])
    y_score = np.array([0.1, 0.9, 0.8, 0.7, 0.2, 0.3])
    days = np.array([1, 1, 1, 2, 2, 2])

    result = daily_top_k_metrics(
        y_true,
        y_score,
        days,
        k=1,
    ).set_index("Day")

    assert result.loc[1, "FraudCaughtAtK"] == 1
    assert result.loc[1, "PrecisionAtK"] == pytest.approx(1.0)
    assert result.loc[1, "RecallAtK"] == pytest.approx(1.0)

    assert result.loc[2, "FraudCaughtAtK"] == 1
    assert result.loc[2, "PrecisionAtK"] == pytest.approx(1.0)
    assert result.loc[2, "RecallAtK"] == pytest.approx(0.5)


def test_daily_top_k_uses_all_rows_when_day_has_fewer_than_k():
    y_true = np.array([0, 1, 0])
    y_score = np.array([0.2, 0.9, 0.1])
    days = np.array([1, 1, 1])

    result = daily_top_k_metrics(
        y_true,
        y_score,
        days,
        k=100,
    )

    assert result.loc[0, "AlertsAtK"] == 3
    assert result.loc[0, "FraudCaughtAtK"] == 1


def test_calibration_table_returns_valid_probabilities():
    y_true = np.array([0, 0, 0, 1, 1, 1, 0, 1])
    y_score = np.array([0.05, 0.1, 0.2, 0.7, 0.8, 0.9, 0.3, 0.6])

    result = build_calibration_table(
        y_true,
        y_score,
        n_bins=4,
    )

    assert not result.empty
    assert result["MeanPredictedProbability"].between(0, 1).all()
    assert result["ObservedFraudRate"].between(0, 1).all()


def test_evaluation_rejects_invalid_labels_and_scores():
    with pytest.raises(ValueError, match="binary labels"):
        evaluate_binary_predictions(
            np.array([0, 1, 2]),
            np.array([0.1, 0.8, 0.9]),
        )

    with pytest.raises(ValueError, match="between 0 and 1"):
        evaluate_binary_predictions(
            np.array([0, 1]),
            np.array([0.1, 1.2]),
        )

    with pytest.raises(ValueError, match="finite probabilities"):
        evaluate_binary_predictions(
            np.array([0, 1]),
            np.array([0.1, np.nan]),
        )


def test_evaluation_rejects_mismatched_or_single_class_inputs():
    with pytest.raises(ValueError, match="equal lengths"):
        evaluate_binary_predictions(
            np.array([0, 1]),
            np.array([0.2]),
        )

    with pytest.raises(ValueError, match="Both classes"):
        evaluate_binary_predictions(
            np.array([0, 0, 0]),
            np.array([0.1, 0.2, 0.3]),
        )


def test_evaluation_rejects_invalid_k_threshold_and_day_groups():
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.8, 0.2, 0.9])

    with pytest.raises(ValueError, match="positive integer"):
        evaluate_binary_predictions(y, scores, k=0)

    with pytest.raises(ValueError, match="threshold"):
        evaluate_binary_predictions(y, scores, threshold=1.5)

    with pytest.raises(ValueError, match="match y_true"):
        daily_top_k_metrics(y, scores, np.array([1, 2]), k=1)
