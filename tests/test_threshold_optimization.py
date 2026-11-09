import numpy as np
import pandas as pd
import pytest

from fraud_detection.threshold_optimization import (
    build_threshold_table,
    calculate_threshold_metrics,
    select_best_f1_threshold,
    select_threshold_under_fpr,
)


def test_threshold_metrics_calculate_confusion_matrix():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.7, 0.8, 0.2])

    result = calculate_threshold_metrics(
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
    assert result["Alerts"] == 2


def test_threshold_table_evaluates_requested_thresholds():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.3, 0.6, 0.9])

    result = build_threshold_table(
        y_true,
        y_score,
        thresholds=[0.2, 0.5, 0.8],
    )

    assert result["Threshold"].tolist() == [0.2, 0.5, 0.8]
    assert len(result) == 3
    assert "FalsePositiveRate" in result.columns
    assert "Alerts" in result.columns


def test_threshold_table_uses_default_grid():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.3, 0.6, 0.9])

    result = build_threshold_table(y_true, y_score)

    assert result["Threshold"].iloc[0] == pytest.approx(0.05)
    assert result["Threshold"].iloc[-1] == pytest.approx(0.95)
    assert len(result) == 19


def test_lower_threshold_cannot_reduce_alert_count():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.3, 0.6, 0.9])

    low = calculate_threshold_metrics(y_true, y_score, 0.2)
    high = calculate_threshold_metrics(y_true, y_score, 0.8)

    assert low["Alerts"] >= high["Alerts"]


def test_best_f1_threshold_selects_highest_f1():
    table = pd.DataFrame(
        {
            "Threshold": [0.2, 0.4, 0.6],
            "Precision": [0.3, 0.6, 0.9],
            "Recall": [0.9, 0.7, 0.3],
            "F1": [0.45, 0.65, 0.45],
            "FalsePositiveRate": [0.2, 0.05, 0.01],
            "Alerts": [100, 50, 20],
        }
    )

    selected = select_best_f1_threshold(table)

    assert selected["Threshold"] == 0.4
    assert selected["F1"] == 0.65


def test_best_f1_tie_prefers_recall_then_higher_threshold():
    table = pd.DataFrame(
        {
            "Threshold": [0.3, 0.5],
            "Precision": [0.4, 0.5],
            "Recall": [0.8, 0.7],
            "F1": [0.533333, 0.533333],
            "FalsePositiveRate": [0.1, 0.05],
            "Alerts": [50, 40],
        }
    )

    selected = select_best_f1_threshold(table)

    assert selected["Threshold"] == 0.3


def test_fpr_constraint_selects_highest_recall_eligible_threshold():
    table = pd.DataFrame(
        {
            "Threshold": [0.2, 0.4, 0.6, 0.8],
            "Precision": [0.2, 0.4, 0.6, 0.8],
            "Recall": [0.9, 0.7, 0.5, 0.2],
            "F1": [0.3, 0.5, 0.55, 0.32],
            "FalsePositiveRate": [0.10, 0.04, 0.01, 0.002],
            "Alerts": [200, 100, 50, 10],
        }
    )

    selected = select_threshold_under_fpr(
        table,
        max_fpr=0.01,
    )

    assert selected["Threshold"] == 0.6
    assert selected["FalsePositiveRate"] <= 0.01


def test_fpr_constraint_rejects_when_no_threshold_is_eligible():
    table = pd.DataFrame(
        {
            "Threshold": [0.2, 0.4],
            "Precision": [0.3, 0.5],
            "Recall": [0.9, 0.7],
            "F1": [0.45, 0.58],
            "FalsePositiveRate": [0.2, 0.1],
            "Alerts": [100, 50],
        }
    )

    with pytest.raises(ValueError, match="No evaluated threshold"):
        select_threshold_under_fpr(table, max_fpr=0.01)


def test_threshold_metrics_reject_invalid_probabilities_and_thresholds():
    y = np.array([0, 0, 1, 1])

    with pytest.raises(ValueError, match="between 0 and 1"):
        calculate_threshold_metrics(
            y,
            np.array([0.1, 0.2, 0.3, 1.2]),
            0.5,
        )

    with pytest.raises(ValueError, match="threshold must be between"):
        calculate_threshold_metrics(
            y,
            np.array([0.1, 0.2, 0.7, 0.9]),
            1.5,
        )

    with pytest.raises(ValueError, match="binary labels"):
        calculate_threshold_metrics(
            np.array([0, 1, 2, 1]),
            np.array([0.1, 0.2, 0.3, 0.9]),
            0.5,
        )


def test_threshold_table_rejects_duplicate_thresholds():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.7, 0.9])

    with pytest.raises(ValueError, match="duplicates"):
        build_threshold_table(
            y,
            scores,
            thresholds=[0.2, 0.2, 0.5],
        )
