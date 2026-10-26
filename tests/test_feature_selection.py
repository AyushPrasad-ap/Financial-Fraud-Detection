import numpy as np
import pandas as pd
import pytest

from data.feature_selection import (
    build_feature_catalogue,
    build_feature_quality_report,
    find_highly_correlated_numeric_pairs,
    rank_mutual_information,
    summarize_feature_stability,
)


def sample_df(n=200):
    rng = np.random.default_rng(42)
    target = np.tile([0, 0, 0, 1], n // 4)
    amount = rng.lognormal(mean=2, sigma=0.5, size=len(target))

    return pd.DataFrame(
        {
            "TransactionID": np.arange(1, len(target) + 1),
            "TransactionDT": np.arange(len(target)) * 100,
            "isFraud": target,
            "TransactionAmt": amount,
            "amount_copy": amount * 2,
            "constant": 1,
            "near_constant": [1] * (len(target) - 1) + [2],
            "mostly_missing": [np.nan] * (len(target) - 2) + [1.0, 2.0],
            "ProductCD": np.where(target == 1, "fraud_like", "normal_like"),
            "P_emaildomain": np.resize(["a.com", "b.com", "c.com"], len(target)),
            "card1_past_frequency": np.linspace(0, 1, len(target)),
        }
    )


def test_quality_report_flags_identifier_target_constant_near_constant_and_missingness():
    report = build_feature_quality_report(sample_df()).set_index("Feature")

    assert report.loc["TransactionID", "Role"] == "identifier"
    assert report.loc["isFraud", "Role"] == "target"
    assert bool(report.loc["constant", "IsConstantOrAllMissing"])
    assert bool(report.loc["near_constant", "IsNearConstant"])
    assert bool(report.loc["mostly_missing", "IsExtremeMissingness"])


def test_quality_report_rejects_bad_thresholds():
    with pytest.raises(ValueError):
        build_feature_quality_report(sample_df(), extreme_missing_threshold=0)
    with pytest.raises(ValueError):
        build_feature_quality_report(sample_df(), near_constant_threshold=1.1)


def test_correlation_finds_redundant_numeric_pair_and_excludes_target_id_and_categories():
    result = find_highly_correlated_numeric_pairs(
        sample_df(),
        threshold=0.95,
        sample_size=100,
        categorical_columns=["ProductCD"],
    )
    pairs = set(zip(result["FeatureA"], result["FeatureB"]))

    assert ("TransactionAmt", "amount_copy") in pairs or (
        "amount_copy",
        "TransactionAmt",
    ) in pairs
    assert not any("isFraud" in pair or "TransactionID" in pair for pair in pairs)
    assert not any("ProductCD" in pair for pair in pairs)


def test_correlation_returns_empty_schema_when_too_few_numeric_candidates():
    result = find_highly_correlated_numeric_pairs(
        pd.DataFrame(
            {
                "TransactionID": [1, 2],
                "isFraud": [0, 1],
                "ProductCD": ["W", "C"],
            }
        )
    )
    assert result.empty
    assert "SpearmanCorrelation" in result.columns


def test_mutual_information_scores_train_features_and_excludes_target_and_id():
    result = rank_mutual_information(sample_df(), sample_size=100, max_categories=10)

    assert "ProductCD" in result["Feature"].tolist()
    assert "TransactionAmt" in result["Feature"].tolist()
    assert "TransactionID" not in result["Feature"].tolist()
    assert "isFraud" not in result["Feature"].tolist()

    score = result.loc[result["Feature"] == "ProductCD", "MutualInformation"].iloc[0]
    assert score > 0


def test_mutual_information_marks_high_cardinality_categorical_as_skipped():
    df = sample_df(60)
    df["HighCard"] = [f"unique_{i}" for i in range(len(df))]

    result = rank_mutual_information(df, sample_size=100, max_categories=5)
    row = result.set_index("Feature").loc["HighCard"]

    assert pd.isna(row["MutualInformation"])  # type: ignore
    assert "exceeds max_categories" in row["Status"]


def test_mutual_information_rejects_missing_target_and_single_class():
    with pytest.raises(ValueError, match="Missing required target"):
        rank_mutual_information(pd.DataFrame({"x": [1, 2]}))

    with pytest.raises(ValueError, match="at least two classes"):
        rank_mutual_information(pd.DataFrame({"x": [1, 2], "isFraud": [0, 0]}))


def test_feature_catalogue_includes_id_target_and_engineered_metadata():
    df = sample_df()
    df["elapsed_day"] = [0] * len(df)

    catalogue = build_feature_catalogue(df).set_index("Feature")

    assert catalogue.loc["TransactionID", "Used?"] == "No — excluded"
    assert catalogue.loc["isFraud", "Used?"] == "Target only"
    assert catalogue.loc["elapsed_day", "Source"] == "TransactionDT"
    assert "past-only" in catalogue.loc["card1_past_frequency", "Notes"]  # type: ignore


def test_temporal_stability_report_compares_train_validation_without_labels_or_id():
    df = sample_df()
    train = df.iloc[:40].copy()
    validation = df.iloc[40:].copy()

    result = summarize_feature_stability(
        train,
        validation,
        ["TransactionAmt", "ProductCD", "TransactionID", "isFraud"],
    )

    assert set(result["Split"]) == {"train", "validation"}
    assert "TransactionID" not in result["Feature"].tolist()
    assert "isFraud" not in result["Feature"].tolist()
    assert len(result) == 4
