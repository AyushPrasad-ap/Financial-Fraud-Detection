import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fraud_detection.pipelines import (
    FraudPreprocessor,
    build_fraud_pipeline,
)


def make_sample(n=80):
    rng = np.random.default_rng(42)

    target = np.tile([0, 0, 0, 1], n // 4)

    return pd.DataFrame(
        {
            "TransactionID": np.arange(n),
            "TransactionDT": np.arange(n, dtype=float) * 100,
            "TransactionAmt": rng.lognormal(2.0, 0.5, n),
            "numeric_signal": rng.normal(size=n),
            "numeric_missing": np.where(
                np.arange(n) % 7 == 0,
                np.nan,
                rng.normal(size=n),
            ),
            "all_missing_numeric": np.nan,
            "ProductCD": np.resize(
                ["W", "C", "R", None],  # type: ignore
                n,
            ),
            "card1": np.arange(n) + 100,
            "DeviceType": np.resize(
                ["mobile", "desktop", None, "mobile"],  # type: ignore
                n,
            ),
            "isFraud": target,
        }
    )


def test_preprocessor_identifies_feature_groups_from_training_data():
    X = make_sample().drop(columns=["isFraud"])

    preprocessor = FraudPreprocessor(scale_numeric=True).fit(X)

    assert "numeric_signal" in preprocessor.numeric_columns_
    assert "all_missing_numeric" in preprocessor.all_missing_numeric_columns_

    assert "ProductCD" in preprocessor.low_cardinality_columns_
    assert "DeviceType" in preprocessor.low_cardinality_columns_
    assert "card1" in preprocessor.high_cardinality_columns_

    names = preprocessor.get_feature_names_out().tolist()

    assert "TransactionID" not in names
    assert "isFraud" not in names


def test_pipeline_fits_and_returns_probabilities():
    df = make_sample()
    X = df.drop(columns=["isFraud"])
    y = df["isFraud"]

    pipeline = build_fraud_pipeline(
        LogisticRegression(
            solver="liblinear",
            max_iter=200,
        ),
        scale_numeric=True,
    )

    pipeline.fit(X.iloc[:60], y.iloc[:60])

    probabilities = pipeline.predict_proba(X.iloc[60:])[:, 1]

    assert probabilities.shape == (20,)
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert isinstance(pipeline, Pipeline)


def test_pipeline_handles_unseen_categories_and_missing_values():
    df = make_sample(40)

    X_train = df.drop(columns=["isFraud"])
    y_train = df["isFraud"]

    validation = X_train.iloc[:4].copy()

    validation.loc[validation.index[0], "ProductCD"] = "UNSEEN_PRODUCT"

    validation.loc[validation.index[1], "card1"] = 999999

    validation.loc[validation.index[2], "numeric_signal"] = np.nan

    pipeline = build_fraud_pipeline(
        LogisticRegression(
            solver="liblinear",
            max_iter=200,
        )
    )

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(validation)

    assert probabilities.shape == (4, 2)
    assert np.isfinite(probabilities).all()


def test_validation_transform_does_not_change_training_statistics():
    df = make_sample()

    X_train = df.drop(columns=["isFraud"]).iloc[:60]
    X_validation = df.drop(columns=["isFraud"]).iloc[60:].copy()

    preprocessor = FraudPreprocessor().fit(X_train)

    names_before = preprocessor.get_feature_names_out().copy()

    frequency_maps = preprocessor.transformer_.named_transformers_[
        "high_cardinality"
    ].frequency_maps_

    maps_before = [dict(mapping) for mapping in frequency_maps]

    preprocessor.transform(X_validation)

    np.testing.assert_array_equal(
        names_before,
        preprocessor.get_feature_names_out(),
    )

    assert maps_before == frequency_maps


def test_numeric_scaling_can_be_disabled_for_tree_models():
    X = make_sample().drop(columns=["isFraud"])

    scaled = FraudPreprocessor(scale_numeric=True).fit(X)

    unscaled = FraudPreprocessor(scale_numeric=False).fit(X)

    scaled_numeric_pipeline = scaled.transformer_.named_transformers_["numeric"]

    unscaled_numeric_pipeline = unscaled.transformer_.named_transformers_["numeric"]

    assert "scaler" in scaled_numeric_pipeline.named_steps
    assert "scaler" not in unscaled_numeric_pipeline.named_steps


def test_hist_gradient_boosting_pipeline_supports_dense_output():
    df = make_sample()

    X = df.drop(columns=["isFraud"])
    y = df["isFraud"]

    pipeline = build_fraud_pipeline(
        HistGradientBoostingClassifier(
            max_iter=5,
            min_samples_leaf=5,
        ),
        scale_numeric=False,
        dense_output=True,
    )

    pipeline.fit(X.iloc[:60], y.iloc[:60])

    probabilities = pipeline.predict_proba(X.iloc[60:])

    assert probabilities.shape == (20, 2)
    assert np.isfinite(probabilities).all()


def test_preprocessor_rejects_schema_mismatch_and_invalid_input():
    X = make_sample().drop(columns=["isFraud"])

    preprocessor = FraudPreprocessor().fit(X)

    with pytest.raises(
        ValueError,
        match="Input columns differ",
    ):
        preprocessor.transform(X.drop(columns=["ProductCD"]))

    with pytest.raises(
        TypeError,
        match="pandas DataFrame",
    ):
        FraudPreprocessor().fit([{"numeric_signal": 1.0}])  # type: ignore


def test_preprocessor_returns_sparse_output_with_matching_feature_names():
    X = make_sample().drop(columns=["isFraud"])

    preprocessor = FraudPreprocessor().fit(X)
    transformed = preprocessor.transform(X)

    assert sparse.issparse(transformed)

    assert transformed.shape[1] == len(preprocessor.get_feature_names_out())
