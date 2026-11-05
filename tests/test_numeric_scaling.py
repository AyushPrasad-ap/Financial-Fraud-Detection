import numpy as np
import pandas as pd
import pytest

from data.numeric_scaling import (
    build_numeric_preprocessor,
    infer_numeric_columns,
)


def sample_data():
    return pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "isFraud": [0, 1, 0, 1],
            "TransactionAmt": [10.0, 20.0, np.nan, 40.0],
            "TransactionDT": [100.0, 200.0, 300.0, 400.0],
            "card1": [111, 111, 222, 333],
            "ProductCD": ["W", "C", "W", None],
            "amount_bucket": pd.Categorical(["<10", "10-<50", "missing", "10-<50"]),
            "hist_count": [0.0, 1.0, 2.0, 3.0],
            "all_missing_numeric": [np.nan, np.nan, np.nan, np.nan],
        }
    )


def test_infer_numeric_columns_excludes_metadata_and_categories():
    numeric, all_missing = infer_numeric_columns(sample_data())

    assert "TransactionAmt" in numeric
    assert "TransactionDT" in numeric
    assert "hist_count" in numeric

    assert "card1" not in numeric
    assert "ProductCD" not in numeric
    assert "amount_bucket" not in numeric
    assert "TransactionID" not in numeric
    assert "isFraud" not in numeric

    assert all_missing == ["all_missing_numeric"]


def test_scaled_preprocessor_imputes_and_standardizes():
    df = sample_data()

    preprocessor, columns, all_missing = build_numeric_preprocessor(
        df,
        scale=True,
    )
    transformed = preprocessor.fit_transform(df)

    assert transformed.shape == (len(df), len(columns))
    assert all_missing == ["all_missing_numeric"]

    # Each numeric training column should have approximately zero mean
    # and unit standard deviation after imputation and scaling.
    np.testing.assert_allclose(
        transformed.mean(axis=0),  # type: ignore
        0.0,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        transformed.std(axis=0),  # type: ignore
        1.0,
        atol=1e-10,
    )


def test_unscaled_preprocessor_imputes_without_standardizing():
    df = sample_data()

    preprocessor, columns, _ = build_numeric_preprocessor(
        df,
        scale=False,
    )
    transformed = preprocessor.fit_transform(df)

    amount_index = columns.index("TransactionAmt")

    # Missing amount is replaced by training median, not standardized.
    assert transformed[:, amount_index].min() == 10.0  # type: ignore
    assert transformed[:, amount_index].max() == 40.0  # type: ignore
    assert not np.isclose(
        transformed[:, amount_index].mean(),  # type: ignore
        0.0,
    )


def test_validation_uses_training_scaling_statistics_only():
    train = pd.DataFrame(
        {
            "numeric_feature": [1.0, 2.0, 3.0],
        }
    )
    validation = pd.DataFrame(
        {
            "numeric_feature": [100.0],
        }
    )

    preprocessor, _, _ = build_numeric_preprocessor(
        train,
        scale=True,
    )

    scaled_train = preprocessor.fit_transform(train)
    scaled_validation = preprocessor.transform(validation)

    np.testing.assert_allclose(
        scaled_train.mean(axis=0),  # type: ignore
        [0.0],
        atol=1e-12,
    )

    # Validation is transformed with the training mean and variance.
    assert scaled_validation[0, 0] > 10.0  # type: ignore


def test_numeric_scaling_does_not_modify_input():
    df = sample_data()
    original = df.copy(deep=True)

    preprocessor, _, _ = build_numeric_preprocessor(df)
    preprocessor.fit_transform(df)

    pd.testing.assert_frame_equal(df, original)


def test_train_validation_output_width_is_consistent():
    train = sample_data()
    validation = train.iloc[:2].copy()

    preprocessor, _, _ = build_numeric_preprocessor(train)
    preprocessor.fit(train)

    train_output = preprocessor.transform(train)
    validation_output = preprocessor.transform(validation)

    assert train_output.shape[1] == validation_output.shape[1]
    assert len(preprocessor.get_feature_names_out()) == train_output.shape[1]


def test_scaling_rejects_invalid_input_and_no_numeric_features():
    with pytest.raises(
        TypeError,
        match="train_X must be a pandas DataFrame",
    ):
        infer_numeric_columns([{"x": 1}])  # type: ignore

    with pytest.raises(
        ValueError,
        match="No usable continuous numeric columns",
    ):
        build_numeric_preprocessor(
            pd.DataFrame(
                {
                    "ProductCD": ["W", "C"],
                    "card1": [1, 2],
                }
            )
        )
