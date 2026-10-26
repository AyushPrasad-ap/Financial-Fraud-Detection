import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from data.categorical_encoding import (
    TrainFrequencyEncoder,
    build_categorical_encoder,
    infer_categorical_columns,
)


def test_frequency_encoder_learns_training_frequencies_including_missing():
    train = pd.DataFrame({"category": ["A", "A", "B", None]})
    encoder = TrainFrequencyEncoder().fit(train)

    actual = encoder.transform(pd.DataFrame({"category": ["A", "B", None]}))
    np.testing.assert_allclose(
        actual[:, 0],
        [0.5, 0.25, 0.25],
    )


def test_frequency_encoder_maps_unseen_category_to_zero():
    encoder = TrainFrequencyEncoder().fit(pd.DataFrame({"category": ["A", "A", "B"]}))

    validation = encoder.transform(pd.DataFrame({"category": ["A", "NEW"]}))
    np.testing.assert_allclose(
        validation[:, 0],
        [2 / 3, 0.0],
    )


def test_frequency_encoder_does_not_update_training_statistics():
    encoder = TrainFrequencyEncoder().fit(pd.DataFrame({"category": ["A", "B"]}))
    before = dict(encoder.frequency_maps_[0])

    encoder.transform(pd.DataFrame({"category": ["A", "A", "A"]}))

    assert encoder.frequency_maps_[0] == before


def test_inference_uses_training_cardinality_and_excludes_metadata():
    train = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "isFraud": [0, 1, 0, 1],
            "TransactionAmt": [10, 20, 30, 40],
            "ProductCD": ["W", "C", "W", None],
            "card1": [1, 2, 3, 4],
            "DeviceType": ["mobile", "mobile", "desktop", None],
            "numeric_feature": [1.0, 2.0, 3.0, 4.0],
        }
    )

    low, high, plan = infer_categorical_columns(
        train,
        low_cardinality_threshold=3,
    )

    assert "ProductCD" in low
    assert "DeviceType" in low
    assert "card1" in high

    assert "TransactionID" not in low + high
    assert "isFraud" not in low + high
    assert "TransactionAmt" not in low + high
    assert "numeric_feature" not in low + high

    assert set(plan["Encoding"]) == {"one_hot", "frequency"}


def test_encoder_handles_missing_and_unseen_categories():
    train = pd.DataFrame(
        {
            "ProductCD": ["W", "C", "W", None],
            "card1": [100, 100, 200, 300],
            "numeric_feature": [1.0, 2.0, 3.0, 4.0],
        }
    )

    encoder, plan = build_categorical_encoder(
        train,
        low_cardinality_threshold=2,
    )
    encoded_train = encoder.fit_transform(train)

    validation = pd.DataFrame(
        {
            "ProductCD": ["NEW", None],
            "card1": [999, 100],
            "numeric_feature": [5.0, 6.0],
        }
    )
    encoded_validation = encoder.transform(validation)

    assert encoded_train.shape[0] == len(train)
    assert encoded_validation.shape[0] == len(validation)
    assert encoded_validation.shape[1] == encoded_train.shape[1]
    assert sparse.issparse(encoded_train)
    assert len(encoder.get_feature_names_out()) == encoded_train.shape[1]
    assert set(plan["Encoding"]) == {"one_hot", "frequency"}

    names = encoder.get_feature_names_out().astype(str)
    product_cols = [
        i for i, name in enumerate(names) if name.startswith("onehot__ProductCD_")
    ]
    assert product_cols

    # The unseen ProductCD category produces no active one-hot indicator.
    assert encoded_validation[0, product_cols].sum() == 0  # type: ignore

    # An unseen card1 value has frequency zero; known card1=100 has 0.5.
    freq_col = list(names).index("frequency__card1_frequency_encoded")
    np.testing.assert_allclose(
        encoded_validation[:, freq_col].toarray().ravel(),  # type: ignore
        [0.0, 0.5],
    )


def test_encoder_fits_on_training_and_transforms_unseen_validation_values():
    train = pd.DataFrame(
        {
            "ProductCD": ["W", "C", "W"],
            "card1": [1, 2, 3],
        }
    )

    encoder, _ = build_categorical_encoder(
        train,
        low_cardinality_threshold=2,
    )
    encoder.fit(train)

    validation = pd.DataFrame(
        {
            "ProductCD": ["NEW"],
            "card1": [999],
        }
    )
    transformed = encoder.transform(validation)
    names = encoder.get_feature_names_out().astype(str)

    product_cols = [
        i for i, name in enumerate(names) if name.startswith("onehot__ProductCD_")
    ]
    freq_col = list(names).index("frequency__card1_frequency_encoded")

    assert transformed[0, product_cols].sum() == 0  # type: ignore
    assert transformed[0, freq_col] == 0.0  # type: ignore


def test_encoder_rejects_invalid_inputs():
    with pytest.raises(
        TypeError,
        match="train_X must be a pandas DataFrame",
    ):
        infer_categorical_columns([{"ProductCD": "W"}])  # type: ignore

    with pytest.raises(
        ValueError,
        match="No categorical predictor columns",
    ):
        build_categorical_encoder(pd.DataFrame({"TransactionAmt": [1.0, 2.0]}))

    with pytest.raises(
        ValueError,
        match="low_cardinality_threshold",
    ):
        infer_categorical_columns(
            pd.DataFrame({"ProductCD": ["W"]}),
            low_cardinality_threshold=0,
        )


def test_frequency_encoder_rejects_empty_or_mismatched_columns():
    with pytest.raises(
        ValueError,
        match="empty dataset",
    ):
        TrainFrequencyEncoder().fit(pd.DataFrame({"category": []}))

    encoder = TrainFrequencyEncoder().fit(pd.DataFrame({"category": ["A"]}))

    with pytest.raises(
        ValueError,
        match="differ from fit columns",
    ):
        encoder.transform(pd.DataFrame({"different": ["A"]}))


def test_cardinality_plan_is_not_affected_by_validation_categories():
    train = pd.DataFrame({"ProductCD": ["W", "C", "W", "C"]})
    validation = pd.DataFrame({"ProductCD": [f"new_{i}" for i in range(100)]})

    low, high, plan = infer_categorical_columns(
        train,
        low_cardinality_threshold=5,
    )

    assert low == ["ProductCD"]
    assert high == []
    assert (
        plan.loc[
            plan["Feature"] == "ProductCD",
            "TrainUniqueNonMissing",
        ].iloc[0]
        == 2
    )

    # Validation values are deliberately not used to infer cardinality.
    assert validation["ProductCD"].nunique() == 100
