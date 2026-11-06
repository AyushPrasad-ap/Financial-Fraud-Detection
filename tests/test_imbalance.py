import numpy as np
import pytest

from data.imbalance import (
    compute_scale_pos_weight,
    random_undersample_indices,
)


def test_random_undersampling_produces_balanced_training_data():
    y = np.array([0] * 8 + [1] * 2)

    indices = random_undersample_indices(
        y,
        majority_to_minority_ratio=1.0,
        random_state=42,
    )

    sampled = y[indices]

    assert np.sum(sampled == 0) == 2
    assert np.sum(sampled == 1) == 2
    assert len(indices) == 4


def test_random_undersampling_supports_custom_ratio():
    y = np.array([0] * 10 + [1] * 2)

    indices = random_undersample_indices(
        y,
        majority_to_minority_ratio=2.0,
        random_state=42,
    )

    sampled = y[indices]

    assert np.sum(sampled == 0) == 4
    assert np.sum(sampled == 1) == 2


def test_random_undersampling_retains_all_minority_rows():
    y = np.array([0] * 20 + [1] * 3)

    indices = random_undersample_indices(y)

    assert set(np.flatnonzero(y == 1)).issubset(set(indices))
    assert np.all(np.diff(indices) >= 0)


def test_random_undersampling_is_reproducible():
    y = np.array([0] * 20 + [1] * 4)

    first = random_undersample_indices(y, random_state=42)
    second = random_undersample_indices(y, random_state=42)

    np.testing.assert_array_equal(first, second)


def test_random_undersampling_does_not_modify_original_labels():
    y = np.array([0] * 10 + [1] * 2)
    original = y.copy()

    random_undersample_indices(y)

    np.testing.assert_array_equal(y, original)


def test_compute_scale_pos_weight_returns_negative_positive_ratio():
    y = np.array([0] * 90 + [1] * 10)

    result = compute_scale_pos_weight(y)

    assert result == pytest.approx(9.0)


def test_imbalance_utilities_reject_invalid_inputs():
    with pytest.raises(ValueError, match="Exactly two target classes"):
        random_undersample_indices(np.array([0, 0, 0]))

    with pytest.raises(ValueError, match="Exactly two target classes"):
        compute_scale_pos_weight(np.array([0, 1, 2]))

    with pytest.raises(ValueError, match="positive finite number"):
        random_undersample_indices(
            np.array([0, 0, 1]),
            majority_to_minority_ratio=0,
        )

    with pytest.raises(ValueError, match="missing labels"):
        random_undersample_indices(np.array([0, 1, np.nan]))


def test_random_undersampling_leaves_already_balanced_data_unchanged():
    y = np.array([0, 1, 0, 1])

    indices = random_undersample_indices(y)

    np.testing.assert_array_equal(
        indices,
        np.arange(len(y)),
    )
