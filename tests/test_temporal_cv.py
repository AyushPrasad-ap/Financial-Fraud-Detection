import numpy as np
import pandas as pd
import pytest

from fraud_detection.temporal_cv import make_expanding_time_folds


def make_temporal_sample():
    return pd.DataFrame(
        {
            "TransactionID": np.arange(1, 21),
            "TransactionDT": [
                1,
                1,
                2,
                3,
                3,
                4,
                5,
                6,
                6,
                7,
                8,
                9,
                10,
                10,
                11,
                12,
                13,
                14,
                15,
                15,
            ],
        }
    )


def test_creates_requested_number_of_expanding_folds():
    df = make_temporal_sample()

    folds = make_expanding_time_folds(
        df,
        n_splits=4,
    )

    assert len(folds) == 4

    for train_indices, validation_indices in folds:
        assert len(train_indices) > 0
        assert len(validation_indices) > 0


def test_training_history_expands_across_folds():
    folds = make_expanding_time_folds(
        make_temporal_sample(),
        n_splits=4,
    )

    train_sizes = [len(train_indices) for train_indices, _ in folds]

    assert train_sizes == sorted(train_sizes)
    assert len(set(train_sizes)) == len(train_sizes)


def test_each_fold_is_strictly_chronological():
    df = make_temporal_sample()
    times = df["TransactionDT"].to_numpy()

    folds = make_expanding_time_folds(df)

    for train_indices, validation_indices in folds:
        assert times[train_indices].max() < times[validation_indices].min()


def test_timestamp_batches_are_never_split():
    df = make_temporal_sample()
    times = df["TransactionDT"].to_numpy()

    folds = make_expanding_time_folds(df)

    for train_indices, validation_indices in folds:
        train_times = set(times[train_indices])
        validation_times = set(times[validation_indices])

        assert train_times.isdisjoint(validation_times)

    # Every timestamp group belongs wholly to one of the partitions.
    for timestamp in np.unique(times):
        positions = np.flatnonzero(times == timestamp)

        for train_indices, validation_indices in folds:
            assert not (
                np.isin(positions, train_indices).any()
                and np.isin(positions, validation_indices).any()
            )


def test_validation_blocks_do_not_overlap():
    folds = make_expanding_time_folds(make_temporal_sample())

    validation_blocks = [
        set(validation_indices.tolist()) for _, validation_indices in folds
    ]

    for i in range(len(validation_blocks)):
        for j in range(i + 1, len(validation_blocks)):
            assert validation_blocks[i].isdisjoint(validation_blocks[j])


def test_rejects_unsorted_timestamps():
    df = make_temporal_sample().iloc[::-1].reset_index(drop=True)

    with pytest.raises(
        ValueError,
        match="sorted in ascending order",
    ):
        make_expanding_time_folds(df)


def test_rejects_invalid_or_missing_timestamps():
    df = make_temporal_sample()
    df.loc[0, "TransactionDT"] = np.nan

    with pytest.raises(ValueError, match="finite numeric values"):
        make_expanding_time_folds(df)


def test_rejects_insufficient_unique_timestamps():
    df = pd.DataFrame(
        {
            "TransactionDT": [1, 1, 2],
        }
    )

    with pytest.raises(ValueError, match="Not enough distinct timestamps"):
        make_expanding_time_folds(
            df,
            n_splits=4,
        )


def test_rejects_invalid_split_count_and_input_type():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        make_expanding_time_folds([1, 2, 3])  # type: ignore

    with pytest.raises(ValueError, match="at least 2"):
        make_expanding_time_folds(
            make_temporal_sample(),
            n_splits=1,
        )
