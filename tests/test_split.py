import pandas as pd
import pytest

from data.split import split_dataframe_chronologically


def make_sample_df(n_rows: int = 20) -> pd.DataFrame:
    """Create intentionally unsorted transaction-like sample data."""
    return pd.DataFrame(
        {
            "TransactionID": range(100, 100 + n_rows),
            "TransactionDT": list(range(n_rows - 1, -1, -1)),
            "isFraud": [int(i % 5 == 0) for i in range(n_rows)],
            "value": range(n_rows),
        }
    )


def test_split_ratios_and_chronological_order() -> None:
    splits = split_dataframe_chronologically(make_sample_df())

    assert len(splits["train"]) == 14
    assert len(splits["validation"]) == 3
    assert len(splits["test"]) == 3

    for split_df in splits.values():
        assert split_df["TransactionDT"].is_monotonic_increasing

    assert splits["train"]["TransactionDT"].max() < splits["validation"]["TransactionDT"].min()
    assert splits["validation"]["TransactionDT"].max() < splits["test"]["TransactionDT"].min()


def test_split_preserves_all_rows_without_overlap() -> None:
    sample = make_sample_df()
    splits = split_dataframe_chronologically(sample)

    combined_ids = pd.concat(
        [split_df["TransactionID"] for split_df in splits.values()],
        ignore_index=True,
    )

    assert len(combined_ids) == len(sample)
    assert combined_ids.nunique() == len(sample)


def test_missing_required_column_raises_value_error() -> None:
    sample = make_sample_df().drop(columns="TransactionDT")

    with pytest.raises(ValueError, match="Missing required columns"):
        split_dataframe_chronologically(sample)


def test_missing_transaction_time_raises_value_error() -> None:
    sample = make_sample_df()
    sample.loc[0, "TransactionDT"] = None

    with pytest.raises(ValueError, match="TransactionDT contains missing values"):
        split_dataframe_chronologically(sample)


def test_duplicate_transaction_id_raises_value_error() -> None:
    sample = make_sample_df()
    sample.loc[1, "TransactionID"] = sample.loc[0, "TransactionID"]

    with pytest.raises(ValueError, match="TransactionID is not unique"):
        split_dataframe_chronologically(sample)


def test_empty_dataset_raises_value_error() -> None:
    sample = make_sample_df().iloc[:0]

    with pytest.raises(ValueError, match="empty dataset"):
        split_dataframe_chronologically(sample)
