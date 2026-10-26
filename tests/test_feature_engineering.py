import math

import numpy as np
import pandas as pd
import pytest

from data.feature_engineering import (
    add_amount_features,
    add_categorical_combinations,
    add_frequency_features,
    add_historical_features,
    add_missingness_features,
    add_time_features,
)


def test_add_time_features_expected_values_and_boundaries():
    df = pd.DataFrame(
        {
            "TransactionDT": [
                0,
                3_599,
                3_600,
                21_599,
                21_600,
                43_200,
                64_800,
                86_400,
                90_000,
            ]
        }
    )
    result = add_time_features(df)
    assert result["elapsed_day"].tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 1]
    assert result["elapsed_hour"].tolist() == [0, 0, 1, 5, 6, 12, 18, 0, 1]
    assert result["time_bucket"].astype(str).tolist() == [
        "00-05",
        "00-05",
        "00-05",
        "00-05",
        "06-11",
        "12-17",
        "18-23",
        "00-05",
        "00-05",
    ]


def test_add_time_features_preserves_original_dataframe_and_columns():
    df = pd.DataFrame({"TransactionDT": [86_400, 172_800], "isFraud": [0, 1]})
    original = df.copy(deep=True)
    result = add_time_features(df)
    pd.testing.assert_frame_equal(df, original)
    assert {
        "TransactionDT",
        "isFraud",
        "elapsed_day",
        "elapsed_hour",
        "time_bucket",
    }.issubset(result.columns)
    assert result["isFraud"].tolist() == [0, 1]


def test_add_time_features_supports_custom_timestamp_column():
    result = add_time_features(
        pd.DataFrame({"elapsed_seconds": [7_200]}), "elapsed_seconds"
    )
    assert result.loc[0, "elapsed_hour"] == 2
    assert result.loc[0, "time_bucket"] == "00-05"


@pytest.mark.parametrize("values", [[None], [float("inf")], [-1], ["not-a-time"]])
def test_add_time_features_rejects_invalid_timestamps(values):
    with pytest.raises(ValueError):
        add_time_features(pd.DataFrame({"TransactionDT": values}))


def test_add_time_features_rejects_missing_column():
    with pytest.raises(ValueError, match="Missing required timestamp column"):
        add_time_features(pd.DataFrame({"other": [1]}))


def test_add_time_features_rejects_non_dataframe():
    with pytest.raises(TypeError, match="df must be a pandas DataFrame"):
        add_time_features([86_400])  # type: ignore


def test_add_amount_features_log_and_decimal_values():
    df = pd.DataFrame({"TransactionAmt": [0.0, 1.0, 12.345, 12.5, -7.257]})
    result = add_amount_features(df)
    assert result.loc[0, "log_transaction_amount"] == 0.0
    assert math.isclose(
        result.loc[1, "log_transaction_amount"],  # type: ignore
        math.log(2),
        rel_tol=1e-12,
    )
    assert result["amount_decimal_part"].tolist() == [0.0, 0.0, 0.345, 0.5, 0.257]
    assert pd.isna(result.loc[4, "log_transaction_amount"])


def test_add_amount_features_bucket_boundaries():
    amounts = [0, 9.99, 10, 49.99, 50, 99.99, 100, 499.99, 500, 999.99, 1000]
    result = add_amount_features(pd.DataFrame({"TransactionAmt": amounts}))
    assert result["amount_bucket"].astype(str).tolist() == [
        "<10",
        "<10",
        "10-<50",
        "10-<50",
        "50-<100",
        "50-<100",
        "100-<500",
        "100-<500",
        "500-<1000",
        "500-<1000",
        "1000+",
    ]


def test_add_amount_features_explicit_negative_and_missing_handling():
    result = add_amount_features(pd.DataFrame({"TransactionAmt": [-12.5, None]}))
    assert result["amount_bucket"].astype(str).tolist() == ["negative", "missing"]
    assert pd.isna(result.loc[0, "log_transaction_amount"])
    assert result.loc[0, "amount_decimal_part"] == 0.5
    assert pd.isna(result.loc[1, "log_transaction_amount"])
    assert pd.isna(result.loc[1, "amount_decimal_part"])


def test_add_amount_features_preserves_input_and_other_columns():
    df = pd.DataFrame({"TransactionAmt": [25.5, 70], "isFraud": [0, 1]})
    original = df.copy(deep=True)
    result = add_amount_features(df)
    pd.testing.assert_frame_equal(df, original)
    assert result["isFraud"].tolist() == [0, 1]
    assert {
        "TransactionAmt",
        "isFraud",
        "log_transaction_amount",
        "amount_decimal_part",
        "amount_bucket",
    }.issubset(result.columns)


def test_add_amount_features_supports_custom_amount_column():
    result = add_amount_features(
        pd.DataFrame({"amount": [15.5]}), amount_column="amount"
    )
    assert result.loc[0, "amount_bucket"] == "10-<50"
    assert result.loc[0, "amount_decimal_part"] == 0.5


def test_add_amount_features_rejects_missing_column():
    with pytest.raises(ValueError, match="Missing required amount column"):
        add_amount_features(pd.DataFrame({"other": [10]}))


@pytest.mark.parametrize("values", [["not-an-amount"], [float("inf")], [float("-inf")]])
def test_add_amount_features_rejects_invalid_values(values):
    with pytest.raises(ValueError):
        add_amount_features(pd.DataFrame({"TransactionAmt": values}))


def test_add_amount_features_output_bucket_is_ordered_categorical():
    result = add_amount_features(pd.DataFrame({"TransactionAmt": [25, None, -1, 1000]}))
    assert isinstance(result["amount_bucket"].dtype, pd.CategoricalDtype)
    assert result["amount_bucket"].cat.ordered is True
    assert result["amount_bucket"].cat.categories.tolist() == [
        "negative",
        "<10",
        "10-<50",
        "50-<100",
        "100-<500",
        "500-<1000",
        "1000+",
        "missing",
    ]


def test_add_missingness_features_expected_counts():
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3],
            "TransactionDT": [100, 200, 300],
            "isFraud": [0, 1, 0],
            "TransactionAmt": [10.0, np.nan, 20.0],
            "id_01": [np.nan, 1.0, np.nan],
            "id_02": [np.nan, np.nan, 5.0],
            "card1": [np.nan, 1.0, 2.0],
            "card2": [1.0, np.nan, 2.0],
            "P_emaildomain": [np.nan, "gmail.com", "yahoo.com"],
        }
    )

    result = add_missingness_features(df)

    assert result["num_missing_features"].tolist() == [4, 3, 1]
    assert result["identity_available"].tolist() == [0, 1, 1]
    assert result["num_missing_identity_features"].tolist() == [2, 1, 1]
    assert result["num_missing_card_features"].tolist() == [1, 1, 0]


def test_add_missingness_features_preserves_input_and_target():
    df = pd.DataFrame(
        {
            "TransactionID": [1],
            "isFraud": [1],
            "id_01": [None],
            "card1": [2],
        }
    )
    original = df.copy(deep=True)

    result = add_missingness_features(df)

    pd.testing.assert_frame_equal(df, original)
    assert result["isFraud"].tolist() == [1]
    assert result["num_missing_features"].tolist() == [1]


def test_add_missingness_features_excludes_phase_81_and_82_features():
    df = pd.DataFrame(
        {
            "TransactionID": [1],
            "TransactionDT": [86_400],
            "isFraud": [0],
            "TransactionAmt": [None],
            "card1": [None],
            "id_01": [1.0],
        }
    )

    with_time = add_time_features(df)
    with_amount = add_amount_features(with_time)
    result = add_missingness_features(with_amount)

    # Only the missing raw values in TransactionAmt and card1 are counted.
    assert result["num_missing_features"].tolist() == [2]


def test_add_missingness_features_without_identity_or_card_columns():
    df = pd.DataFrame(
        {
            "TransactionID": [1],
            "TransactionDT": [10],
            "isFraud": [0],
            "value": [None],
        }
    )

    result = add_missingness_features(df)

    assert result["num_missing_features"].tolist() == [1]
    assert result["identity_available"].tolist() == [0]
    assert result["num_missing_identity_features"].tolist() == [0]
    assert result["num_missing_card_features"].tolist() == [0]


def test_add_missingness_features_supports_custom_metadata_columns():
    df = pd.DataFrame(
        {
            "id": [1],
            "elapsed": [2],
            "target": [0],
            "value": [None],
        }
    )

    result = add_missingness_features(
        df,
        target_column="target",
        transaction_id_column="id",
        timestamp_column="elapsed",
    )

    assert result["num_missing_features"].tolist() == [1]


def test_add_missingness_features_rejects_non_dataframe():
    with pytest.raises(TypeError, match="df must be a pandas DataFrame"):
        add_missingness_features([{"id_01": None}])  # type: ignore


def make_frequency_sample():
    return pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5, 6, 7],
            "TransactionDT": [10, 10, 20, 30, 30, 40, 40],
            "isFraud": [0, 1, 0, 0, 1, 0, 1],
            "card1": [111, 111, 111, 222, 111, 111, np.nan],
            "P_emaildomain": [
                "a.com",
                "a.com",
                "a.com",
                "b.com",
                "a.com",
                "a.com",
                None,
            ],
            "DeviceType": [
                "mobile",
                "mobile",
                "desktop",
                "mobile",
                None,
                "mobile",
                "mobile",
            ],
            "DeviceInfo": [
                "phone-a",
                "phone-a",
                "phone-b",
                "phone-a",
                "phone-a",
                None,
                "phone-a",
            ],
        }
    )


def test_frequency_features_use_only_strictly_past_transactions():
    df = make_frequency_sample()
    result = add_frequency_features(df)

    # Both transactions at time 10 have no past history.
    assert result.loc[0, "card1_past_frequency"] == 0
    assert result.loc[1, "card1_past_frequency"] == 0
    assert result.loc[0, "DeviceType_past_count"] == 0

    # At time 20, both earlier transactions used card1=111.
    assert result.loc[2, "card1_past_frequency"] == 1.0

    # At time 30, category 222 has never appeared before.
    assert result.loc[3, "card1_past_frequency"] == 0.0

    # The two time-30 transactions do not count one another.
    assert result.loc[4, "DeviceInfo_past_count"] == 2
    assert np.isclose(
        result.loc[4, "DeviceInfo_past_frequency"],  # type: ignore
        2 / 3,
    )

    # At time 40, four of the five earlier transactions used card1=111.
    assert np.isclose(
        result.loc[5, "card1_past_frequency"],  # type: ignore
        4 / 5,
    )


def test_frequency_features_for_device_categories():
    result = add_frequency_features(make_frequency_sample())

    assert result.loc[3, "DeviceType_past_count"] == 2
    assert np.isclose(
        result.loc[3, "DeviceType_past_frequency"],  # type: ignore
        2 / 3,
    )

    # At time 40, only three of the five earlier transactions used mobile.
    assert result.loc[5, "DeviceType_past_count"] == 3
    assert np.isclose(
        result.loc[5, "DeviceType_past_frequency"],  # type: ignore
        3 / 5,
    )

    # phone-a appeared four times before time 40.
    assert result.loc[6, "DeviceInfo_past_count"] == 4
    assert np.isclose(
        result.loc[6, "DeviceInfo_past_frequency"],  # type: ignore
        4 / 5,
    )


def test_frequency_features_keep_missing_categories_missing():
    result = add_frequency_features(make_frequency_sample())

    assert pd.isna(result.loc[6, "card1_past_frequency"])
    assert pd.isna(result.loc[6, "P_emaildomain_past_frequency"])
    assert pd.isna(result.loc[4, "DeviceType_past_count"])
    assert pd.isna(result.loc[4, "DeviceType_past_frequency"])
    assert pd.isna(result.loc[5, "DeviceInfo_past_count"])
    assert pd.isna(result.loc[5, "DeviceInfo_past_frequency"])


def test_frequency_features_do_not_depend_on_target_values():
    df = make_frequency_sample()
    original_result = add_frequency_features(df)

    changed = df.copy()
    changed["isFraud"] = 1 - changed["isFraud"]
    changed_result = add_frequency_features(changed)

    feature_columns = [
        "card1_past_frequency",
        "P_emaildomain_past_frequency",
        "DeviceType_past_count",
        "DeviceType_past_frequency",
        "DeviceInfo_past_count",
        "DeviceInfo_past_frequency",
    ]

    pd.testing.assert_frame_equal(
        original_result[feature_columns],
        changed_result[feature_columns],
    )


def test_future_rows_do_not_change_existing_frequency_features():
    df = make_frequency_sample()
    original_result = add_frequency_features(df)

    future = pd.DataFrame(
        {
            "TransactionID": [8],
            "TransactionDT": [50],
            "isFraud": [1],
            "card1": [111],
            "P_emaildomain": ["a.com"],
            "DeviceType": ["mobile"],
            "DeviceInfo": ["phone-a"],
        }
    )

    extended_result = add_frequency_features(pd.concat([df, future], ignore_index=True))

    feature_columns = [
        "card1_past_frequency",
        "P_emaildomain_past_frequency",
        "DeviceType_past_count",
        "DeviceType_past_frequency",
        "DeviceInfo_past_count",
        "DeviceInfo_past_frequency",
    ]

    pd.testing.assert_frame_equal(
        original_result[feature_columns],
        extended_result.iloc[: len(df)][feature_columns],
    )


def test_frequency_features_preserve_input_order_and_index():
    df = make_frequency_sample().iloc[[5, 0, 3, 1, 6, 2, 4]].copy()
    df.index = [3, 2, 2, 5, 5, 1, 0]
    original = df.copy(deep=True)

    result = add_frequency_features(df)

    pd.testing.assert_frame_equal(df, original)
    assert result["TransactionID"].equals(df["TransactionID"])
    assert result.index.equals(df.index)


def test_frequency_features_skip_unavailable_source_columns():
    df = pd.DataFrame(
        {
            "TransactionDT": [10, 20],
            "value": [1, 2],
        }
    )

    result = add_frequency_features(df)

    assert "card1_past_frequency" not in result.columns
    assert "P_emaildomain_past_frequency" not in result.columns
    assert "DeviceType_past_frequency" not in result.columns
    assert "DeviceInfo_past_frequency" not in result.columns


def test_frequency_features_require_timestamp_column():
    df = pd.DataFrame({"card1": [111, 111]})

    with pytest.raises(
        ValueError,
        match="Missing required timestamp column",
    ):
        add_frequency_features(df)


@pytest.mark.parametrize("bad_time", [np.nan, np.inf, -1])
def test_frequency_features_reject_invalid_timestamps(bad_time):
    df = pd.DataFrame(
        {
            "TransactionDT": [10, bad_time],
            "card1": [111, 111],
        }
    )

    with pytest.raises(ValueError):
        add_frequency_features(df)


def test_frequency_features_reject_non_dataframe():
    with pytest.raises(
        TypeError,
        match="df must be a pandas DataFrame",
    ):
        add_frequency_features([{"TransactionDT": 10, "card1": 111}])  # type: ignore


def make_categorical_combination_sample():
    return pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [10, 20, 30, 40],
            "isFraud": [0, 1, 0, 1],
            "card1": [111.0, 111.0, np.nan, 222.0],
            "addr1": [10.0, np.nan, 20.0, 10.0],
            "P_emaildomain": [
                "a.com",
                "b.com",
                "a.com",
                None,
            ],
            "ProductCD": ["W", "C", "W", "R"],
            "DeviceType": [
                "mobile",
                None,
                "desktop",
                "mobile",
            ],
            "DeviceInfo": [
                "phone-a",
                "phone-b",
                None,
                "phone-a",
            ],
        }
    )


def test_categorical_combinations_create_four_selected_features():
    df = make_categorical_combination_sample()
    result = add_categorical_combinations(df)

    assert result["card1_addr1"].tolist() == [
        "111.0::10.0",
        "111.0::<MISSING>",
        "<MISSING>::20.0",
        "222.0::10.0",
    ]

    assert result["card1_email_domain"].tolist() == [
        "111.0::a.com",
        "111.0::b.com",
        "<MISSING>::a.com",
        "222.0::<MISSING>",
    ]

    assert result["card1_product"].tolist() == [
        "111.0::W",
        "111.0::C",
        "<MISSING>::W",
        "222.0::R",
    ]

    assert result["device_product"].tolist() == [
        "mobile::phone-a::W",
        "<MISSING>::phone-b::C",
        "desktop::<MISSING>::W",
        "mobile::phone-a::R",
    ]


def test_categorical_combinations_preserve_input_and_target():
    df = make_categorical_combination_sample()
    original = df.copy(deep=True)

    result = add_categorical_combinations(df)

    pd.testing.assert_frame_equal(df, original)
    assert result["isFraud"].equals(df["isFraud"])
    assert len(result) == len(df)


def test_categorical_combinations_are_independent_of_target_values():
    df = make_categorical_combination_sample()

    changed = df.copy()
    changed["isFraud"] = 1 - changed["isFraud"]

    first = add_categorical_combinations(df)
    second = add_categorical_combinations(changed)

    features = [
        "card1_addr1",
        "card1_email_domain",
        "card1_product",
        "device_product",
    ]

    pd.testing.assert_frame_equal(
        first[features],
        second[features],
    )


def test_categorical_combinations_skip_missing_source_columns():
    df = pd.DataFrame(
        {
            "card1": [111.0],
            "addr1": [10.0],
            "ProductCD": ["W"],
        }
    )

    result = add_categorical_combinations(df)

    assert "card1_addr1" in result.columns
    assert "card1_product" in result.columns

    assert "card1_email_domain" not in result.columns
    assert "device_product" not in result.columns


def test_categorical_combinations_handle_all_missing_components():
    df = pd.DataFrame(
        {
            "card1": [np.nan],
            "addr1": [np.nan],
            "P_emaildomain": [None],
            "ProductCD": [None],
            "DeviceType": [None],
            "DeviceInfo": [None],
        }
    )

    result = add_categorical_combinations(df)

    assert result.loc[0, "card1_addr1"] == ("<MISSING>::<MISSING>")
    assert result.loc[0, "card1_email_domain"] == ("<MISSING>::<MISSING>")
    assert result.loc[0, "card1_product"] == ("<MISSING>::<MISSING>")
    assert result.loc[0, "device_product"] == ("<MISSING>::<MISSING>::<MISSING>")


def test_categorical_combinations_preserve_duplicate_index_and_order():
    df = make_categorical_combination_sample().iloc[[3, 0, 2, 1]].copy()

    df.index = [2, 2, 1, 1]

    result = add_categorical_combinations(df)

    assert result.index.equals(df.index)
    assert result["TransactionID"].tolist() == [4, 1, 3, 2]

    assert result["card1_product"].tolist() == [
        "222.0::R",
        "111.0::W",
        "<MISSING>::W",
        "111.0::C",
    ]


def test_categorical_combinations_can_be_applied_twice():
    df = make_categorical_combination_sample()

    once = add_categorical_combinations(df)
    twice = add_categorical_combinations(once)

    features = [
        "card1_addr1",
        "card1_email_domain",
        "card1_product",
        "device_product",
    ]

    pd.testing.assert_frame_equal(
        once[features],
        twice[features],
    )


def test_categorical_combinations_reject_non_dataframe():
    with pytest.raises(
        TypeError,
        match="df must be a pandas DataFrame",
    ):
        add_categorical_combinations([{"card1": 111}])  # type: ignore


def make_historical_sample():
    return pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5, 6, 7],
            "TransactionDT": [10, 10, 20, 30, 30, 86_430, 86_440],
            "TransactionAmt": [
                100.0,
                200.0,
                50.0,
                25.0,
                75.0,
                10.0,
                np.nan,
            ],
            "isFraud": [0, 1, 0, 0, 1, 0, 1],
            "card1": [111, 111, 111, 222, 111, 111, 111],
            "addr1": [1, 1, 1, 2, 1, 1, 1],
            "P_emaildomain": [
                "a.com",
                "a.com",
                "a.com",
                "b.com",
                "a.com",
                "a.com",
                "a.com",
            ],
            "DeviceType": [
                "mobile",
                "mobile",
                "mobile",
                None,
                "mobile",
                "mobile",
                None,
            ],
            "DeviceInfo": [
                "phone-a",
                "phone-a",
                "phone-a",
                "phone-b",
                "phone-a",
                "phone-a",
                "phone-a",
            ],
        }
    )


def test_historical_features_create_20_features_for_all_four_proxies():
    result = add_historical_features(make_historical_sample())

    expected = []
    for prefix in ("card1", "card1_addr1", "device", "email_domain"):
        expected.extend(
            [
                f"{prefix}_prev_txn_count",
                f"{prefix}_prev_avg_amount",
                f"{prefix}_prev_max_amount",
                f"{prefix}_seconds_since_prev",
                f"{prefix}_prev_txn_count_24h",
            ]
        )

    assert set(expected).issubset(result.columns)


def test_historical_features_exclude_same_timestamp_batch():
    result = add_historical_features(make_historical_sample())

    # The first two transactions share card1 and timestamp 10.
    # Neither transaction can see the other.
    assert result.loc[0, "card1_prev_txn_count"] == 0
    assert result.loc[1, "card1_prev_txn_count"] == 0
    assert result.loc[0, "card1_prev_txn_count_24h"] == 0

    # At time 30, the card1=111 transaction sees the two rows at
    # time 10 and the single row at time 20.
    assert result.loc[4, "card1_prev_txn_count"] == 3
    assert result.loc[4, "card1_prev_avg_amount"] == pytest.approx((100 + 200 + 50) / 3)
    assert result.loc[4, "card1_prev_max_amount"] == 200
    assert result.loc[4, "card1_prev_txn_count_24h"] == 3


def test_historical_features_24_hour_window_includes_left_boundary():
    result = add_historical_features(make_historical_sample())

    # Time 30 is exactly 86,400 seconds before time 86,430.
    # The left edge of the 24-hour window is inclusive.
    assert result.loc[5, "card1_prev_txn_count_24h"] == 1
    assert result.loc[5, "card1_prev_txn_count"] == 4

    # At time 86,440, the time-30 event is outside the window,
    # while the transaction at time 86,430 remains inside it.
    assert result.loc[6, "card1_prev_txn_count"] == 5
    assert result.loc[6, "card1_prev_txn_count_24h"] == 1


def test_historical_features_calculate_entity_specific_history():
    result = add_historical_features(make_historical_sample())

    # card1=222 and card1+addr1=(222, 2) are first seen at time 30.
    assert result.loc[3, "card1_prev_txn_count"] == 0
    assert result.loc[3, "card1_addr1_prev_txn_count"] == 0

    # phone-b is the first occurrence of this device key.
    assert result.loc[3, "device_prev_txn_count"] == 0
    assert result.loc[3, "device_prev_txn_count_24h"] == 0

    # The email domain b.com is also new at time 30.
    assert result.loc[3, "email_domain_prev_txn_count"] == 0


def test_historical_features_ignore_missing_amounts_in_average_and_max():
    result = add_historical_features(make_historical_sample())

    # The last row has a missing current amount but is still a transaction.
    # Its history has five earlier card1=111 transactions with valid amounts.
    assert result.loc[6, "card1_prev_txn_count"] == 5
    assert result.loc[6, "card1_prev_avg_amount"] == pytest.approx(
        (100 + 200 + 50 + 75 + 10) / 5
    )
    assert result.loc[6, "card1_prev_max_amount"] == 200
    assert result.loc[6, "card1_seconds_since_prev"] == 10


def test_historical_features_preserve_input_order_index_and_values():
    df = make_historical_sample().iloc[[6, 0, 3, 1, 5, 2, 4]].copy()
    df.index = [3, 2, 2, 5, 5, 1, 0]
    original = df.copy(deep=True)

    result = add_historical_features(df)

    pd.testing.assert_frame_equal(df, original)
    assert result.index.equals(df.index)
    assert result["TransactionID"].equals(df["TransactionID"])


def test_historical_features_are_independent_of_target_values():
    df = make_historical_sample()
    original = add_historical_features(df)

    changed = df.copy()
    changed["isFraud"] = 1 - changed["isFraud"]
    changed_result = add_historical_features(changed)

    feature_columns = [
        column
        for column in original.columns
        if "_prev_" in column or "_seconds_since_prev" in column
    ]

    pd.testing.assert_frame_equal(
        original[feature_columns],
        changed_result[feature_columns],
    )


def test_historical_features_are_invariant_to_future_rows():
    df = make_historical_sample()
    original = add_historical_features(df)

    future = pd.DataFrame(
        {
            "TransactionID": [8],
            "TransactionDT": [100_000],
            "TransactionAmt": [9_999.0],
            "isFraud": [1],
            "card1": [111],
            "addr1": [1],
            "P_emaildomain": ["a.com"],
            "DeviceType": ["mobile"],
            "DeviceInfo": ["phone-a"],
        }
    )

    extended = add_historical_features(pd.concat([df, future], ignore_index=True))

    feature_columns = [
        column
        for column in original.columns
        if "_prev_" in column or "_seconds_since_prev" in column
    ]

    pd.testing.assert_frame_equal(
        original[feature_columns],
        extended.loc[: len(df) - 1, feature_columns],
    )


def test_historical_features_skip_proxies_without_required_columns():
    df = pd.DataFrame(
        {
            "TransactionDT": [10, 20],
            "TransactionAmt": [5.0, 6.0],
            "card1": [1, 1],
        }
    )

    result = add_historical_features(df)

    assert "card1_prev_txn_count" in result.columns
    assert "card1_addr1_prev_txn_count" not in result.columns
    assert "device_prev_txn_count" not in result.columns
    assert "email_domain_prev_txn_count" not in result.columns


@pytest.mark.parametrize("bad_time", [np.nan, np.inf, -1, "bad"])
def test_historical_features_reject_invalid_timestamps(bad_time):
    df = make_historical_sample().iloc[:1].copy()
    df["TransactionDT"] = df["TransactionDT"].astype(object)
    df.loc[df.index[0], "TransactionDT"] = bad_time

    with pytest.raises(ValueError):
        add_historical_features(df)


def test_historical_features_reject_non_numeric_or_infinite_amounts():
    df = make_historical_sample().iloc[:1].copy()
    df["TransactionAmt"] = df["TransactionAmt"].astype(object)
    df.loc[df.index[0], "TransactionAmt"] = "not-an-amount"

    with pytest.raises(
        ValueError,
        match="TransactionAmt must contain numeric values",
    ):
        add_historical_features(df)

    df = make_historical_sample().iloc[:1].copy()
    df.loc[df.index[0], "TransactionAmt"] = np.inf

    with pytest.raises(
        ValueError,
        match="TransactionAmt must contain finite values",
    ):
        add_historical_features(df)


def test_historical_features_reject_missing_columns_and_bad_input():
    with pytest.raises(
        TypeError,
        match="df must be a pandas DataFrame",
    ):
        add_historical_features([{"TransactionDT": 1, "TransactionAmt": 2}])  # type: ignore

    with pytest.raises(
        ValueError,
        match="Missing required timestamp column",
    ):
        add_historical_features(pd.DataFrame({"TransactionAmt": [1]}))

    with pytest.raises(
        ValueError,
        match="Missing required amount column",
    ):
        add_historical_features(pd.DataFrame({"TransactionDT": [1]}))
