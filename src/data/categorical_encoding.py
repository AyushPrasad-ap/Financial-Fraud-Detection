"""Train-fitted categorical encoders for the fraud detection project."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from numbers import Real

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted

METADATA_COLUMNS = {
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "TransactionAmt",
}

# These fields may be stored as numbers but should be treated as categories.
NUMERIC_CATEGORICAL_COLUMNS = {
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    *(f"M{i}" for i in range(1, 10)),
}

_MISSING_KEY = ("__MISSING_CATEGORY__",)


def _is_missing(value: object) -> bool:
    """Return whether a scalar category value is missing."""
    try:
        missing = pd.isna(value)  # type: ignore
    except (TypeError, ValueError):
        return False

    return isinstance(missing, (bool, np.bool_)) and bool(missing)


def _category_key(value: object) -> tuple[object, ...]:
    """Normalize scalar values while keeping missing values distinct."""
    if _is_missing(value):
        return _MISSING_KEY

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, Real) and not isinstance(value, bool):
        return ("number", float(value))

    return ("value", type(value).__name__, str(value))


def _category_label(value: object) -> str:
    """Create a stable string representation for one-hot encoding."""
    key = _category_key(value)

    if key == _MISSING_KEY:
        return "__MISSING_CATEGORY__"

    if key[0] == "number":
        return f"number::{float(key[1]):.17g}"  # type: ignore

    return f"{key[1]}::{key[2]}"


class CategoryStringifier(BaseEstimator, TransformerMixin):
    """Convert categorical columns to strings with an explicit missing label."""

    def fit(
        self,
        X: pd.DataFrame,
        y: object = None,
    ) -> CategoryStringifier:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("CategoryStringifier expects a pandas DataFrame.")

        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "feature_names_in_")

        if not isinstance(X, pd.DataFrame):
            raise TypeError("CategoryStringifier expects a pandas DataFrame.")

        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError("Input categorical columns differ from fit columns.")

        values = X.to_numpy(dtype=object, copy=True)
        output = np.empty(values.shape, dtype=object)

        for index, value in np.ndenumerate(values):
            output[index] = _category_label(value)

        return output

    def get_feature_names_out(
        self,
        input_features: Sequence[str] | None = None,
    ) -> np.ndarray:
        check_is_fitted(self, "feature_names_in_")

        if input_features is None:
            input_features = self.feature_names_in_  # type: ignore

        return np.asarray(input_features, dtype=object)


class TrainFrequencyEncoder(BaseEstimator, TransformerMixin):
    """Encode category frequencies learned only from the fitted training data.

    The denominator includes every training row, including rows with missing
    category values. Missing values form their own category. Unseen categories
    during transform receive 0.0.

    This is a static train-fitted encoding, not a real-time history feature.
    The separate Phase 8 past-only frequency features retain that role.
    """

    def fit(
        self,
        X: pd.DataFrame,
        y: object = None,
    ) -> TrainFrequencyEncoder:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("TrainFrequencyEncoder expects a pandas DataFrame.")
        if X.shape[1] == 0:
            raise ValueError("At least one categorical column is required.")
        if len(X) == 0:
            raise ValueError("Cannot fit frequency encodings on an empty dataset.")

        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        denominator = float(len(X))
        self.frequency_maps_ = []

        for column in X.columns:
            keys = [_category_key(value) for value in X[column].to_numpy(dtype=object)]
            counts = Counter(keys)

            self.frequency_maps_.append(
                {key: count / denominator for key, count in counts.items()}
            )

        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "frequency_maps_")

        if not isinstance(X, pd.DataFrame):
            raise TypeError("TrainFrequencyEncoder expects a pandas DataFrame.")
        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError("Input categorical columns differ from fit columns.")

        output = np.empty(
            (len(X), self.n_features_in_),
            dtype=np.float32,
        )

        for index, column in enumerate(X.columns):
            mapping = self.frequency_maps_[index]

            output[:, index] = [
                mapping.get(_category_key(value), 0.0)
                for value in X[column].to_numpy(dtype=object)
            ]

        return output

    def get_feature_names_out(
        self,
        input_features: Sequence[str] | None = None,
    ) -> np.ndarray:
        check_is_fitted(self, "frequency_maps_")

        if input_features is None:
            input_features = self.feature_names_in_  # type: ignore

        return np.asarray(
            [f"{name}_frequency_encoded" for name in input_features],  # type: ignore
            dtype=object,
        )


def infer_categorical_columns(
    train_X: pd.DataFrame,
    low_cardinality_threshold: int = 20,
    numeric_categorical_columns: Sequence[str] | None = None,
) -> tuple[list[str], list[str], pd.DataFrame]:
    """Split categorical predictors into one-hot and frequency encoding groups.

    The split is based on training-set cardinality only. Text, string, category,
    and Boolean columns are candidates, as are selected numeric-coded category
    fields such as card identifiers and addresses.
    """
    if not isinstance(train_X, pd.DataFrame):
        raise TypeError("train_X must be a pandas DataFrame.")

    if low_cardinality_threshold < 1:
        raise ValueError("low_cardinality_threshold must be at least 1.")

    numeric_categories = set(
        NUMERIC_CATEGORICAL_COLUMNS
        if numeric_categorical_columns is None
        else numeric_categorical_columns
    )

    candidates = []

    for column in train_X.columns:
        if column in METADATA_COLUMNS:
            continue

        dtype = train_X[column].dtype

        if (
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(dtype)
            or column in numeric_categories
        ):
            candidates.append(column)

    low_columns = []
    high_columns = []
    rows = []

    for column in candidates:
        series = train_X[column]
        cardinality = int(series.nunique(dropna=True))

        if cardinality <= low_cardinality_threshold:
            encoding = "one_hot"
            low_columns.append(column)
        else:
            encoding = "frequency"
            high_columns.append(column)

        rows.append(
            {
                "Feature": column,
                "TrainUniqueNonMissing": cardinality,
                "TrainMissingRate": float(series.isna().mean()),
                "Encoding": encoding,
                "Reason": (
                    f"Training cardinality <= {low_cardinality_threshold}"
                    if encoding == "one_hot"
                    else f"Training cardinality > {low_cardinality_threshold}"
                ),
            }
        )

    plan = pd.DataFrame(
        rows,
        columns=[
            "Feature",
            "TrainUniqueNonMissing",
            "TrainMissingRate",
            "Encoding",
            "Reason",
        ],
    )

    return low_columns, high_columns, plan


def build_categorical_encoder(
    train_X: pd.DataFrame,
    low_cardinality_threshold: int = 20,
) -> tuple[ColumnTransformer, pd.DataFrame]:
    """Build a categorical-only encoder using training-derived column groups.

    Fit the returned transformer on X_train, then call transform on validation
    and test predictors. Numeric columns are intentionally dropped from this
    categorical output and will be handled separately in later preprocessing.
    """
    low_columns, high_columns, plan = infer_categorical_columns(
        train_X,
        low_cardinality_threshold=low_cardinality_threshold,
    )

    if not low_columns and not high_columns:
        raise ValueError("No categorical predictor columns were identified.")

    transformers = []

    if low_columns:
        one_hot_pipeline = Pipeline(
            [
                ("stringify", CategoryStringifier()),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=True,
                        dtype=np.float32,
                    ),
                ),
            ]
        )

        transformers.append(("onehot", one_hot_pipeline, low_columns))

    if high_columns:
        transformers.append(("frequency", TrainFrequencyEncoder(), high_columns))

    encoder = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0,
        verbose_feature_names_out=True,
    )

    return encoder, plan
