"""Leakage-safe end-to-end scikit-learn pipelines."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from data.categorical_encoding import (
    CategoryStringifier,
    TrainFrequencyEncoder,
    infer_categorical_columns,
)
from data.numeric_scaling import infer_numeric_columns


class FraudPreprocessor(BaseEstimator, TransformerMixin):
    """Fit numeric and categorical preprocessing on the supplied training rows."""

    def __init__(
        self,
        scale_numeric: bool = True,
        low_cardinality_threshold: int = 20,
        excluded_columns: Sequence[str] = ("TransactionID", "isFraud"),
    ):
        self.scale_numeric = scale_numeric
        self.low_cardinality_threshold = low_cardinality_threshold
        self.excluded_columns = excluded_columns

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FraudPreprocessor expects a pandas DataFrame.")

        if X.empty:
            raise ValueError("Cannot fit preprocessing on an empty DataFrame.")

        if X.columns.has_duplicates:
            raise ValueError("Input DataFrame must have unique column names.")

        if self.low_cardinality_threshold < 1:
            raise ValueError("low_cardinality_threshold must be at least 1.")

        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object,
        )

        # Infer categorical groups using the current training data only.
        low_columns, high_columns, plan = infer_categorical_columns(
            X,
            low_cardinality_threshold=self.low_cardinality_threshold,
        )

        # Infer continuous numeric features using the existing Phase 10 logic.
        numeric_columns, all_missing_numeric = infer_numeric_columns(
            X,
            excluded_columns=self.excluded_columns,
        )

        transformers = []

        # ----------------------------------------------------
        # Numerical preprocessing
        # ----------------------------------------------------
        if numeric_columns:
            numeric_steps = [
                ("imputer", SimpleImputer(strategy="median")),
            ]

            if self.scale_numeric:
                numeric_steps.append(("scaler", StandardScaler()))  # type: ignore

            numeric_pipeline = Pipeline(numeric_steps)

            transformers.append(
                (
                    "numeric",
                    numeric_pipeline,
                    numeric_columns,
                )
            )

        # ----------------------------------------------------
        # Low-cardinality categorical preprocessing
        # ----------------------------------------------------
        if low_columns:
            low_pipeline = Pipeline(
                [
                    (
                        "missing_category_handler",
                        CategoryStringifier(),
                    ),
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

            transformers.append(
                (
                    "low_cardinality",
                    low_pipeline,
                    low_columns,
                )
            )

        # ----------------------------------------------------
        # High-cardinality categorical preprocessing
        # ----------------------------------------------------
        if high_columns:
            transformers.append(
                (
                    "high_cardinality",
                    TrainFrequencyEncoder(),
                    high_columns,
                )
            )

        if not transformers:
            raise ValueError(
                "No usable numeric or categorical predictor columns were identified."
            )

        # All fitted statistics and category mappings are learned here.
        self.transformer_ = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            sparse_threshold=1.0,
            verbose_feature_names_out=True,
        )

        self.transformer_.fit(X, y)

        # Retain the feature-group information for auditing and reporting.
        self.numeric_columns_ = list(numeric_columns)
        self.all_missing_numeric_columns_ = list(all_missing_numeric)
        self.low_cardinality_columns_ = list(low_columns)
        self.high_cardinality_columns_ = list(high_columns)
        self.feature_plan_ = plan.copy()

        self.feature_names_out_ = self.transformer_.get_feature_names_out()

        return self

    def transform(self, X: pd.DataFrame):
        check_is_fitted(self, "transformer_")

        if not isinstance(X, pd.DataFrame):
            raise TypeError("FraudPreprocessor expects a pandas DataFrame.")

        if X.columns.has_duplicates:
            raise ValueError("Input DataFrame must have unique column names.")

        expected = list(self.feature_names_in_)
        actual = list(X.columns)

        if set(actual) != set(expected):
            missing = sorted(set(expected) - set(actual))
            extra = sorted(set(actual) - set(expected))

            raise ValueError(
                "Input columns differ from fit columns. "
                f"Missing: {missing[:5]}; extra: {extra[:5]}"
            )

        # Reorder columns to match the training schema.
        X_ordered = X.loc[:, expected]

        return self.transformer_.transform(X_ordered)

    def get_feature_names_out(
        self,
        input_features: Sequence[str] | None = None,
    ) -> np.ndarray:
        check_is_fitted(self, "transformer_")

        return np.asarray(
            self.feature_names_out_,
            dtype=object,
        )


class ToDenseTransformer(BaseEstimator, TransformerMixin):
    """Convert sparse matrices to dense for estimators requiring dense input."""

    def fit(self, X, y=None):
        if not hasattr(X, "shape"):
            raise TypeError("Input must expose a two-dimensional shape.")

        self.n_features_in_ = int(X.shape[1])
        return self

    def transform(self, X):
        if sparse.issparse(X):
            return X.toarray()

        return np.asarray(X)

    def get_feature_names_out(
        self,
        input_features: Sequence[str] | None = None,
    ) -> np.ndarray:
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]

        return np.asarray(input_features, dtype=object)


def build_fraud_pipeline(
    estimator: BaseEstimator,
    *,
    scale_numeric: bool = True,
    low_cardinality_threshold: int = 20,
    dense_output: bool = False,
) -> Pipeline:
    """Build a complete preprocessing + model pipeline.

    Fit on raw predictor DataFrames and transform validation/test DataFrames
    through the same fitted pipeline.

    Set dense_output=True for HistGradientBoostingClassifier.
    """
    if not isinstance(estimator, BaseEstimator):
        raise TypeError("estimator must be a scikit-learn estimator.")

    steps = [
        (
            "preprocessor",
            FraudPreprocessor(
                scale_numeric=scale_numeric,
                low_cardinality_threshold=low_cardinality_threshold,
            ),
        )
    ]

    if dense_output:
        steps.append(("to_dense", ToDenseTransformer()))  # type: ignore

    steps.append(("classifier", estimator))  # type: ignore

    return Pipeline(steps)
