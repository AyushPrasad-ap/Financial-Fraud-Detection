"""Leakage-safe estimator utilities for Phase 15 hyperparameter tuning."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class FoldAwareXGBClassifier(ClassifierMixin, BaseEstimator):
    """XGBoost classifier that calculates class weighting inside each fit.

    scale_pos_weight is calculated exclusively from the labels passed to
    the current fit call. This makes it suitable for temporal CV searches.
    """

    def __init__(
        self,
        n_estimators: int = 150,
        learning_rate: float = 0.05,
        max_depth: int = 5,
        min_child_weight: float = 1.0,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 1.0,
        random_state: int = 42,
        n_jobs: int = 4,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        labels = np.asarray(y)

        if labels.ndim != 1:
            raise ValueError("y must be a one-dimensional target.")

        if len(labels) == 0:
            raise ValueError("y must not be empty.")

        if not np.isfinite(labels).all():
            raise ValueError("y must contain finite labels.")

        classes = np.unique(labels)

        if not np.array_equal(classes, np.array([0, 1])):
            raise ValueError("y must contain exactly classes 0 and 1.")

        positive_count = int(np.sum(labels == 1))
        negative_count = int(np.sum(labels == 0))

        if positive_count == 0 or negative_count == 0:
            raise ValueError("Both classes must be present.")

        # Recalculate from the current training fold only.
        self.scale_pos_weight_ = negative_count / positive_count

        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError(
                "XGBoost is required for FoldAwareXGBClassifier."
            ) from exc

        self.estimator_ = XGBClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_child_weight=self.min_child_weight,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            scale_pos_weight=self.scale_pos_weight_,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )

        self.estimator_.fit(X, labels)

        self.classes_ = self.estimator_.classes_
        self.n_features_in_ = self.estimator_.n_features_in_

        return self

    def predict_proba(self, X):
        if not hasattr(self, "estimator_"):
            raise ValueError("The estimator must be fitted first.")

        return self.estimator_.predict_proba(X)

    def predict(self, X):
        if not hasattr(self, "estimator_"):
            raise ValueError("The estimator must be fitted first.")

        return self.estimator_.predict(X)
