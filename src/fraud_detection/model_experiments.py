"""Model registry for the fraud-detection model experimentation phase."""

from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


def build_model_registry(
    scale_pos_weight: float | None = None,
    include_xgboost: bool = True,
) -> dict:
    """Build a reproducible model ladder for Phase 12.

    Logistic Regression uses scaled numeric features.
    Tree-based models use unscaled numeric features.
    XGBoost uses the training-derived scale_pos_weight from Phase 11.

    The returned models are not fitted.
    """
    models = {
        "DummyClassifier": DummyClassifier(
            strategy="most_frequent",
        ),
        "LogisticRegression": LogisticRegression(
            solver="liblinear",
            max_iter=500,
            class_weight=None,
            random_state=42,
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=5,
            random_state=42,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            max_depth=16,
            min_samples_leaf=10,
            max_features="sqrt",
            class_weight=None,
            n_jobs=-1,
            random_state=42,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.1,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=1.0,
            early_stopping=True,
            random_state=42,
        ),
    }

    if include_xgboost:
        if (
            scale_pos_weight is None
            or not np.isfinite(scale_pos_weight)
            or scale_pos_weight <= 0
        ):
            raise ValueError(
                "A positive finite training-derived scale_pos_weight "
                "is required when XGBoost is enabled."
            )

        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError(
                "XGBoost is unavailable. Install xgboost or set include_xgboost=False."
            ) from exc

        models["XGBoost"] = XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            scale_pos_weight=float(scale_pos_weight),
            random_state=42,
            n_jobs=-1,
        )

    return models
