# Phase 15 — Hyperparameter Tuning

**Status:** Randomized hyperparameter search, four-fold temporal evaluation, and test validation complete.

## 1. Objective

Optimize the most promising models identified during Phase 14 using constrained randomized hyperparameter search.

The primary optimization metric is Average Precision, given the highly imbalanced nature of the IEEE-CIS fraud detection dataset.

Following the project outline, tuning was restricted to promising algorithms rather than applying computationally expensive searches to every model.

## 2. Models selected for tuning

Based on Phase 14 temporal cross-validation:

| Model | Phase 14 Mean AP | Decision |
|---|---:|---|
| HistGradientBoosting | 0.575285 | Tune |
| XGBoost | 0.523873 | Tune |
| Random Forest | 0.520609 | Reserve |
| Logistic Regression | 0.399983 | Reference |

HistGradientBoosting and XGBoost were selected as the main tuning candidates.

Random Forest was retained as a reserve candidate, while Logistic Regression remained an interpretable reference model.

## 3. Search methodology

A constrained `RandomizedSearchCV` strategy was used.

| Setting | Configuration |
|---|---|
| Search method | RandomizedSearchCV |
| Candidates per model | 3 |
| Temporal folds | 4 expanding chronological folds |
| Total candidate fits | 24 |
| Scoring metric | Average Precision |
| Parallel jobs | 1 |
| Refit after search | Disabled |
| Random state | 42 |

The complete preprocessing and classifier pipeline was evaluated for every candidate and fold.

Each candidate therefore fitted its imputation, category handling, one-hot vocabulary, frequency encoding, and model parameters using only the corresponding fold's training observations.

### XGBoost-specific leakage prevention

A custom `FoldAwareXGBClassifier` was implemented in `src/fraud_detection/hyperparameter_tuning.py`.

Its `fit()` method calculates `scale_pos_weight` from the target labels passed to the current training fold. This ensures that the class ratio is not calculated using the entire training dataset or future validation-fold labels.

## 4. HistGradientBoosting search

The following hyperparameters were investigated:

- `learning_rate`
- `max_iter`
- `max_depth`
- `max_leaf_nodes`
- `min_samples_leaf`
- `l2_regularization`

### Candidate results

| Rank | Mean CV AP | Standard deviation |
|---|---:|---:|
| 1 | 0.584094 | 0.023772 |
| 2 | 0.567765 | 0.021589 |
| 3 | 0.543888 | 0.022106 |

### Best configuration

```python
{
    "learning_rate": 0.05,
    "max_iter": 200,
    "max_depth": None,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 20,
    "l2_regularization": 0.0
}
```

Best four-fold Average Precision: **0.584094**.

The best candidate outperformed the other two tested configurations across the four-fold evaluation.

Search runtime: approximately 19.35 minutes.

## 5. XGBoost search

The following hyperparameters were investigated:

- `learning_rate`
- `n_estimators`
- `max_depth`
- `min_child_weight`
- `subsample`
- `colsample_bytree`
- `reg_lambda`

### Candidate results

| Rank | Mean CV AP | Standard deviation |
|---|---:|---:|
| 1 | 0.535882 | 0.024431 |
| 2 | 0.535813 | 0.028579 |
| 3 | 0.510645 | 0.023976 |

### Best configuration

```python
{
    "learning_rate": 0.03,
    "n_estimators": 200,
    "max_depth": 7,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 5.0
}
```

Best four-fold Average Precision: **0.535882**.

The first and second candidates produced nearly identical mean AP scores, differing by only 0.000069. Consequently, their performance should be considered practically comparable within this limited search.

Search runtime: approximately 21.20 minutes.

## 6. Comparison with Phase 14

| Model | Baseline Mean AP | Tuned Mean AP | Absolute Improvement |
|---|---:|---:|---:|
| HistGradientBoosting | 0.575285 | 0.584094 | +0.008809 |
| XGBoost | 0.523873 | 0.535882 | +0.012009 |

Relative to their respective Phase 14 baseline scores:

- HistGradientBoosting improved by approximately 1.53%.
- XGBoost improved by approximately 2.29%.

Both tuned configurations also achieved lower AP standard deviations than their Phase 14 baselines.

The results suggest modest improvements in ranking performance and temporal consistency.

However, the selected configurations were evaluated on the same chronological folds used during hyperparameter selection. Their reported CV scores may therefore be somewhat optimistic and should not be interpreted as independent final performance estimates.

## 7. Computational performance

| Model | Search runtime |
|---|---:|
| HistGradientBoosting | 19.35 minutes |
| XGBoost | 21.20 minutes |
| Total | 40.55 minutes |

A total of 24 candidate fits were completed successfully.

## 8. Best configurations carried forward

The following configurations will be reused in later evaluation phases.

**HistGradientBoosting:**

```python
HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=200,
    max_depth=None,
    max_leaf_nodes=31,
    min_samples_leaf=20,
    l2_regularization=0.0,
    early_stopping=False,
    random_state=42,
)
```

**XGBoost:**

```python
XGBClassifier(
    learning_rate=0.03,
    n_estimators=200,
    max_depth=7,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=5.0,
    objective="binary:logistic",
    eval_metric="aucpr",
    tree_method="hist",
    random_state=42,
)
```

The XGBoost `scale_pos_weight` parameter must continue to be calculated from the relevant training data rather than hardcoded from the original dataset.

## 9. Generated deliverables

- `src/fraud_detection/hyperparameter_tuning.py`
- `tests/test_hyperparameter_tuning.py`
- `notebooks/08_hyperparameter_tuning.ipynb`
- `reports/hyperparameter_tuning_fold_summary.csv`
- `reports/hyperparameter_search_results.csv`
- `reports/hyperparameter_tuning_summary.csv`
- `reports/hyperparameter_tuning_comparison.csv`

## 10. Validation results

Focused hyperparameter-tuning tests:

```text
7 passed in 15.38s
```

Complete project test suite:

```text
137 passed in 10.18s
```

Both randomized searches completed successfully, with no captured execution errors or warnings.

## Phase 15 conclusion

Phase 15 successfully tuned HistGradientBoosting and XGBoost using constrained randomized search and four expanding chronological folds.

HistGradientBoosting achieved the highest tuned mean Average Precision of 0.584094, while XGBoost achieved 0.535882.

Both models demonstrated modest improvements compared with their Phase 14 configurations and are carried forward for subsequent evaluation.

**Phase 15 — Hyperparameter Tuning is complete.** Final model selection remains pending subsequent evaluation and the final unseen test phase.
