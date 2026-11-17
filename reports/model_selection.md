# Phase 20 — Model Selection

**Status:** Model comparison, decision-matrix evaluation, final model selection, and test-suite validation complete.

## 1. Objective

Select the final fraud-detection model by consolidating evidence from Phases 12–19.

The selection considers predictive performance, temporal stability, operational suitability, probability calibration, computational considerations, and explainability.

Following the original project outline, the decision is not based solely on Average Precision.

Three candidates were considered:

1. HistGradientBoosting
2. XGBoost
3. Random Forest

Logistic Regression remains an interpretable reference model but was excluded from the final three-model shortlist because of its lower temporal CV Average Precision and higher computational cost.

## 2. Model comparison

### 2.1 Average Precision and temporal stability

| Metric | HistGradientBoosting | XGBoost | Random Forest |
|---|---:|---:|---:|
| Phase 14 mean CV AP | 0.575285 | 0.523873 | 0.520609 |
| Phase 14 AP standard deviation | 0.033192 | 0.031930 | 0.032269 |
| Phase 15 tuned CV AP | 0.584094 | 0.535882 | Not tuned |
| Phase 16 validation AP | 0.557376 | 0.503704 | Not evaluated |

HistGradientBoosting achieved the highest mean Average Precision across all three comparison stages where equivalent evidence was available.

It also achieved the highest Average Precision in every individual Phase 14 temporal fold.

XGBoost exhibited slightly lower temporal AP variability, but its mean performance was lower.

### 2.2 Classification and ranking performance

| Metric | HistGradientBoosting | XGBoost |
|---|---:|---:|
| Validation ROC-AUC | 0.911189 | 0.899683 |
| Validation Brier score | 0.021226 | 0.090834 |
| Daily pooled Precision@100 | 0.494242 | 0.458788 |
| Daily pooled Recall@100 | 0.536160 | 0.497699 |

HistGradientBoosting achieved better validation ranking and probability-calibration results.

### 2.3 Threshold-based operational comparison

At the respective maximum-F1 thresholds:

| Metric | HistGradientBoosting (0.21) | XGBoost (0.80) |
|---|---:|---:|
| Precision | 0.587893 | 0.561216 |
| Recall | 0.498028 | 0.449047 |
| F1-score | 0.539242 | 0.498904 |
| False Positive Rate | 1.2415% | 1.2486% |
| Total alerts | 2,577 | 2,434 |

HistGradientBoosting achieved better precision, recall, F1 and slightly lower false-positive rate at its maximum-F1 operating point.

An alternative HistGradientBoosting threshold of 0.25 satisfies the illustrative 1% FPR constraint:

| Metric | Result |
|---|---:|
| Precision | 0.628838 |
| Recall | 0.464497 |
| F1-score | 0.534317 |
| False Positive Rate | 0.9750% |
| Alerts | 2,247 |

The 1% FPR limit is an illustrative operational constraint, not a confirmed business requirement.

## 3. Nine-criterion decision matrix

| Criterion | HistGradientBoosting | XGBoost | Random Forest |
|---|---|---|---|
| Average Precision | Highest temporal CV and validation AP | Second | Competitive temporal CV |
| Recall | Stronger maximum-F1 validation recall | Lower at maximum-F1 threshold | 25.36% mean temporal CV recall at 0.5 |
| Precision | Strong maximum-F1 and FPR-constrained results | Lower maximum-F1 precision | 90.50% mean temporal CV precision at 0.5 |
| ROC-AUC | Highest full-validation ROC-AUC | Slightly lower | 0.880552 temporal CV mean |
| Temporal stability | AP SD 0.033192 | AP SD 0.031930 | AP SD 0.032269 |
| Calibration | Brier score 0.021226 | Brier score 0.090834 | Not evaluated on full validation |
| Inference latency | Not independently measured | Not independently measured | Not independently measured |
| Model size | Pending serialization | Pending serialization | Pending serialization |
| Explainability | Permutation importance and global/local SHAP completed | Not investigated | Not investigated |

Daily investigation-capacity results provide an additional operational comparison:

| Metric | HistGradientBoosting | XGBoost |
|---|---:|---:|
| Daily pooled Precision@100 | 49.42% | 45.88% |
| Daily pooled Recall@100 | 53.62% | 49.77% |

### 3.1 Computational considerations

Phase 13 pilot runtimes included model fitting and validation prediction on 15,000 training and 5,000 validation rows.

| Model | Pilot fit and predict runtime |
|---|---:|
| HistGradientBoosting | 3.53 seconds |
| XGBoost | 2.93 seconds |
| Random Forest | 2.46 seconds |

These are not isolated inference benchmarks.

Pure inference latency and serialized pipeline size remain unmeasured and will be addressed during model persistence in Phase 22.

## 4. Selected model — HistGradientBoosting

The final selected model is:

**HistGradientBoostingClassifier**

The selection is supported by the following evidence:

1. Highest mean Average Precision during temporal cross-validation.
2. Highest Average Precision in every Phase 14 fold.
3. Highest tuned CV Average Precision in Phase 15.
4. Highest Average Precision on the complete chronological validation partition.
5. Highest validation ROC-AUC among the evaluated tuned candidates.
6. Substantially better Brier score and probability calibration than XGBoost.
7. Better pooled daily Precision@100 and Recall@100 than XGBoost.
8. Higher maximum-F1 operating performance than XGBoost.
9. Completed permutation importance and SHAP global and local explanations.

HistGradientBoosting is therefore the strongest overall candidate based on the available evidence.

## 5. Frozen model configuration

The following Phase 15 tuned configuration is carried forward:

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

The existing Phase 13 preprocessing pipeline is retained:

```python
build_fraud_pipeline(
    estimator=selected_estimator,
    scale_numeric=False,
    low_cardinality_threshold=20,
    dense_output=True,
)
```

No new feature transformations or preprocessing changes are introduced in Phase 20.

## 6. Frozen threshold decision

The primary classification threshold is:

**0.21 — Maximum validation F1**

| Attribute | Value |
|---|---:|
| Threshold | 0.21 |
| Precision | 0.587893 |
| Recall | 0.498028 |
| F1-score | 0.539242 |
| False Positive Rate | 1.2415% |
| Total alerts | 2,577 |

The alternative threshold is:

**0.25 — Maximum recall under the illustrative 1% FPR constraint**

| Attribute | Value |
|---|---:|
| Threshold | 0.25 |
| Precision | 0.628838 |
| Recall | 0.464497 |
| F1-score | 0.534317 |
| False Positive Rate | 0.9750% |
| Total alerts | 2,247 |

Threshold 0.21 is the primary selection because it maximizes validation F1. Threshold 0.25 remains available if an operational policy requires a false-positive rate below 1%.

The final production operating point may ultimately depend on investigation capacity and the cost of missed fraud versus false alerts. The selected threshold is frozen for the planned final test evaluation.

## 7. Other candidate models

### XGBoost — Secondary candidate

XGBoost remains a strong challenger with competitive temporal CV performance and a more recall-oriented operating profile at its default threshold.

However, it achieved lower full-validation Average Precision, lower ROC-AUC, lower maximum-F1 performance, and a substantially higher Brier score.

### Random Forest — Reserve candidate

Random Forest demonstrated competitive temporal CV performance and high mean precision at the default threshold.

However, it did not receive an equivalent full-validation, threshold-optimization, calibration or explainability evaluation.

It is retained as a reserve candidate rather than selected as the final model.

### Logistic Regression — Reference model

Logistic Regression remains useful as an interpretable linear reference. It was not prioritized for final selection because of its lower temporal CV Average Precision and substantially higher runtime in Phase 14.

## 8. Decision limitations

- The inference latency of the final fitted pipeline has not been isolated from model-fitting time.
- Serialized artifact size has not yet been measured.
- Random Forest has not undergone the same complete validation and operational evaluation.
- Hyperparameter tuning used the same temporal folds for candidate selection and reporting, so selected CV scores may be optimistic.
- The selected threshold was optimized on validation data, so its validation performance is not an independent estimate of future performance.
- The illustrative 1% FPR constraint is not an established business requirement.

These limitations do not prevent selecting a primary model for the final unseen test phase, but they should be retained in the project documentation.

## 9. Final model-selection decision

| Decision | Selected value |
|---|---|
| Final model | HistGradientBoostingClassifier |
| Primary threshold | 0.21 |
| Threshold strategy | Maximum validation F1 |
| Alternative threshold | 0.25 |
| Secondary model | XGBoost |
| Reserve model | Random Forest |
| Final test status | Not opened |

**Model-selection justification:**

HistGradientBoosting was selected because it provided the strongest combined fraud-ranking performance, temporal validation results, probability calibration, threshold-based operating characteristics and explainability evidence among the evaluated candidates.

It offers a well-supported balance between fraud detection performance and operational suitability.

## 10. Generated deliverables

- `notebooks/13_model_selection.ipynb`
- `reports/model_selection_candidate_summary.csv`
- `reports/model_selection_matrix.csv`
- `reports/model_selection_decision.csv`
- `reports/model_selection_config.csv`

The selected configuration and threshold are recorded for the final unseen test phase.

## 11. Validation results

Complete project test suite:

```text
171 passed in 5.19s
```

The notebook's final model-selection assertions passed, including checks for Average Precision, ROC-AUC, calibration, daily investigation metrics, selected thresholds, and final-test isolation.

## Phase 20 conclusion

Phase 20 consolidated the results of Phases 12–19 into a decision matrix covering predictive performance, temporal stability, operational suitability, probability calibration, inference considerations, model size and explainability.

HistGradientBoosting was selected as the final primary candidate, with threshold 0.21. XGBoost remains the secondary alternative, and Random Forest is retained as a reserve candidate.

The complete project test suite passed all 171 tests.

**Phase 20 — Model Selection is complete.**

The next phase is Phase 21 — Final Unseen Test. All model, feature, hyperparameter and threshold decisions must remain frozen before accessing the final chronological 15% test partition.