# Phase 14 — Temporal Cross-Validation

**Status:** Implementation, unit-test validation, and four-fold model evaluation complete.

## 1. Objective

Evaluate model stability across multiple chronological periods using expanding-window cross-validation.

Unlike a single train/validation comparison, temporal cross-validation helps determine whether a model maintains its predictive performance as the transaction period moves forward.

Average Precision is the primary evaluation metric, supported by ROC-AUC, precision, recall, and F1-score.

The experiment follows the original chronological split strategy. Cross-validation is performed exclusively within the original 70% training partition. The original validation and final test partitions remain excluded.

## 2. Cross-validation strategy

The original training partition contains 413,378 transactions, representing the earliest 70% of the labeled dataset.

Four expanding chronological folds were constructed using `make_expanding_time_folds()` from `src/fraud_detection/temporal_cv.py`.

Unique `TransactionDT` values were divided into five consecutive blocks. For every fold, the training partition expands to include all preceding blocks, while validation uses the immediately following block.

| Fold | Training rows | Validation rows | Training end DT | Validation start DT |
|---|---:|---:|---:|---:|
| 1 | 83,061 | 83,264 | 1,787,177 | 1,787,182 |
| 2 | 166,325 | 82,195 | 3,543,052 | 3,543,060 |
| 3 | 248,520 | 82,486 | 5,928,806 | 5,928,808 |
| 4 | 331,006 | 82,372 | 8,126,450 | 8,126,464 |

The maximum training timestamp is strictly earlier than the minimum validation timestamp in every fold.

Transactions sharing the same timestamp are kept together and are never divided across the training and validation partitions.

## 3. Temporal class distribution

| Fold | Training fraud rate | Validation fraud rate | Training fraud count | Validation fraud count |
|---|---:|---:|---:|---:|
| 1 | 2.6763% | 2.8548% | 2,223 | 2,377 |
| 2 | 2.7657% | 4.2314% | 4,600 | 3,478 |
| 3 | 3.2504% | 3.7740% | 8,078 | 3,113 |
| 4 | 3.3809% | 4.0633% | 11,191 | 3,347 |

Fold 2 shows a noticeable increase in validation fraud prevalence compared with Fold 1. This provides additional evidence of temporal variation in the dataset.

Average Precision is interpreted in the context of these changing fraud rates because its baseline level depends on positive-class prevalence.

## 4. Models evaluated

Four models carried forward from Phase 13 were evaluated:

1. HistGradientBoostingClassifier
2. XGBoost
3. Random Forest
4. Logistic Regression

The existing Phase 12 model configurations were retained. This phase focused on temporal stability rather than hyperparameter optimization.

### Model-specific configuration

- Logistic Regression used numerical imputation and StandardScaler.
- Random Forest used numerical imputation without standardization.
- HistGradientBoosting used unscaled numerical inputs and dense output.
- XGBoost used unscaled numerical inputs and training-derived `scale_pos_weight`.

For XGBoost, the class-weighting ratio was recalculated independently inside each fold using only the corresponding training labels.

## 5. Leakage prevention

Every fold independently fitted a fresh complete scikit-learn pipeline.

The following transformations were learned exclusively from that fold's training observations:

- Numerical median imputation.
- Numerical scaling where required.
- Categorical feature grouping.
- One-hot category vocabularies.
- High-cardinality frequency mappings.
- Model parameters.

The validation observations were transformed using the corresponding fitted training pipeline.

Past-only behavioral features created during Phase 8 use earlier transaction attributes only. For sequential scoring, earlier transactions within a validation block can contribute to the history of subsequent validation transactions, but future transaction information and validation target labels are never used.

No random resampling was applied to validation data, and the final chronological test period was not used.

## 6. Fold-by-fold Average Precision results

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|
| HistGradientBoosting | 0.528060 | 0.599946 | 0.596869 | 0.576265 |
| XGBoost | 0.477668 | 0.551158 | 0.532980 | 0.533686 |
| Random Forest | 0.478706 | 0.545695 | 0.546299 | 0.511737 |
| Logistic Regression | 0.368777 | 0.459248 | 0.337407 | 0.434499 |

HistGradientBoosting achieved the highest Average Precision in all four folds.

## 7. Temporal cross-validation summary

| Model | Mean AP | AP Std | Mean ROC-AUC | ROC-AUC Std |
|---|---:|---:|---:|---:|
| HistGradientBoosting | 0.575285 | 0.033192 | 0.906516 | 0.007426 |
| XGBoost | 0.523873 | 0.031930 | 0.894131 | 0.007026 |
| Random Forest | 0.520609 | 0.032269 | 0.880552 | 0.004926 |
| Logistic Regression | 0.399983 | 0.056549 | 0.843579 | 0.014281 |

### 7.1 HistGradientBoosting

HistGradientBoosting achieved the highest mean Average Precision (0.575285), and its AP standard deviation was 0.033192.

Its leading performance across all four folds makes it the strongest current candidate for subsequent hyperparameter tuning.

### 7.2 XGBoost

XGBoost achieved mean Average Precision of 0.523873 and mean ROC-AUC of 0.894131.

Its mean recall at the default threshold was 0.731679, making it a promising recall-oriented candidate.

### 7.3 Random Forest

Random Forest achieved mean Average Precision of 0.520609 and the lowest ROC-AUC standard deviation (0.004926).

Its mean precision was 0.905028, while mean recall was 0.253648. This suggests a relatively conservative operating point compared with XGBoost.

### 7.4 Logistic Regression

Logistic Regression achieved mean Average Precision of 0.399983 and AP standard deviation of 0.056549.

Its lower ranking performance and substantially higher computational runtime make it a lower-priority tuning candidate, although it remains useful as an interpretable reference.

## 8. Computational performance

The total recorded model-fitting and evaluation time across the four folds was approximately 44 minutes and 40 seconds.

| Model | Total runtime |
|---|---:|
| HistGradientBoosting | 434.38 seconds |
| XGBoost | 186.50 seconds |
| Random Forest | 337.84 seconds |
| Logistic Regression | 1,721.49 seconds |

Logistic Regression accounted for the largest share of computation. Subsequent experiments will prioritize models with stronger ranking performance and avoid unnecessary repeated runs.

## 9. Models carried forward

Based on the four-fold results:

| Priority | Model | Reason |
|---|---|---|
| 1 | HistGradientBoosting | Highest mean AP and highest AP in every fold |
| 2 | XGBoost | Strong AP and substantially higher recall |
| 3 | Random Forest | Competitive AP, high precision, and consistent ROC-AUC |
| 4 | Logistic Regression | Interpretable reference, but lower AP and higher runtime |

These priorities are provisional. Final model selection will follow hyperparameter tuning, further evaluation, and subsequent error analysis.

## 10. Generated deliverables

- `src/fraud_detection/temporal_cv.py`
- `tests/test_temporal_cv.py`
- `notebooks/07_temporal_cross_validation.ipynb`
- `reports/temporal_cv_fold_summary.csv`
- `reports/temporal_cv_fold_results.csv`
- `reports/temporal_cv_summary.csv`

## 11. Validation results

Focused temporal cross-validation tests:

```text
9 passed in 0.62s
```

Complete project test suite:

```text
130 passed in 4.49s
```

All four models completed all four folds. No execution errors or warnings were captured in the notebook outputs.

## Phase 14 conclusion

Phase 14 established a four-fold expanding chronological evaluation framework and applied it to four promising model candidates.

HistGradientBoosting achieved the highest mean Average Precision of 0.575285 and led every individual fold. XGBoost and Random Forest remained competitive, with different precision/recall characteristics.

The results demonstrate the importance of evaluating models across multiple future periods rather than relying on a single validation score.

**Phase 14 — Temporal Cross-Validation is complete.** The next phase is Phase 15 — Hyperparameter Tuning, where tuning will be restricted to the most promising models and Average Precision will remain the primary optimization metric.
