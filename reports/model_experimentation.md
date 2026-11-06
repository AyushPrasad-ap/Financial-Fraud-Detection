# Phase 12 — Model Experimentation

**Status:** Core model experimentation, validation comparison, and unit-test validation complete.

## 1. Objective

Evaluate multiple machine-learning algorithms for the IEEE-CIS fraud detection problem using the engineered features and preprocessing strategies developed in previous phases.

The objective is to establish a model performance ladder, compare different learning approaches, and identify promising candidates for subsequent temporal cross-validation and hyperparameter tuning.

Average Precision is the primary evaluation metric because of the severe class imbalance. ROC-AUC, precision, recall, F1-score, and accuracy are also recorded.

## 2. Experimental setup

The experiments reused the training and validation samples established during Phases 10 and 11.

| Attribute | Configuration |
|---|---|
| Training sample | 15,000 transactions |
| Validation sample | 5,000 transactions |
| Training fraud rate | 3.5467% |
| Validation fraud rate | 3.3600% |
| Total encoded input features | 541 |
| Categorical encoded features | 112 |
| Numerical features | 429 |
| Primary metric | Average Precision |
| Default classification threshold | 0.5 |

The final chronological test partition was not used.

### Model-specific preprocessing

- Logistic Regression used scaled numerical features and the existing categorical encoded representation.
- Decision Tree and Random Forest used unscaled numerical features.
- HistGradientBoosting used unscaled numerical features converted to dense arrays for compatibility.
- XGBoost used unscaled numerical features and the training-derived `scale_pos_weight` from Phase 11.

The XGBoost class-weighting ratio was 27.1955.

## 3. Models evaluated

| Model | Purpose |
|---|---|
| Dummy Classifier | Negative-control reference |
| Logistic Regression | Interpretable linear classification baseline |
| Decision Tree | Nonlinear decision-boundary baseline |
| Random Forest | Bagging and nonlinear feature interactions |
| HistGradientBoosting | Scikit-learn gradient-boosting model |
| XGBoost | Gradient-boosted tree challenger with class weighting |

SVM and KNN were not included because they are optional foundational experiments in the project outline and were not prioritized under the project timeline.

## 4. Validation results

| Model | Average Precision | ROC-AUC | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| HistGradientBoosting | 0.359644 | 0.811616 | 0.720000 | 0.214286 | 0.330275 | 0.970800 |
| Random Forest | 0.357690 | 0.824312 | 0.838710 | 0.154762 | 0.261307 | 0.970600 |
| XGBoost | 0.344172 | 0.802643 | 0.210784 | 0.511905 | 0.298611 | 0.919200 |
| Logistic Regression | 0.321049 | 0.796650 | 0.558442 | 0.255952 | 0.351020 | 0.968200 |
| Decision Tree | 0.167742 | 0.642340 | 0.659091 | 0.172619 | 0.273585 | 0.969200 |
| Dummy Classifier | 0.033600 | 0.500000 | 0.000000 | 0.000000 | 0.000000 | 0.966400 |

Precision, recall, and F1-score were calculated using the default probability threshold of 0.5.

## 5. Key findings

### 5.1 HistGradientBoosting

HistGradientBoosting achieved the highest Average Precision of 0.359644. It is therefore a strong candidate for subsequent model evaluation.

### 5.2 Random Forest

Random Forest achieved the highest ROC-AUC of 0.824312 and precision of 0.838710. Its Average Precision of 0.357690 was very close to HistGradientBoosting.

### 5.3 XGBoost

XGBoost achieved recall of 0.511905, the highest among the six models at the default threshold. Its precision was 0.210784, illustrating the trade-off between catching fraudulent transactions and generating false alerts.

It also reproduced the Phase 11 pilot Average Precision of 0.344172 under the same training and validation sample configuration.

### 5.4 Logistic Regression

Logistic Regression achieved Average Precision of 0.321049 and the highest F1-score of 0.351020. It remains a useful interpretable reference model.

### 5.5 Decision Tree and Dummy Classifier

The shallow Decision Tree achieved an Average Precision of 0.167742, below the ensemble models and Logistic Regression.

The Dummy Classifier achieved Average Precision equal to the validation fraud prevalence of 0.033600, confirming the importance of using ranking metrics rather than accuracy alone.

## 6. Comparison with previous phases

The Phase 11 XGBoost result was reproduced in Phase 12 using the same sample configuration.

The Phase 7 baseline results used the full chronological validation partition and earlier baseline preprocessing. They are therefore not directly comparable numerically with these Phase 12 pilot results.

The current experiments additionally use the Phase 8 engineered features, Phase 9 categorical encoding, and Phase 10 numeric preprocessing.

## 7. Model candidates carried forward

Based on the current experiment:

1. HistGradientBoosting is carried forward because of its highest observed Average Precision.
2. Random Forest is carried forward because of its strong ROC-AUC and precision.
3. XGBoost is carried forward because of its higher recall and Phase 11 class-weighting results.
4. Logistic Regression is retained as an interpretable reference.

These are provisional candidates, not final model selections.

## 8. Limitations

- Experiments used 15,000 training and 5,000 validation transactions rather than the full development partitions.
- Only one initial configuration per model was evaluated.
- The default threshold of 0.5 was retained; threshold optimization belongs to Phase 17.
- Model stability across multiple chronological folds has not yet been assessed.
- Hyperparameter optimization has not yet been performed.
- The final chronological test set remains untouched.

## 9. Deliverables

- `src/fraud_detection/model_experiments.py`
- `tests/test_model_experiments.py`
- `reports/model_experiment_results.csv`
- `notebooks/05_feature_engineering.ipynb`

## 10. Validation

Focused model-experimentation tests:

```text
5 passed in 4.17s
```

Complete project test suite:

```text
113 passed in 2.41s
```

The notebook successfully trained and evaluated all six models and saved the validation comparison to `reports/model_experiment_results.csv`.

## Phase 12 conclusion

Phase 12 established a six-model comparison using the engineered feature representation and preprocessing strategies developed in earlier phases.

HistGradientBoosting achieved the highest Average Precision, while Random Forest achieved the highest ROC-AUC and XGBoost achieved the highest recall at the default threshold.

HistGradientBoosting, Random Forest, XGBoost, and Logistic Regression are retained as promising candidates for subsequent evaluation.

**Phase 12 — Model Experimentation is complete.** Final model selection remains pending temporal cross-validation, hyperparameter tuning, and subsequent evaluation phases.