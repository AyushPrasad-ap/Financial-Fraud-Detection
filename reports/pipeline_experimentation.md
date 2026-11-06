# Phase 13 — Leakage-Safe Scikit-learn Pipelines

**Status:** Implementation, unit-test validation, and end-to-end pipeline experiment complete.

## 1. Objective

Combine numerical preprocessing, categorical encoding, and model estimation into reusable scikit-learn pipelines.

The main objective is to ensure that preprocessing statistics are fitted as part of the training process rather than manually calculated using the complete development dataset.

This makes the architecture suitable for subsequent temporal cross-validation, where every training fold must independently fit its preprocessing transformations.

## 2. Experimental setup

The experiment reused the engineered development dataset generated in Phase 8.7.

| Attribute | Configuration |
|---|---|
| Development dataset | `data/processed/feature_engineered_development.csv` |
| Training partition | 413,378 rows |
| Validation partition | 88,581 rows |
| Training experiment sample | 15,000 rows |
| Validation experiment sample | 5,000 rows |
| Raw predictor columns | 472 |
| Transformed pipeline features | 552 |
| Primary metric | Average Precision |
| Classification threshold | 0.5 |

The samples were reproduced using random state 42. The final chronological test partition was excluded.

## 3. Pipeline architecture

The reusable implementation is contained in `src/fraud_detection/pipelines.py`.

The pipeline consists of a custom `FraudPreprocessor`, optional dense conversion, and the selected classifier.

### Numerical preprocessing

- Continuous numeric columns are identified using the existing Phase 10 feature-identification logic.
- Missing values are imputed using training-set medians.
- StandardScaler is applied when required by the model.
- Numeric-coded categorical identifiers are excluded from numerical scaling.
- All-missing numerical columns in the fitted training input are identified and excluded.

### Categorical preprocessing

Low-cardinality categorical variables use:

- Explicit missing-category handling.
- OneHotEncoder with `handle_unknown="ignore"`.

High-cardinality categorical variables use:

- Training-fitted frequency encoding.
- Explicit missing-category representation.
- Zero frequency for categories unseen during training.

### Model integration

The preprocessing and estimator are combined through a scikit-learn `Pipeline`.

Four promising models carried forward from Phase 12 were evaluated:

1. Logistic Regression.
2. Random Forest.
3. HistGradientBoosting.
4. XGBoost.

Numerical standardization was applied to Logistic Regression. The tree-based estimators used unscaled numerical features.

HistGradientBoosting received dense input for compatibility, while the other models retained sparse-compatible output.

## 4. Leakage prevention

The following controls were implemented:

- `TransactionID` and `isFraud` are excluded from model predictors.
- Feature groups and cardinality are inferred using training data only.
- Numerical imputation statistics are fitted on training rows.
- StandardScaler statistics are fitted on training rows.
- One-hot category vocabularies are learned from training rows.
- Frequency maps are learned from training rows.
- Validation uses the fitted training transformations without updating them.
- Unseen one-hot categories are ignored.
- Unseen frequency-encoded categories receive zero.
- The input schema is checked before transformation.
- The final chronological test partition is not used.

This design allows each future temporal cross-validation fold to fit a fresh preprocessing pipeline using only its own training observations.

## 5. Model results

The four end-to-end pipelines were evaluated on the same training and validation samples.

| Model | Average Precision | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| HistGradientBoosting | 0.368986 | 0.820570 | 0.764706 | 0.232143 | 0.356164 |
| XGBoost | 0.360572 | 0.809748 | 0.197647 | 0.500000 | 0.283305 |
| Random Forest | 0.354433 | 0.827444 | 0.838710 | 0.154762 | 0.261307 |
| Logistic Regression | 0.320962 | 0.796749 | 0.558442 | 0.255952 | 0.351020 |

Precision, recall, and F1 use the default probability threshold of 0.5.

## 6. Key findings

### 6.1 HistGradientBoosting

HistGradientBoosting achieved the highest Average Precision of 0.368986, making it a promising candidate for subsequent temporal cross-validation.

### 6.2 XGBoost

XGBoost achieved Average Precision of 0.360572 and recall of 0.500000. It continues to offer a relatively recall-oriented operating point with the training-derived class weighting strategy.

### 6.3 Random Forest

Random Forest achieved the highest ROC-AUC (0.827444) and precision (0.838710) among the four pipeline experiments.

### 6.4 Logistic Regression

Logistic Regression achieved Average Precision of 0.320962 and F1 of 0.351020. It remains useful as an interpretable linear reference model.

### 6.5 Comparison with Phase 12

HistGradientBoosting remained the top model by Average Precision in both phases.

The Phase 13 preprocessing statistics and categorical mappings were fitted on the 15,000-row training sample, whereas Phase 12 reused encodings fitted on the larger training partition. Consequently, the transformed feature count changed from 541 to 552.

The results should therefore not be interpreted as a controlled experiment isolating the effect of pipeline integration. The main objective of Phase 13 was to establish correct, reusable preprocessing architecture.

## 7. Generated deliverables

- `src/fraud_detection/pipelines.py`
- `tests/test_pipelines.py`
- `notebooks/06_leakage_safe_pipelines.ipynb`
- `reports/pipeline_model_results.csv`
- `reports/pipeline_feature_names.csv`

The fitted pipelines remain notebook objects. Permanent model saving and versioning are reserved for Phase 22.

## 8. Validation results

Focused pipeline tests:

```text
8 passed in 1.79s
```

Complete project test suite:

```text
121 passed in 2.62s
```

All four pipeline experiments executed successfully in the new notebook.

## 9. Limitations and next steps

- The pipeline comparison uses a 15,000-row training sample and a 5,000-row validation sample.
- Hyperparameters have not yet been systematically optimized.
- Temporal cross-validation across expanding chronological folds has not yet been performed.
- The final model has not been selected.
- Final-test evaluation remains reserved for the designated final evaluation phase.

### Phase 13 conclusion

Phase 13 established a reusable leakage-safe preprocessing and model pipeline.

Numerical imputation and scaling, categorical handling, one-hot encoding, frequency encoding, and model estimation are now combined within one fitted scikit-learn pipeline.

The implementation passed all 121 project tests, and the four model pipelines completed their validation experiments.

**Phase 13 — Leakage-Safe Scikit-learn Pipelines is complete.** The next phase is temporal cross-validation to investigate model stability across chronological validation folds.
