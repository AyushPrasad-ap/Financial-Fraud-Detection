# Phase 21 — Final Unseen Test Report

**Status:** Final model refit, final chronological holdout evaluation, and project test-suite validation complete.

## 1. Objective

Evaluate the selected fraud-detection model on the final 15% chronological holdout after all model, feature, hyperparameter, and threshold decisions were made using the earlier development and validation data.

The final model was refitted using the original training and validation partitions combined. The selected HistGradientBoosting configuration and the Phase 20 primary threshold of 0.21 were retained unchanged.

The final test evaluation reports:

- PR-AUC / Average Precision
- ROC-AUC
- Precision
- Recall
- F1-score
- False Positive Rate
- Confusion matrix
- Probability calibration
- Precision@K and Recall@K

## 2. Frozen model and operating configuration

| Item | Frozen selection |
|---|---|
| Model | `HistGradientBoostingClassifier` |
| Primary threshold | 0.21 |
| Threshold-selection strategy | Maximum validation F1 |
| Alternative validation threshold | 0.25, conditional on an illustrative FPR limit of 1% |
| Preprocessing | Existing Phase 13 `build_fraud_pipeline` |
| Numeric scaling | Disabled, as in the selected Phase 13 pipeline |
| Low-cardinality threshold | 20 |
| Dense output | Enabled |
| Random state | 42 |

The final estimator retained the Phase 15 tuned hyperparameters:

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

No model or threshold selection was performed using final test performance.

## 3. Chronological data partitions

The original chronological 70/15/15 split was preserved.

| Partition | Rows | Use in Phase 21 |
|---|---:|---|
| Original training | 413,378 | Model development |
| Original validation | 88,581 | Model development and threshold selection |
| Combined training + validation | 501,959 | Final model fitting |
| Final chronological test | 88,581 | One-time final evaluation |
| **Total labelled transactions** | **590,540** | |

The combined training and validation partition had a fraud prevalence of 3.5023%. The final test partition contained 3,083 fraudulent transactions, corresponding to a prevalence of 3.4804%.

## 4. Full-dataset feature engineering and consistency check

The Phase 8 feature-engineering sequence was applied to the complete chronologically ordered transaction feature data:

1. Time features
2. Transaction amount features
3. Missingness features
4. Past-only frequency features
5. Categorical combinations
6. Past-only historical behavioral features

The target column was removed from the feature-engineering input before these transformations. The model input dataset did not include `isFraud` or `TransactionID` as predictors.

The complete engineered feature file contained 590,540 rows and 473 columns, including transaction metadata. The model received 472 predictor columns after `TransactionID` was removed.

### Consistency verification

The regenerated feature values for the first 501,959 transactions were compared with the existing Phase 8 development dataset.

| Check | Result |
|---|---|
| Engineered feature columns compared | 40 |
| Transactions compared | 501,959 |
| Feature consistency | Passed |
| Existing Phase 8 development feature values | Matched |

This check confirms that generating the strictly past-only features over the complete ordered transaction sequence did not change the compared Phase 8 feature values in the original train and validation period.

Full feature engineering completed in approximately 29.97 seconds.

## 5. Final model fitting

The complete Phase 13 preprocessing and HistGradientBoosting pipeline was refitted using all 501,959 training and validation observations.

| Attribute | Result |
|---|---:|
| Training observations | 501,959 |
| Predictor columns | 472 |
| Training fraud prevalence | 3.5023% |
| Training runtime | 212.24 seconds |
| Training runtime in minutes | Approximately 3.54 minutes |

All preprocessing components were fitted as part of the pipeline on the combined development data. The final test feature rows were transformed using those fitted preprocessing components.

## 6. Final test prediction procedure

The final 88,581 test feature rows were passed to the fitted pipeline to generate positive-class fraud probabilities. The frozen threshold of 0.21 was applied to form binary fraud-alert decisions.

| Attribute | Result |
|---|---:|
| Test transactions scored | 88,581 |
| Prediction runtime | 8.91 seconds |
| Frozen threshold | 0.21 |
| Prediction output | `data/processed/phase21_final_test_predictions.csv` |

The probability predictions and thresholded decisions were saved before the final test labels were aligned with predictions for evaluation.

### Target-use and leakage note

The notebook initially reads the merged labelled source dataframe to establish the chronological boundaries and obtain the training-plus-validation target vector. It then removes `isFraud` from the feature-engineering input before applying the Phase 8 transformations. Only the first 85% target values are used to fit the final pipeline. The final test target values are not used in feature engineering, preprocessing fitting, estimator fitting, or threshold selection; they are aligned with the already generated predictions for the final evaluation. Thus, the model and feature pipeline do not use test labels as predictors or fitting information.

## 7. Final unseen test metrics

The selected HistGradientBoosting pipeline was evaluated using the frozen threshold of 0.21.

| Metric | Final test result |
|---|---:|
| Accuracy | 0.967657 |
| Precision | 0.536021 |
| Recall | 0.526111 |
| F1-score | 0.531020 |
| ROC-AUC | 0.910311 |
| Average Precision / PR-AUC | 0.554651 |
| False Positive Rate | 0.016421 |
| Brier Score | 0.021414 |
| Precision@100 | 0.970000 |
| Recall@100 | 0.031463 |

### Interpretation

The final test Average Precision was 0.554651 and ROC-AUC was 0.910311, indicating that the model retained strong fraud-ranking performance on the later chronological holdout.

At threshold 0.21, precision was 0.536021 and recall was 0.526111. The model identified slightly more than half of the fraudulent transactions in the final test period. The corresponding false-positive rate was 1.6421%.

The top 100 highest-scoring transactions across the complete final test period contained 97 actual fraudulent transactions, giving Precision@100 of 0.97. Recall@100 was 0.031463, meaning these 100 transactions captured approximately 3.15% of all fraud in the test partition. These are overall test-period top-100 metrics, not daily top-100 metrics.

## 8. Final test confusion matrix

| | Predicted legitimate | Predicted fraud |
|---|---:|---:|
| Actual legitimate | 84,094 | 1,404 |
| Actual fraud | 1,461 | 1,622 |

The model correctly identified 1,622 fraudulent transactions and correctly classified 84,094 legitimate transactions. It generated 1,404 false alerts and missed 1,461 fraudulent transactions.

The total number of fraud alerts was 3,026 (1,622 true positives and 1,404 false positives).

The confusion matrix is saved as `reports/final_test_confusion_matrix.csv`, with its visualization saved as `reports/figures/27_final_test_confusion_matrix.png`.

## 9. Probability calibration

Probability calibration was evaluated using a 10-bin quantile-based calibration table and the Brier score.

**Final test Brier score: 0.021414.** Lower Brier scores indicate better probability accuracy.

| Bin | Mean predicted probability | Observed fraud rate |
|---:|---:|---:|
| 1 | 0.002693 | 0.001467 |
| 2 | 0.004066 | 0.001242 |
| 3 | 0.005339 | 0.003500 |
| 4 | 0.006847 | 0.004516 |
| 5 | 0.008682 | 0.006548 |
| 6 | 0.011169 | 0.009144 |
| 7 | 0.015195 | 0.010046 |
| 8 | 0.023177 | 0.019984 |
| 9 | 0.044168 | 0.041319 |
| 10 | 0.259473 | 0.250282 |

The observed fraud rates generally increase with the mean predicted probabilities. In the highest-probability bin, the mean predicted probability was approximately 25.95%, compared with an observed fraud rate of approximately 25.03%. The calibration curve is saved as `reports/figures/26_final_test_calibration.png`, and its underlying values are saved as `reports/final_test_calibration.csv`.

No probability-calibration transformation was fitted using the final test labels.

## 10. Validation versus final test comparison

| Metric | Validation | Final test |
|---|---:|---:|
| Average Precision | 0.557376 | 0.554651 |
| ROC-AUC | 0.911189 | 0.910311 |
| Precision at threshold 0.21 | 0.587893 | 0.536021 |
| Recall at threshold 0.21 | 0.498028 | 0.526111 |
| F1 at threshold 0.21 | 0.539242 | 0.531020 |
| Brier Score | 0.021226 | 0.021414 |

Average Precision decreased by 0.002725 and ROC-AUC decreased by 0.000878 between validation and final test. The Brier score increased slightly from 0.021226 to 0.021414.

The final test precision was lower than validation precision, while recall was higher. The F1-score remained relatively close. These results indicate similar ranking performance across the two chronological evaluation periods, while the threshold-based operating metrics show some change in the precision/recall balance.

## 11. Generated deliverables

- `notebooks/14_final_unseen_test.ipynb`
- `data/processed/feature_engineered_full.csv`
- `data/processed/phase21_final_test_predictions.csv`
- `reports/final_test_metrics.csv`
- `reports/final_test_confusion_matrix.csv`
- `reports/final_test_calibration.csv`
- `reports/figures/26_final_test_calibration.png`
- `reports/figures/27_final_test_confusion_matrix.png`

The full engineered feature file and transaction-level prediction file are local data artifacts and should remain excluded from source control according to the project's data-handling rules.

## 12. Validation and test-suite results

The complete project test suite was executed after Phase 21 implementation:

```text
171 passed in 6.78s
```

The Phase 21 notebook completed feature engineering, feature-consistency verification, final pipeline fitting, test prediction generation, label alignment, metric calculation, confusion-matrix generation, and calibration analysis without recorded execution errors or memory failures.

## Phase 21 conclusion

Phase 21 evaluated the frozen HistGradientBoosting pipeline on the final 88,581-row chronological holdout after refitting on all 501,959 training and validation transactions.

At the frozen threshold of 0.21, the model achieved Average Precision of 0.554651, ROC-AUC of 0.910311, precision of 0.536021, recall of 0.526111, and F1-score of 0.531020. Its Brier score was 0.021414. The overall top 100 test predictions achieved Precision@100 of 0.97.

The final test ranking metrics remained close to the validation results. No model, feature, hyperparameter, or threshold changes were made based on final test performance.

**Phase 21 — Final Unseen Test is complete.** The next phase is Phase 22 — Model Persistence & Versioning, where the complete preprocessing and estimator pipeline, model metadata, and frozen threshold configuration will be saved as versioned artifacts.
