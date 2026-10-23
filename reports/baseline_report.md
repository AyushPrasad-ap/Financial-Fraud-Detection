# Phase 7 — Baseline Results and Interpretation

## Objective

Establish simple reference models before feature engineering and more advanced experimentation. All reported metrics are from the chronological validation period; the final chronological test period was not used for model comparison.

## Experimental setup

- Dataset: IEEE-CIS joined transaction and identity data.
- Train split: 413,378 rows (chronologically earliest 70%; fraud rate 3.5169%).
- Validation split: 88,581 rows (next 15%; fraud rate 3.4341%).
- Split implementation: `src/data/split.py`, via `split_dataframe_chronologically`.
- Predictors: all columns except target `isFraud` and identifier `TransactionID`.
- Numeric features: 401; categorical/string features: 31.
- Final test period: reserved for the later final evaluation and not used in these baseline metrics.

## Validation results

| Model | Accuracy | Average Precision | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| DummyClassifier | 0.965659 | 0.034341 | 0.500000 | 0.000000 | 0.000000 | 0.000000 |
| LogisticRegression | 0.764577 | 0.390005 | 0.846007 | 0.103685 | 0.765943 | 0.182645 |
| DecisionTree_depth5 | 0.971010 | 0.255387 | 0.707944 | 0.806995 | 0.204799 | 0.326691 |

## Baseline 0 — Dummy Classifier

The `most_frequent` Dummy Classifier predicts every transaction as legitimate. It reaches 96.5659% accuracy because legitimate transactions dominate the dataset, yet its precision, recall and F1 for fraud are all zero. Its Average Precision (0.034341) is approximately the validation fraud prevalence, and ROC-AUC is 0.5. This confirms that accuracy alone is not a useful success criterion for this imbalanced problem.

## Baseline 1 — Logistic Regression

The class-weighted Logistic Regression model improves Average Precision from 0.034341 to 0.390005 and ROC-AUC from 0.500000 to 0.846007. At the default 0.5 classification threshold, recall is 0.765943, while precision is 0.103685. It therefore identifies a large share of fraud cases but flags many legitimate transactions as well. Accuracy (0.764577) is lower than the dummy model's accuracy because it identifies minority-class cases rather than predicting every case as legitimate. The solver converged after 485 iterations out of the configured maximum of 1,000.

## Baseline 2 — Shallow Decision Tree

The depth-5 Decision Tree achieves the highest accuracy (0.971010), precision (0.806995) and F1 (0.326691) among these baselines at the default prediction rule. However, its recall is only 0.204799, so it identifies a much smaller portion of fraud cases than Logistic Regression. Its Average Precision (0.255387) and ROC-AUC (0.707944) are also below Logistic Regression's, though both substantially outperform the dummy reference in ranking quality.

## Conclusions

1. The Dummy Classifier is a useful negative-control reference, not a usable fraud detector.
2. Logistic Regression is the strongest of these three baselines on the project's primary ranking metric, Average Precision, and also has the highest ROC-AUC and recall.
3. The shallow Decision Tree has much higher precision and F1 at the default prediction rule, but substantially lower recall. This illustrates the operational trade-off between catching more fraud and avoiding false alerts.
4. These results do not select the final model. They are initial validation baselines, before temporal cross-validation, feature engineering, systematic class-imbalance experiments, model tuning, calibration and threshold optimization.
5. No final-test performance is reported here. The final test split must remain reserved until modeling choices are frozen.

## Reproducibility notes and limitations

- Results are recorded to six decimal places as displayed in the saved notebook output.
- Logistic Regression used median imputation and scaling for numeric columns, constant-value imputation and one-hot encoding for categorical columns, and `class_weight="balanced"`. It converged in 485 iterations with `max_iter=1000` and `tol=1e-3`.
- The Decision Tree used median imputation for numeric columns, constant-value imputation and one-hot encoding for categorical columns, and `max_depth=5`. It did not use class weighting in this first baseline.
- The baseline preprocessing is part of each scikit-learn pipeline, so preprocessing statistics are fitted on training data only.
- The notebook's saved output is the evidence for these results; this report does not represent a fresh rerun of the models.

## Phase 7 completion status

- Dummy Classifier baseline: complete.
- Logistic Regression baseline: complete; convergence verified.
- Shallow Decision Tree baseline: complete.
- Validation metric comparison: complete.
- `reports/baseline_results.csv`: created from the saved validation results.

**Phase 7 — Build a Meaningful Baseline is complete.** The next phase in the locked roadmap is Phase 8 — Feature Engineering.
