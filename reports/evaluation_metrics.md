# Phase 16 — Evaluation Metrics

**Status:** Implementation, unit-test validation, full-validation evaluation, and metric analysis complete.

## 1. Objective

Evaluate the tuned HistGradientBoosting and XGBoost models using classification, ranking, operational investigation, and probability-calibration metrics.

Average Precision remains the primary ranking metric because the dataset contains approximately 3.5% fraudulent transactions.

The evaluation also considers investigation capacity through transaction-level Precision@K and Recall@K, together with probability reliability using the Brier score and calibration curves.

## 2. Evaluation setup

Both models were refitted using the complete chronological training partition and evaluated on the original chronological validation partition.

| Attribute | Configuration |
|---|---|
| Training rows | 413,378 |
| Validation rows | 88,581 |
| Training fraud rate | 3.5169% |
| Validation fraud rate | 3.4341% |
| Validation fraud count | 3,042 |
| Models evaluated | HistGradientBoosting, XGBoost |
| Primary ranking metric | Average Precision |
| Default classification threshold | 0.5 |
| Overall investigation capacity | Top 100 transactions |
| Daily investigation capacity | Top 100 transactions per elapsed day |

The final chronological test partition was not used.

The tuned configurations from Phase 15 were reused.

XGBoost calculated its `scale_pos_weight` from the complete training partition as approximately 27.4343.

## 3. Classification and ranking metrics

The following metrics were calculated:

- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision
- False Positive Rate
- Brier Score

### Validation results

| Metric | HistGradientBoosting | XGBoost |
|---|---:|---:|
| Accuracy | 0.981? | 0.?? |
| Precision | 0.817485 | 0.203073 |
| Recall | 0.350427 | 0.721236 |
| F1-score | 0.490566 | 0.316915 |
| ROC-AUC | 0.911189 | 0.899683 |
| Average Precision | 0.557376 | 0.503704 |
| False Positive Rate | 0.002782 | 0.100656 |
| Brier Score | 0.021226 | 0.090834 |

Precision, recall, F1-score, and False Positive Rate use the default threshold of 0.5.

Accuracy is not included in the comparison table because the primary purpose of the evaluation is to understand minority-class detection and ranking performance. It is available in the generated summary CSV.

### 3.1 HistGradientBoosting

HistGradientBoosting achieved the higher Average Precision of 0.557376 and ROC-AUC of 0.911189.

At threshold 0.5, it achieved precision of 0.817485 and recall of 0.350427. Its False Positive Rate was approximately 0.2782%.

This indicates strong fraud-ranking performance and relatively few false alerts, but it misses a substantial proportion of fraudulent transactions at the default threshold.

### 3.2 XGBoost

XGBoost achieved Average Precision of 0.503704 and ROC-AUC of 0.899683.

Its recall was substantially higher at 0.721236, but precision was lower at 0.203073. Its False Positive Rate was approximately 10.0656%.

This represents a more recall-oriented operating point with a substantially greater false-alert burden.

## 4. Overall top-K investigation metrics

The overall transaction-level top-100 results were:

| Metric | HistGradientBoosting | XGBoost |
|---|---:|---:|
| Precision@100 | 1.000000 | 1.000000 |
| Recall@100 | 0.032873 | 0.032873 |
| Transactions selected | 100 | 100 |
| Fraudulent transactions caught | 100 | 100 |

Both models ranked 100 actual fraudulent transactions among their highest-scoring 100 validation predictions.

These metrics describe the full validation period and should not be confused with the per-day investigation results.

## 5. Daily investigation-capacity metrics

Transactions were grouped using `elapsed_day`, representing 24-hour intervals derived from `TransactionDT`. This is not a calendar-day interpretation because the dataset's actual time reference is unknown.

For each elapsed day, the highest-scoring 100 transactions were selected, or all transactions when the group contained fewer than 100 rows.

### Daily results

| Metric | HistGradientBoosting | XGBoost |
|---|---:|---:|
| Mean daily Precision@100 | 0.494242 | 0.458788 |
| Mean daily Recall@100 | 0.542076 | 0.503690 |
| Pooled daily Precision@100 | 0.494242 | 0.458788 |
| Pooled daily Recall@100 | 0.536160 | 0.497699 |

HistGradientBoosting achieved better daily investigation precision and recall in this evaluation.

The mean daily metrics give each elapsed day equal weight. Pooled metrics aggregate transaction-level results across the complete daily top-100 selection.

These results provide a more operationally meaningful view than overall top-100 metrics alone.

## 6. Probability calibration

Probability calibration was evaluated using:

- Brier Score
- Quantile-based calibration curve with 10 bins

The Brier score measures the accuracy of predicted probabilities, with lower values indicating better probability accuracy.

| Model | Brier Score |
|---|---:|
| HistGradientBoosting | 0.021226 |
| XGBoost | 0.090834 |

HistGradientBoosting achieved a substantially lower Brier score.

The calibration curve showed that HistGradientBoosting predictions were relatively close to the perfect-calibration reference across the observed probability range.

XGBoost's calibration curve was substantially below the diagonal, indicating that its predicted probabilities were generally higher than the observed fraud frequencies in the corresponding bins.

For example, an XGBoost calibration bin with an average predicted probability around 0.72 had an observed fraud rate around 0.235.

This indicates overestimation of fraud risk in that probability range.

The calibration comparison is descriptive; no separate probability-calibration model was fitted in this phase.

The figure is saved as:

`reports/figures/21_calibration_curves.png`

## 7. Key findings

1. HistGradientBoosting achieved the highest Average Precision and ROC-AUC on the complete chronological validation period.
2. HistGradientBoosting demonstrated substantially higher precision and a lower False Positive Rate at the default threshold.
3. XGBoost demonstrated higher recall but generated significantly more false alerts.
4. Both models achieved 100% Precision@100 over the complete validation period.
5. Daily top-100 results favored HistGradientBoosting in both mean and pooled precision and recall.
6. HistGradientBoosting showed better probability calibration, supported by its lower Brier score and calibration-curve behavior.

These results reinforce the leading position of HistGradientBoosting, while XGBoost remains a valuable higher-recall alternative.

## 8. Generated deliverables

- `src/fraud_detection/evaluation.py`
- `tests/test_evaluation.py`
- `notebooks/09_evaluation_metrics.ipynb`
- `reports/evaluation_metrics_summary.csv`
- `reports/daily_precision_recall_at_100.csv`
- `reports/calibration_curve_data.csv`
- `reports/figures/21_calibration_curves.png`
- `data/processed/phase16_validation_predictions.csv`

The saved validation predictions preserve the transaction identifier, elapsed timestamp information, actual labels, and both model probabilities. They will be reused for threshold optimization and error analysis.

The predictions contain labeled transaction data and must remain uncommitted.

## 9. Leakage prevention

- Both models were fitted using the complete chronological training partition.
- The original validation partition was used only for evaluation.
- No final-test observations or labels were used.
- Evaluation metrics were calculated from validation labels and predicted probabilities.
- Threshold-dependent metrics were calculated at 0.5 for descriptive comparison only.
- No probability calibration transformation or threshold optimization was performed.

## 10. Validation results

Focused evaluation tests:

```text
9 passed in 4.57s
```

Complete project test suite:

```text
146 passed in 3.05s
```

Both models completed training and validation prediction successfully. The notebook saved all evaluation CSV outputs and the calibration figure.

## Phase 16 conclusion

Phase 16 successfully evaluated the tuned HistGradientBoosting and XGBoost models using classification, ranking, investigation-capacity, and probability-calibration metrics.

HistGradientBoosting emerged as the stronger overall candidate due to its higher Average Precision, ROC-AUC, precision, lower false-positive rate, and better Brier score.

XGBoost remains an alternative where recall is prioritized and a higher false-alert volume is acceptable.

**Phase 16 — Evaluation Metrics is complete.** The next phase is Phase 17 — Threshold Optimization, where the classification threshold will be selected using validation predictions and operational precision/recall trade-offs.
