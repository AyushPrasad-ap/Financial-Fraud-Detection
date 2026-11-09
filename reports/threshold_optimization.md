# Phase 17 — Threshold Optimization

**Status:** Implementation, threshold experiments, validation analysis, and unit-test validation complete.

## 1. Objective

Optimize the classification threshold for the fraud-detection models using predicted probabilities from Phase 16.

The objective is to understand how different thresholds affect precision, recall, F1-score, false-positive rate, and the number of transactions flagged for investigation.

The phase also identifies two candidate operating points:

1. The threshold that maximizes validation F1-score.
2. The threshold that maximizes recall while maintaining a false-positive rate of no more than 1%.

No model retraining was performed. The validation predictions generated in Phase 16 were reused.

## 2. Evaluation setup

| Attribute | Configuration |
|---|---|
| Validation rows | 88,581 |
| Fraudulent transactions | 3,042 |
| Legitimate transactions | 85,539 |
| Validation fraud prevalence | 3.4341% |
| Models evaluated | HistGradientBoosting and XGBoost |
| Threshold range | 0.01 to 0.99 |
| Threshold step | 0.01 |
| Primary selection metric | F1-score |
| Additional operating constraint | FPR <= 1% |
| Final test partition | Excluded |

Each model was evaluated at 99 probability thresholds.

## 3. Threshold evaluation methodology

For each threshold, predicted probabilities were converted into binary decisions:

- Probability greater than or equal to the threshold: fraud alert.
- Probability below the threshold: legitimate transaction prediction.

The following metrics were calculated:

- Precision
- Recall
- F1-score
- False Positive Rate
- True Positives
- False Positives
- True Negatives
- False Negatives
- Total number of alerts
- Alert rate

Two operating-point selection strategies were implemented.

### Maximum F1 strategy

Selects the evaluated threshold with the highest validation F1-score. Ties are resolved by higher recall and then by a higher threshold.

### FPR-constrained strategy

Selects the evaluated threshold with the highest validation recall, subject to:

FPR <= 1%

Ties are resolved by higher precision and then by a higher threshold.

The 1% false-positive-rate limit is an illustrative operational scenario, not a confirmed business requirement.

## 4. HistGradientBoosting results

### 4.1 Maximum F1 threshold

**Selected threshold: 0.21**

| Metric | Result |
|---|---:|
| Precision | 0.5879 |
| Recall | 0.4980 |
| F1-score | 0.539242 |
| False Positive Rate | 1.2415% |
| Total alerts | 2,577 |
| True Positives | 1,515 |
| False Positives | 1,062 |
| False Negatives | 1,527 |

This operating point provides the strongest F1-score among the evaluated thresholds, balancing fraud detection and alert precision.

### 4.2 FPR-constrained threshold

**Selected threshold: 0.25**

| Metric | Result |
|---|---:|
| Precision | 0.6288 |
| Recall | 0.4645 |
| F1-score | 0.534317 |
| False Positive Rate | 0.9750% |
| Total alerts | 2,247 |
| True Positives | 1,413 |
| False Positives | 834 |
| False Negatives | 1,629 |

This threshold satisfies the illustrative 1% FPR limit while preserving a relatively high recall.

Compared with the maximum-F1 threshold, it produces 228 fewer alerts and 228 fewer false positives, while detecting 102 fewer fraudulent transactions.

## 5. XGBoost results

### 5.1 Maximum F1 threshold

**Selected threshold: 0.80**

| Metric | Result |
|---|---:|
| Precision | 0.5612 |
| Recall | 0.4490 |
| F1-score | 0.498904 |
| False Positive Rate | 1.2486% |
| Total alerts | 2,434 |
| True Positives | 1,366 |
| False Positives | 1,068 |
| False Negatives | 1,676 |

### 5.2 FPR-constrained threshold

**Selected threshold: 0.83**

| Metric | Result |
|---|---:|
| Precision | 0.6173 |
| Recall | 0.4109 |
| F1-score | 0.493389 |
| False Positive Rate | 0.9060% |
| Total alerts | 2,025 |
| True Positives | 1,250 |
| False Positives | 775 |
| False Negatives | 1,792 |

The FPR-constrained operating point reduces false alerts while keeping the false-positive rate below 1%.

## 6. Comparison of selected operating points

| Model | Strategy | Threshold | Precision | Recall | F1 | FPR | Alerts |
|---|---|---:|---:|---:|---:|---:|---:|
| HistGradientBoosting | Maximum F1 | 0.21 | 0.5879 | 0.4980 | 0.539242 | 1.2415% | 2,577 |
| HistGradientBoosting | FPR <= 1% | 0.25 | 0.6288 | 0.4645 | 0.534317 | 0.9750% | 2,247 |
| XGBoost | Maximum F1 | 0.80 | 0.5612 | 0.4490 | 0.498904 | 1.2486% | 2,434 |
| XGBoost | FPR <= 1% | 0.83 | 0.6173 | 0.4109 | 0.493389 | 0.9060% | 2,025 |

HistGradientBoosting achieved a higher F1-score at both corresponding operating strategies.

## 7. Interpretation of threshold trade-offs

The experiments demonstrate that changing the threshold directly affects the number of transactions flagged for investigation.

For HistGradientBoosting:

| Threshold | Precision | Recall | Alerts | FPR |
|---|---:|---:|---:|---:|
| 0.20 | 0.5715 | 0.5056 | 2,691 | 1.35% |
| 0.40 | 0.7615 | 0.3905 | 1,560 | 0.43% |
| 0.50 | 0.8175 | 0.3504 | 1,304 | 0.28% |
| 0.60 | 0.8659 | 0.3120 | 1,096 | 0.17% |
| 0.80 | 0.9214 | 0.2235 | 738 | 0.07% |

Lower thresholds increase the number of fraud cases detected but also increase false alerts.

Higher thresholds generate fewer alerts and generally improve precision, but miss a greater proportion of fraudulent transactions.

The choice of operating threshold therefore depends on investigation capacity and the relative costs of false alerts and missed fraud.

## 8. Recommended operating points

HistGradientBoosting remains the preferred candidate based on the earlier temporal cross-validation and full-validation evaluation.

Two operating points are retained:

- **0.21:** Preferred when maximizing the balance between precision and recall.
- **0.25:** Preferred when operating under the illustrative 1% false-positive-rate constraint.

The 0.25 threshold is a reasonable operational candidate because it reduces alert volume while maintaining substantial fraud detection capability.

Neither threshold is declared the final production threshold. The final decision should account for operational costs and investigation capacity.

The threshold optimization uses the validation labels, so the selected values are subject to validation-selection optimism. They must not be presented as independent test performance.

## 9. Leakage prevention

- Phase 16 predicted probabilities were reused.
- No model retraining was performed.
- Thresholds were selected using validation labels only.
- The final chronological test partition was not accessed.
- No threshold decision was based on final-test performance.

The saved validation decisions will be reused in subsequent error-analysis work.

## 10. Generated deliverables

- `src/fraud_detection/threshold_optimization.py`
- `tests/test_threshold_optimization.py`
- `notebooks/10_threshold_optimization.ipynb`
- `reports/threshold_metrics_by_model.csv`
- `reports/threshold_selection_summary.csv`
- `reports/threshold_operating_points.csv`
- `reports/figures/22_threshold_tradeoffs.png`
- `data/processed/phase17_validation_decisions.csv`

The validation decision file retains transaction identifiers, timestamps, actual labels, and model-specific classification decisions for the selected thresholds. It must remain uncommitted.

## 11. Validation results

Focused threshold-optimization tests:

```text
10 passed in 1.55s
```

Complete project test suite:

```text
156 passed in 3.07s
```

The notebook successfully evaluated 99 thresholds for each model and passed the monotonicity checks for alert counts, false positives, true positives, false-positive rate, and recall.

## Phase 17 conclusion

Phase 17 successfully demonstrated how probability thresholds influence fraud detection and investigation workload.

HistGradientBoosting achieved the best validation F1-score at threshold 0.21 and satisfied the illustrative 1% FPR constraint at threshold 0.25.

XGBoost required higher thresholds because its predicted probabilities were less well calibrated in Phase 16.

HistGradientBoosting remains the leading candidate, with thresholds 0.21 and 0.25 carried forward for further analysis.

**Phase 17 — Threshold Optimization is complete.** The next phase is Phase 18 — Error Analysis, where false positives, false negatives, temporal performance, and feature-specific failure patterns will be investigated.
