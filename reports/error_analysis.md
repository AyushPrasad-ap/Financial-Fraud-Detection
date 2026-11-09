# Phase 18 — Error Analysis

**Status:** Implementation, unit-test validation, false-positive/false-negative analysis, temporal analysis, and feature-slice analysis complete.

## 1. Objective

Investigate where the selected fraud-detection models make incorrect predictions and identify recurring failure patterns.

The analysis follows the project outline:

1. False Positive Analysis
2. False Negative Analysis
3. Temporal Analysis
4. Feature-Slice Analysis
5. Failure Patterns
6. Potential Remedies

The objective is not only to measure the number of classification errors, but also to understand which transaction segments contribute to those errors.

No model retraining was performed. Predictions and classification decisions from Phases 16 and 17 were reused.

## 2. Evaluation setup

The analysis used the original chronological validation partition.

| Attribute | Configuration |
|---|---|
| Validation transactions | 88,581 |
| Fraudulent transactions | 3,042 |
| Validation fraud prevalence | 3.4341% |
| Primary model | HistGradientBoosting |
| Primary threshold | 0.25 |
| Additional HGB threshold | 0.21 |
| XGBoost comparison threshold | 0.83 |
| Final test partition | Excluded |

The primary error analysis uses HistGradientBoosting at threshold 0.25, corresponding to the illustrative FPR-constrained operating point from Phase 17.

The threshold 0.21 is retained as the maximum-F1 comparison, while XGBoost at 0.83 provides a competing model reference.

## 3. Overall classification errors

| Model scenario | Threshold | TP | FP | TN | FN | Alerts |
|---|---:|---:|---:|---:|---:|---:|
| HistGradientBoosting — Maximum F1 | 0.21 | 1,515 | 1,062 | 84,477 | 1,527 | 2,577 |
| HistGradientBoosting — FPR <= 1% | 0.25 | 1,413 | 834 | 84,705 | 1,629 | 2,247 |
| XGBoost — FPR <= 1% | 0.83 | 1,250 | 775 | 84,764 | 1,792 | 2,025 |

HistGradientBoosting at threshold 0.25 is the primary configuration for the remaining analysis.

It correctly identified 1,413 fraudulent transactions and generated 834 false alerts, while missing 1,629 fraudulent transactions.

## 4. False Positive Analysis

False positives represent legitimate transactions incorrectly classified as fraudulent.

The notebook inspected the 20 false positives with the highest HistGradientBoosting probabilities at threshold 0.25.

### Observed patterns

- The highest false-positive probabilities ranged approximately from 0.918 to 0.985.
- Most of the inspected transactions belonged to ProductCD C.
- All 20 selected examples had identity information available.
- Desktop devices appeared frequently, with some mobile transactions.
- Transaction amounts varied, with multiple examples belonging to the 100–500 amount bucket and lower-value buckets.
- Common email domains included Gmail and Yahoo.
- Historical card frequency and previous transaction counts varied substantially.

These examples demonstrate that incorrect high-confidence fraud predictions can occur even when identity information and historical transaction information are available.

They do not establish that any individual feature causes false-positive predictions.

## 5. False Negative Analysis

False negatives represent actual fraudulent transactions classified as legitimate.

The notebook inspected the 20 false negatives with the lowest HistGradientBoosting probabilities at threshold 0.25.

### Observed patterns

- Predicted fraud probabilities ranged approximately from 0.00197 to 0.00428.
- All 20 examples belonged to ProductCD W.
- All 20 had identity information unavailable.
- DeviceType was missing in all 20 inspected examples.
- Missing feature counts ranged approximately from 210 to 264.
- Most transaction amounts fell between 10 and 100, with some higher amounts.
- Previous card transaction counts varied substantially.

The model assigned extremely low fraud probabilities to these actual fraudulent transactions.

This suggests that transactions with unavailable identity/device information and ProductCD W require additional investigation.

## 6. Temporal Analysis

Error counts were summarized across elapsed-day groups derived from TransactionDT.

The analysis uses elapsed 24-hour periods rather than calendar dates because the dataset does not provide a known calendar-time reference for TransactionDT.

### Notable elapsed days

| Elapsed day | False Positives | False Negatives |
|---:|---:|---:|
| 132 | 16 | 73 |
| 133 | 16 | 79 |
| 141 | 29 | 82 |
| 147 | 36 | 54 |
| 148 | 63 | 49 |
| 149 | 35 | 39 |

### Key observations

- Elapsed day 141 recorded the highest false-negative count of 82.
- Elapsed day 148 recorded the highest false-positive count of 63.
- Days 132 and 133 also showed elevated false-negative counts.
- Error counts fluctuated throughout the validation period.

These patterns reinforce the importance of temporal monitoring and further investigation of changing transaction distributions.

The plot is saved as:

`reports/figures/23_temporal_error_analysis.png`

## 7. Feature-Slice Analysis

### 7.1 ProductCD

| ProductCD | Transactions | Fraud count | Fraud rate | FP | FN | Recall |
|---|---:|---:|---:|---:|---:|---:|
| C | 9,125 | 1,150 | 12.60% | 381 | 281 | 75.57% |
| W | 72,291 | 1,485 | 2.05% | 307 | 1,195 | 19.53% |
| H | 2,350 | 140 | 5.96% | 66 | 38 | 72.86% |
| R | 3,365 | 160 | 4.75% | 64 | 42 | 73.75% |
| S | 1,450 | 107 | 7.38% | 16 | 73 | 31.78% |

ProductCD W accounts for approximately 73.4% of all false negatives.

Despite having a lower fraud prevalence than ProductCD C, its substantially larger transaction volume results in a high absolute number of missed fraudulent transactions.

Recall for ProductCD W is notably lower than for ProductCD C.

### 7.2 Identity availability

| Identity available | Transactions | Fraud count | Fraud rate | FP | FN | Recall |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 72,927 | 1,524 | 2.09% | 323 | 1,211 | 20.54% |
| 1 | 15,654 | 1,518 | 9.70% | 511 | 418 | 72.46% |

Transactions without identity information account for approximately 74.3% of all false negatives.

Transactions with identity information available have substantially higher fraud prevalence and model recall.

However, this group also contributes 511 false positives, illustrating that higher fraud prevalence does not eliminate incorrect fraud alerts.

### 7.3 DeviceType

| DeviceType | Transactions | Fraud count | FP | FN | Recall |
|---|---:|---:|---:|---:|---:|
| Missing | 73,350 | 1,553 | 329 | 1,231 | 20.73% |
| Desktop | 8,741 | 849 | 275 | 212 | 75.03% |
| Mobile | 6,490 | 640 | 230 | 186 | 70.94% |

Transactions with missing DeviceType account for approximately 75.6% of all false negatives.

Desktop and mobile transactions have substantially higher recall in this validation evaluation.

This observation is consistent with the identity-availability results, although the two slices should not be treated as independent or causal explanations.

### 7.4 Transaction amount

| Amount bucket | Transactions | FP | FN | Recall |
|---|---:|---:|---:|---:|
| 100–less than 500 | 32,050 | 283 | 654 | 35.88% |
| 10–less than 50 | 27,497 | 266 | 423 | 55.14% |
| 50–less than 100 | 24,291 | 125 | 405 | 48.99% |
| 500–less than 1,000 | 2,445 | 76 | 102 | 46.60% |
| Less than 10 | 1,144 | 64 | 22 | 63.93% |
| 1,000+ | 1,154 | 20 | 23 | 30.30% |

The 100–less than 500 amount bucket contributes the largest number of false negatives, with 654 missed fraudulent transactions.

Missed fraud is therefore not limited to very low-value transactions.

### 7.5 Time bucket

| Time bucket | Transactions | Fraud count | FP | FN | Recall |
|---|---:|---:|---:|---:|---:|
| 00–05 | 20,161 | 793 | 260 | 366 | 53.85% |
| 06–11 | 4,095 | 295 | 60 | 105 | 64.41% |
| 12–17 | 27,854 | 717 | 212 | 444 | 38.08% |
| 18–23 | 36,471 | 1,237 | 302 | 714 | 42.28% |

The 18–23 time bucket contributes the largest number of false negatives.

The 12–17 bucket also exhibits relatively weak recall.

### 7.6 Missingness

| Missingness bucket | Transactions | Fraud count | FP | FN |
|---|---:|---:|---:|---:|
| 51+ missing | 88,424 | 3,042 | 832 | 1,629 |
| 11–50 missing | 157 | 0 | 2 | 0 |

Almost the entire validation partition belongs to the 51+ missing category.

All validation fraud transactions also belong to this group. Consequently, the 100% false-negative share for this category reflects the highly imbalanced distribution of the missingness buckets rather than a standalone causal finding.

The current buckets provide limited segmentation value and could be refined in a future diagnostic experiment if required.

### 7.7 Historical card-frequency bands

| Card frequency group | Transactions | Fraud count | FP | FN | Recall |
|---|---:|---:|---:|---:|---:|
| High frequency | 43,953 | 1,616 | 466 | 826 | 48.89% |
| Low frequency | 43,953 | 1,391 | 358 | 791 | 43.13% |
| No prior history | 675 | 35 | 10 | 12 | 65.71% |

Both high- and low-frequency card groups contribute substantial false-negative counts.

The current findings do not establish one historical-frequency category as the dominant source of model failure.

## 8. Threshold comparison

| Model scenario | Threshold | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|
| HistGradientBoosting — Maximum F1 | 0.21 | 1,515 | 1,062 | 84,477 | 1,527 |
| HistGradientBoosting — FPR <= 1% | 0.25 | 1,413 | 834 | 84,705 | 1,629 |
| XGBoost — FPR <= 1% | 0.83 | 1,250 | 775 | 84,764 | 1,792 |

Moving HistGradientBoosting from 0.21 to 0.25 reduces false positives by 228 but increases false negatives by 102.

This illustrates the operational trade-off between investigation workload and missed fraud.

## 9. Main failure patterns

The most important findings from the error analysis are:

1. ProductCD W is the largest missed-fraud segment, contributing approximately 73.4% of false negatives.
2. Transactions without identity information contribute approximately 74.3% of false negatives.
3. Missing DeviceType transactions contribute approximately 75.6% of false negatives.
4. The 100–less than 500 amount bucket contains the largest number of missed fraudulent transactions.
5. Temporal error counts fluctuate, with notable spikes in false positives and false negatives on particular elapsed days.
6. The existing missingness buckets are highly skewed and provide limited additional diagnostic resolution.

These findings are based on overlapping validation feature slices and should not be interpreted as independent or causal effects.

## 10. Potential remedies

The following improvements are recommended for investigation in subsequent project work:

| Observed failure | Potential remedy |
|---|---|
| Low recall for ProductCD W | Investigate ProductCD-specific feature interactions and model behavior |
| Poor recall when identity is unavailable | Revisit missingness interactions and alternative handling of unavailable identity signals |
| Poor recall with missing device information | Investigate whether additional device or identity-independent behavioral signals can help |
| Missed mid-value transactions | Examine interactions between transaction amount, product, time and historical activity |
| Temporal error spikes | Add temporal drift and error-rate monitoring |
| Broad missingness category | Consider more informative missingness segmentation |
| High-confidence false positives | Investigate repeated transaction patterns and combinations of entity-related features |

These are potential remedies, not implemented model changes. Any modification must be assessed through leakage-safe training and temporal validation.

Segment-specific thresholds should not be introduced without additional validation because they can overfit particular transaction groups.

## 11. Generated deliverables

- `src/fraud_detection/error_analysis.py`
- `tests/test_error_analysis.py`
- `notebooks/11_error_analysis.ipynb`
- `reports/error_summary_by_model_threshold.csv`
- `reports/top_false_positives.csv`
- `reports/top_false_negatives.csv`
- `reports/temporal_error_analysis.csv`
- `reports/feature_slice_error_analysis.csv`
- `reports/threshold_error_comparison.csv`
- `reports/top_false_positive_slices.csv`
- `reports/top_false_negative_slices.csv`
- `reports/figures/23_temporal_error_analysis.png`

The transaction-level error examples and associated validation labels must remain uncommitted.

## 12. Validation results

Focused Phase 18 tests:

```text
8 passed in 0.62s
```

Complete project test suite:

```text
164 passed in 3.54s
```

All expected feature slices were available, feature matching succeeded for all 88,581 validation transactions, and no execution errors or warnings were captured in the notebook.

## Phase 18 conclusion

Phase 18 successfully investigated false positives, false negatives, temporal error patterns, and feature-specific classification behavior.

ProductCD W, missing identity information, missing device information, and mid-value transaction amounts emerged as important areas for further investigation.

HistGradientBoosting remains the leading model candidate, but its errors are not distributed uniformly across transaction groups or time.

The findings provide concrete directions for feature investigation, operational monitoring, and model explainability.

**Phase 18 — Error Analysis is complete.** The next phase is Phase 19 — Model Explainability, where permutation importance and SHAP will be used to understand global feature influence and individual transaction predictions.
