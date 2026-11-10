# Phase 19 — Model Explainability

**Status:** Implementation, permutation importance, global SHAP analysis, local SHAP explanations, and validation complete.

## 1. Objective

Understand the predictions of the selected HistGradientBoosting fraud-detection model using two complementary explainability approaches:

1. Permutation Feature Importance.
2. SHAP (SHapley Additive Explanations).

The objective is to identify which original and transformed features influence model performance and individual fraud probabilities.

The analysis includes:
- Global feature importance.
- Top 20 transformed features by mean absolute SHAP contribution.
- Local explanations for a high-confidence fraud, false positive, false negative, and borderline transaction.

The final chronological test partition remains untouched.

## 2. Model and experimental setup

The tuned HistGradientBoosting configuration from Phase 15 was reproduced using the complete chronological training partition.

| Attribute | Configuration |
|---|---|
| Model | HistGradientBoostingClassifier |
| Training rows | 413,378 |
| Validation rows | 88,581 |
| Raw predictor columns | 472 |
| Transformed features | 541 |
| Primary evaluation metric | Average Precision |
| Local explanation threshold | 0.25 |
| Final test partition | Excluded |

The refitted model reproduced the saved Phase 16 validation probabilities with a maximum absolute difference of 0.000000000000 on the selected validation transactions.

This confirmed that the same model behavior was being explained.

## 3. Approach 1 — Permutation Feature Importance

Permutation importance was calculated using scikit-learn's `permutation_importance`.

### Experimental configuration

| Attribute | Value |
|---|---:|
| Validation sample | 2,500 transactions |
| Original input features | 472 |
| Repetitions per feature | 2 |
| Scoring metric | Average Precision |
| Parallel jobs | 1 |
| Runtime | Approximately 6.46 minutes |

Each feature was shuffled independently, and the resulting change in validation Average Precision was measured.

### Top 20 permutation features

| Rank | Feature | Mean importance |
|---:|---|---:|
| 1 | C1 | 0.091511 |
| 2 | C14 | 0.058977 |
| 3 | TransactionAmt | 0.051732 |
| 4 | C13 | 0.051659 |
| 5 | card6 | 0.031744 |
| 6 | D15 | 0.023899 |
| 7 | card1_prev_avg_amount | 0.021957 |
| 8 | addr1 | 0.019697 |
| 9 | C11 | 0.019297 |
| 10 | V294 | 0.018608 |
| 11 | V70 | 0.017257 |
| 12 | card1_product | 0.015109 |
| 13 | M6 | 0.014983 |
| 14 | V320 | 0.012836 |
| 15 | V53 | 0.011697 |
| 16 | V308 | 0.011669 |
| 17 | C5 | 0.010913 |
| 18 | M5 | 0.010644 |
| 19 | D4 | 0.010172 |
| 20 | M4 | 0.010029 |

### Interpretation

C1 and C14 are the two most influential original input features according to permutation importance.

TransactionAmt and C13 also show substantial importance.

The appearance of `card1_prev_avg_amount` and `card1_product` indicates that engineered historical and categorical-combination features contribute to the model's validation performance.

The V-series and D-series features also appear prominently in the ranking.

Permutation importance measures model reliance on an input feature under the evaluated validation sample. It does not imply a causal relationship.

## 4. Approach 2 — SHAP Global Explanation

### Explainer selection

The initial TreeExplainer implementation was incompatible with the selected HistGradientBoosting setup because its additivity check failed.

Instead of disabling validation or accepting incorrect explanations, the implementation was changed to SHAP `PermutationExplainer`.

The explainer uses a callable that returns positive-class fraud probabilities from the fitted HistGradientBoosting classifier.

This makes the SHAP output directly interpretable in fraud-probability units.

### SHAP experimental configuration

| Attribute | Value |
|---|---:|
| Explainer | PermutationExplainer |
| Background sample | 25 training transactions |
| Global validation sample | 40 transactions |
| Local explanation examples | 4 transactions |
| Total explained transactions | 44 |
| Transformed feature count | 541 |
| Permutation cycles | 2 |
| Runtime | Approximately 0.26 minutes |

The global SHAP ranking therefore represents a small exploratory validation sample rather than the entire validation partition.

### Top 20 features by mean absolute SHAP

| Rank | Transformed feature | Mean absolute SHAP |
|---:|---|---:|
| 1 | numeric__C1 | 0.015704 |
| 2 | numeric__C14 | 0.015070 |
| 3 | numeric__V258 | 0.015038 |
| 4 | numeric__TransactionAmt | 0.006975 |
| 5 | numeric__C11 | 0.005948 |
| 6 | numeric__C13 | 0.005761 |
| 7 | numeric__V70 | 0.005398 |
| 8 | numeric__C5 | 0.005074 |
| 9 | numeric__V165 | 0.005063 |
| 10 | numeric__email_domain_prev_avg_amount | 0.003763 |
| 11 | numeric__V91 | 0.003748 |
| 12 | numeric__V189 | 0.003466 |
| 13 | numeric__TransactionDT | 0.003335 |
| 14 | numeric__V156 | 0.003182 |
| 15 | high_cardinality__R_emaildomain_frequency_encoded | 0.002951 |
| 16 | numeric__C8 | 0.002592 |
| 17 | low_cardinality__card6_str::credit | 0.002375 |
| 18 | numeric__D3 | 0.002279 |
| 19 | low_cardinality__card6_str::debit | 0.002263 |
| 20 | low_cardinality__ProductCD_str::R | 0.002091 |

### Interpretation

C1 and C14 occupy the first two positions in the SHAP ranking, agreeing with the permutation importance results.

V258 is the third most influential transformed feature in the SHAP analysis.

Transaction amount, C11, C13, V70 and C5 also appear among the leading features.

Several engineered features have meaningful contributions:
- `email_domain_prev_avg_amount`
- `R_emaildomain_frequency_encoded`

Categorical representations of card type and ProductCD also appear in the top 20.

The agreement between the two explainability approaches provides additional evidence that several of these features are important to the fitted model.

However, SHAP values measure attribution to predictions, not causal influence.

## 5. Local SHAP Explanations

Four representative transactions were selected using the HistGradientBoosting probability and threshold 0.25.

### 5.1 High-confidence fraud

| Attribute | Result |
|---|---:|
| TransactionID | 3475473 |
| Actual label | Fraud |
| Predicted fraud probability | 0.995011 |

The strongest positive SHAP contributions included:

| Feature | SHAP contribution |
|---|---:|
| numeric__C14 | +0.189391 |
| numeric__V258 | +0.181313 |
| R_emaildomain frequency encoded | +0.054042 |
| numeric__V156 | +0.053018 |
| numeric__V70 | +0.049510 |
| numeric__V189 | +0.045796 |

These contributions pushed the model strongly towards a high fraud probability.

### 5.2 False positive

| Attribute | Result |
|---|---:|
| TransactionID | 3460732 |
| Actual label | Legitimate |
| Predicted fraud probability | 0.984602 |

Important positive contributions included:

| Feature | SHAP contribution |
|---|---:|
| numeric__C1 | +0.244853 |
| numeric__V258 | +0.163865 |
| numeric__C8 | +0.055729 |
| numeric__V189 | +0.041548 |
| Previous email-domain average amount | +0.037291 |

The model assigned an exceptionally high fraud probability to this legitimate transaction.

C1 and V258 were particularly influential in this individual explanation.

### 5.3 False negative

| Attribute | Result |
|---|---:|
| TransactionID | 3488003 |
| Actual label | Fraud |
| Predicted fraud probability | 0.249313 |

Important contributions included:

| Feature | SHAP contribution |
|---|---:|
| numeric__C14 | +0.086213 |
| numeric__C1 | -0.037714 |
| R_emaildomain frequency encoded | +0.026527 |
| numeric__id_17 | +0.025770 |
| card2 frequency encoded | +0.025269 |
| numeric__TransactionAmt | -0.024591 |
| numeric__C11 | -0.022909 |

Some features pushed the probability towards fraud, while others reduced it.

The final probability remained just below the 0.25 operating threshold.

### 5.4 Borderline transaction

| Attribute | Result |
|---|---:|
| TransactionID | 3428661 |
| Actual label | Legitimate |
| Predicted fraud probability | 0.249957 |

Important positive contributions included:

| Feature | SHAP contribution |
|---|---:|
| numeric__V315 | +0.037632 |
| numeric__V33 | +0.033360 |
| addr1 frequency encoded | +0.030316 |
| card1 previous maximum amount | +0.021089 |
| numeric__V294 | +0.020842 |
| numeric__TransactionDT | +0.018359 |

The transaction was extremely close to the classification threshold but remained below it.

## 6. Relationship with Phase 18 error analysis

The explainability findings provide additional context for the previous error analysis.

- C1 and C14 are influential globally and also appear strongly in individual transaction explanations.
- TransactionAmt is important in both permutation and SHAP results.
- Historical behavioral features, including email-domain and card-related frequency or average-amount features, contribute to model predictions.
- V-series features appear frequently in the global SHAP and local explanations.

Phase 18 identified ProductCD W and missing identity/device information as important missed-fraud segments.

The current SHAP analysis explains individual predictions and identifies contributing model inputs, but it does not establish that those features explain the entire segment-level recall gap.

## 7. Important limitations

1. Permutation importance used 2,500 validation transactions and two repetitions per feature.
2. SHAP global importance used only 44 validation transactions.
3. The SHAP background contained 25 training observations.
4. SHAP permutation estimates used two cycles, making the results approximate.
5. Correlated features can share or mask importance.
6. Individual explanations should not be generalized to every transaction in a segment.
7. SHAP and permutation importance describe model behavior and do not establish causality.

These limitations should be considered when interpreting feature rankings and local explanations.

## 8. Generated deliverables

- `src/fraud_detection/explainability.py`
- `tests/test_explainability.py`
- `notebooks/12_model_explainability.ipynb`
- `reports/permutation_importance_validation.csv`
- `reports/shap_global_importance.csv`
- `reports/shap_local_case_selection.csv`
- `reports/shap_local_explanations.csv`
- `reports/shap_local_verification.csv`
- `reports/figures/24_permutation_importance.png`
- `reports/figures/25_shap_global_summary.png`
- `reports/figures/shap_local_high_confidence_fraud.png`
- `reports/figures/shap_local_false_positive.png`
- `reports/figures/shap_local_false_negative.png`
- `reports/figures/shap_local_borderline_transaction.png`

The explainability experiment uses labeled validation transactions. Any transaction-level explanation files must remain uncommitted.

## 9. Validation results

Focused explainability tests:

```text
7 passed in 1.22s
```

Complete project test suite:

```text
171 passed in 5.22s
```

The refitted HistGradientBoosting model reproduced Phase 16 validation probabilities exactly on the selected transactions.

SHAP probability reconstruction:

```text
Maximum reconstruction error: 0.0000000000
Mean reconstruction error: 0.0000000000
```

All four local SHAP explanations passed their probability reconstruction checks.

## Phase 19 conclusion

Phase 19 successfully applied permutation importance and SHAP to the tuned HistGradientBoosting fraud-detection model.

C1 and C14 emerged as consistently important features across both explainability approaches. Transaction amount, V-series features and engineered historical behavioral features also contributed to the model's predictions.

Four individual transactions were explained successfully, covering a high-confidence fraud, false positive, false negative and borderline case.

**Phase 19 — Model Explainability is complete.** The next phase is Phase 20 — Model Selection, where model performance, temporal stability, calibration, operational behavior, inference considerations and explainability will be considered together.
