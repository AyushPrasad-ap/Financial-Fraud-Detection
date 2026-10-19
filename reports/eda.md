# Exploratory Data Analysis Report

## Project and objective

This report documents Phase 6 of the Financial Fraud Detection project using the IEEE-CIS Fraud Detection labelled dataset. The goal of EDA is to answer specific questions about the target distribution, feature behavior, time variation, missingness, cardinality, and feature relationships—not to generate plots without interpretation.

The source notebook is `notebooks/03_eda.ipynb`. The report figures are stored under `reports/figures/`.

## Dataset snapshot

| Item | Result |
|---|---:|
| Transactions | 590,540 |
| Columns, including target | 434 |
| Legitimate transactions (`isFraud = 0`) | 569,877 (96.5010%) |
| Fraudulent transactions (`isFraud = 1`) | 20,663 (3.4990%) |
| Chronological train rows | 413,378 (70%) |
| Chronological validation rows | 88,581 (15%) |
| Chronological test rows | 88,581 (15%) |

The split is ordered by `TransactionDT`, from the earliest transactions in training to the latest transactions in the test holdout. `TransactionDT` is an elapsed-time feature, not a real calendar timestamp.

---

## Visualization 1 — Class distribution

![Class distribution](figures/01_class_distribution.png)

Legitimate transactions account for 96.5010% of observations, while fraudulent transactions account for only 3.4990%. This is a severe class imbalance. A model that predicts every transaction as legitimate could achieve high accuracy while detecting no fraud, so accuracy alone is not an appropriate primary metric. Average Precision / PR-AUC, precision, recall, F1, ROC-AUC and operational measures should be considered in later model evaluation.

## Visualization 2 — Transaction amount distribution

![Raw transaction amount distribution](figures/02_transaction_amount_raw_scale.png)

![Log-transformed transaction amount distribution](figures/03_transaction_amount_log1p_scale.png)

On the raw scale, `TransactionAmt` is strongly right-skewed. The mean is approximately 134.51 for legitimate transactions and 149.24 for fraud; the medians are 68.50 and 75.00, respectively. The 90th percentiles are 267.112 for legitimate transactions and 335.00 for fraud, while the 99th percentiles are 1,104 and 994. The largest legitimate transaction is 31,937.391, compared with 5,191 for fraud. Thus, fraud has a higher central tendency in these data, but the two amount distributions overlap and amount alone does not separate the classes.

Overall skewness falls from 14.3745 on the raw scale to 0.4883 after `log1p`. This makes the transformed distribution substantially more symmetric and easier to inspect. `log1p(TransactionAmt)` remains a candidate transformation for later feature/model experiments; EDA does not decide that the raw feature must be replaced.

## Visualization 3 — Fraud rate over time

![Fraud rate over time](figures/04_fraud_rate_over_time.png)

![Fraud count over time](figures/05_fraud_count_over_time.png)

Using 100 equal-width bins of `TransactionDT`, the observed fraud rate varies from approximately 1.26% to 6.30%. The highest-rate bin covers `TransactionDT` 9,992,997–10,150,069, with 5,508 transactions and 347 fraud cases, giving a fraud rate of 6.30%. Fraud counts also fluctuate over the timeline.

This is evidence that the target rate is not constant over time and supports time-aware validation. The plot alone does not prove a particular regime change; rates can also fluctuate with the number and composition of transactions in each bin.

## Visualization 4 — Fraud rate by `ProductCD`

![Transaction count by ProductCD](figures/06_transaction_count_by_productcd.png)

![Fraud rate by ProductCD](figures/07_fraud_rate_by_productcd.png)

![ProductCD transaction volume and fraud rate](figures/08_productcd_count_and_rate.png)

| `ProductCD` | Transactions | Fraud cases | Observed fraud rate |
|---|---:|---:|---:|
| C | 68,519 | 8,008 | 11.6873% |
| S | 11,628 | 686 | 5.8996% |
| H | 33,024 | 1,574 | 4.7662% |
| R | 37,699 | 1,426 | 3.7826% |
| W | 439,670 | 8,969 | 2.0399% |

Observed fraud rates differ considerably across `ProductCD` categories. C has the highest rate, while W has the lowest rate but the largest transaction volume and absolute fraud count. Transaction volume and within-category fraud rate therefore answer different questions. These are observed associations, not causal effects.

## Visualization 5 — Missingness

![Top 30 features by missingness](figures/09_top30_missingness.png)

![Fraud-rate difference between missing and present values](figures/10_missing_vs_present_fraud_rate_difference.png)

Missingness is concentrated in identity (`id_*`) and transaction-related (`D*`) features. For example, `id_24`, `id_25`, `id_07`, and `id_08` each have more than 99% missingness; `D7` and `dist2` have more than 93% missingness.

The comparison between missing and present values shows substantial target-rate differences for selected features:

| Feature | Missing rate | Fraud rate when missing | Fraud rate when present | Missing minus present (pp) |
|---|---:|---:|---:|---:|
| D7 | 93.41% | 2.70% | 14.88% | -12.18 |
| D12 | 89.04% | 2.48% | 11.74% | -9.26 |
| D14 | 89.47% | 2.55% | 11.60% | -9.05 |
| D13 | 89.51% | 2.62% | 11.04% | -8.42 |
| id_03 | 88.77% | 2.59% | 10.72% | -8.14 |
| id_04 | 88.77% | 2.59% | 10.72% | -8.14 |

For very sparse features, the present-value group may be small. For example, `id_24` is present for only 4,747 transactions: its fraud rate is approximately 3.46% when missing and 8.47% when present. Such estimates should be interpreted in view of their support.

The results indicate that feature availability is associated with the observed fraud rate, but do not show that missingness causes fraud. Do not blanket-drop records or immediately impute every value. Missingness indicators and `identity_available` remain candidates for later experiments.

## Visualization 6 — Feature cardinality

![Top 30 features by cardinality](figures/11_top30_feature_cardinality.png)

Cardinality varies substantially. `TransactionID` has 590,540 distinct values and `TransactionDT` has 573,349; these high counts reflect their roles as a transaction identifier and elapsed time, respectively. Among other features, `id_02` has 115,655 distinct non-missing values, and numeric `card1` has 13,553 distinct values.

The object/string categorical audit identifies six features with more than 50 distinct values under the exploratory thresholds: `DeviceInfo` (1,786), `id_33` (260), `id_31` (130), `id_30` (75), `R_emaildomain` (60), and `P_emaildomain` (59). Twenty-five categorical features have at most 10 unique values, while none fall in the chosen 11–50 group. `ProductCD` has five categories.

These groupings are exploratory. Pandas dtype and cardinality alone do not determine feature role or encoding. For example, `card1` is numeric in the file but identifier-like, whereas `TransactionDT` is a time variable. Encoding decisions must account for feature semantics and leakage risk.

## Visualization 7 — Train/validation/test distribution drift

The chronological split reproduced in the notebook matches the documented counts and ranges:

| Split | Rows | `TransactionDT` minimum | `TransactionDT` maximum |
|---|---:|---:|---:|
| Train | 413,378 | 86,400 | 10,437,996 |
| Validation | 88,581 | 10,438,003 | 13,151,840 |
| Test | 88,581 | 13,151,880 | 15,811,131 |

### Transaction amount

![Transaction amount across splits](figures/12_transaction_amount_drift_by_split.png)

Median transaction amounts are relatively stable (train 68.95, validation 67.95, test 68.50). Means range from 134.60 in training to 137.15 in testing. The 99th percentile rises to 1,226.894 in test, compared with 1,104 in train and validation. The maximum is 31,937.391 in training, versus 5,279.950 in validation and 5,366.820 in test, indicating a difference in the most extreme upper tail.

### `ProductCD`

![ProductCD proportions across splits](figures/13_productcd_drift_by_split.png)

| Category | Train (%) | Validation (%) | Test (%) |
|---|---:|---:|---:|
| C | 12.10 | 10.30 | 10.60 |
| H | 6.80 | 2.65 | 2.89 |
| R | 7.29 | 3.80 | 4.73 |
| S | 1.74 | 1.64 | 3.36 |
| W | 72.07 | 81.61 | 78.42 |

The product composition shifts notably. W becomes more prevalent in validation, while H and R decline relative to the training period; S becomes more prevalent in the test period than in train or validation.

### `P_emaildomain`

![Email-domain proportions across splits](figures/14_email_domain_drift_by_split.png)

Common categories such as `gmail.com` remain relatively stable (about 38.5–39.5%). Missing email-domain values rise from 15.55% in train to 15.95% in validation and 18.10% in test. Other category proportions also change modestly.

### Missingness

![Feature missingness across splits](figures/15_missingness_drift_by_split.png)

Missingness changes across time. `D7` missingness is 93.53% in training, 94.54% in validation and 91.72% in testing. `D13` and `D14` also have higher missingness in validation than in train or test. Several identity features remain approximately 99.0–99.4% missing in all splits.

Overall, some feature distributions remain relatively stable while others shift across the chronological periods. This supports time-aware model evaluation. Distribution drift by itself does not prove that predictive performance will deteriorate or justify automatically removing a feature.

The detailed `card1` category comparison was intentionally skipped to keep the analysis focused; its distribution drift has not been directly assessed.

## Visualization 8 — Numeric correlations

![Spearman correlation matrix](figures/16_spearman_correlation_heatmap.png)

Spearman correlations were calculated for 31 selected numeric features: `TransactionAmt`, `TransactionDT`, and the `C*` and `D*` families. The strongest pairs include:

| Feature pair | Spearman correlation |
|---|---:|
| D4 – D12 | 0.999972 |
| D5 – D7 | 0.998779 |
| D6 – D12 | 0.993840 |
| D4 – D6 | 0.982291 |
| D1 – D2 | 0.979952 |
| C8 – C10 | 0.970461 |
| C4 – C8 | 0.915365 |
| C4 – C10 | 0.890380 |
| D3 – D7 | 0.879478 |
| D3 – D5 | 0.874112 |

These strong relationships suggest overlapping rank information among some `C*` and `D*` features. Correlation does not automatically establish redundancy or predictive usefulness, particularly because the variables are anonymized. The heatmap is feature-to-feature only; it does not measure individual feature relationships with `isFraud`.

## Visualization 9 — Fraud rate by transaction-amount bucket

![Fraud rate by amount bucket](figures/17_fraud_rate_by_amount_bucket.png)

![Transaction count by amount bucket](figures/18_transaction_count_by_amount_bucket.png)

| Transaction amount | Transactions | Fraud cases | Fraud rate |
|---|---:|---:|---:|
| 0–under 10 | 6,795 | 566 | 8.3297% |
| 10–under 50 | 180,720 | 6,914 | 3.8258% |
| 50–under 100 | 160,742 | 4,618 | 2.8729% |
| 100–under 500 | 217,959 | 7,416 | 3.4025% |
| 500–under 1,000 | 16,744 | 962 | 5.7453% |
| 1,000+ | 7,580 | 187 | 2.4670% |

Fraud rate is not monotonic with amount. The under-10 bucket has the highest rate, followed by the 500–under-1,000 bucket; the 1,000+ group has a lower rate. The 100–under-500 range has the highest transaction and fraud counts because it contains the largest volume. Rate comparisons should be interpreted alongside bucket sample sizes.

## Visualization 10 — Identity availability

![Fraud rate by identity availability](figures/19_fraud_rate_by_identity_availability.png)

![Transaction count by identity availability](figures/20_transaction_count_by_identity_availability.png)

Identity is considered available when at least one `id_*` column is non-missing.

| Identity information | Transactions | Fraud cases | Fraud rate |
|---|---:|---:|---:|
| Available | 144,233 | 11,318 | 7.8470% |
| No identity information | 446,307 | 9,345 | 2.0939% |

The observed fraud rate is about 3.75 times higher when identity information is available. Identity-available transactions account for approximately 24.4% of all transactions and 54.8% of the observed fraud cases. This is a potentially informative association; it does not imply causation. `identity_available` remains a candidate engineered feature that must be evaluated in later training/validation experiments.

---

## Cross-visualization conclusions

1. **Severe class imbalance:** fraud represents 3.499% of transactions, motivating fraud-sensitive metrics rather than accuracy alone.
2. **Amount skewness:** `TransactionAmt` is strongly right-skewed; `log1p` substantially reduces skewness and remains a candidate transformation.
3. **Temporal variation:** fraud rates and several feature distributions vary by time, supporting chronological validation and future temporal stability checks.
4. **Category-level differences:** observed fraud rates differ across `ProductCD` and transaction-amount buckets; counts and rates should be interpreted separately.
5. **Missingness contains information:** missingness patterns and identity availability are associated with different observed fraud rates, but should not be treated as causal.
6. **High cardinality needs explicit handling:** identifiers, elapsed time, numeric card identifiers and categorical columns cannot be processed based on dtype alone.
7. **Numeric relationships:** selected `C*`/`D*` features have strong correlations; any later feature reduction must be validated rather than inferred from correlations alone.
8. **Drift matters:** category mix and missingness vary between chronological splits, so future model evaluation must preserve time order.

## Decisions deferred to later phases

- No blanket row removal or global imputation is justified by this EDA.
- No outlier clipping/removal is performed automatically.
- `log1p(TransactionAmt)`, `identity_available`, and selected missingness indicators remain candidates, not final feature commitments.
- High-cardinality encoding, correlated-feature handling, and feature selection will be evaluated in leakage-safe training/validation workflows.
- The final 15% chronological test period must not be used for tuning or model selection.

## Methodological caveat

Target-dependent EDA summaries in this notebook (including fraud rates by category, amount bucket, missingness, and identity availability) were computed using the full labelled merged dataset. Thus, the final chronological holdout labels have been inspected at an aggregate exploratory level. These EDA summaries should not be used to tune or select a model against the holdout. If strict test-set isolation is required for the final performance estimate, establish a new later-period holdout before modeling, or transparently document the limitation in the final evaluation report.

## Phase 6 status

**Phase 6 — Exploratory Data Analysis is complete** for the ten visualizations specified in the project outline. The notebook contains their analysis and saved outputs, and this report consolidates the results. 
