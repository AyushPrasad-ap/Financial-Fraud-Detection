# Phase 8 — Feature Engineering

## Phase 8.1 — Time Features

**Status:** Complete and validated  
**Scope:** Time-derived features from `TransactionDT` only. Transaction amount features and later Phase 8 subsections are not included here.

### Objective

Derive useful elapsed-time features from `TransactionDT` while preserving the dataset's temporal meaning. `TransactionDT` represents elapsed seconds from an unknown reference point; it is not a verified calendar timestamp. Therefore, these features describe elapsed-time structure and must not be interpreted as actual dates or local clock times.

### Features created

| Feature | Definition | Interpretation |
|---|---|---|
| `elapsed_day` | `TransactionDT // 86400` | Zero-based elapsed-day index using 86,400 seconds per day. |
| `elapsed_hour` | `(TransactionDT % 86400) // 3600` | Hour index within the elapsed 24-hour cycle, from 0 to 23. |
| `time_bucket` | Six-hour group derived from `elapsed_hour` | Ordered category: `00-05`, `06-11`, `12-17`, or `18-23`. |

The original `TransactionDT` column is retained. The feature function returns a copy of its input DataFrame rather than modifying the original object.

### Implementation

The features are implemented in `src/data/feature_engineering.py` by `add_time_features()`. The function checks that the input is a pandas DataFrame, verifies the required timestamp column exists, and rejects non-finite, non-numeric, or negative timestamp values. `time_bucket` is represented as an ordered pandas categorical with the four labels listed above.

### Validation results

The following command was run from the project root:

```powershell
pytest tests/test_feature_engineering.py -q
```

**Result:** `9 passed in 0.45s`.

The notebook sample was also inspected. The first ten displayed records have `TransactionDT` values from `86400` through `86536`; all correctly produce `elapsed_day = 1`, `elapsed_hour = 0`, and `time_bucket = 00-05`.

Boundary expectations include:

| `TransactionDT` | `elapsed_day` | `elapsed_hour` | `time_bucket` |
|---:|---:|---:|---|
| 86400 | 1 | 0 | `00-05` |
| 107999 | 1 | 5 | `00-05` |
| 108000 | 1 | 6 | `06-11` |
| 129600 | 1 | 12 | `12-17` |
| 151200 | 1 | 18 | `18-23` |
| 172800 | 2 | 0 | `00-05` |

### Leakage and modeling considerations

- These features use only each row's `TransactionDT`; they do not use `isFraud`, target statistics, or fitted dataset-level parameters.
- The transformations are deterministic and do not learn information from validation or test rows, so this feature-generation step does not itself create target leakage.
- Because `TransactionDT` is elapsed time with an unknown reference point, `elapsed_hour` and `time_bucket` must not be described as real-world hour-of-day features.
- The original `TransactionDT` is retained for now. Whether it and the derived features all add value will be assessed later through leakage-safe model experiments, not assumed at feature-creation time.

### Phase 8.1 conclusion

The time-feature function and its nine tests pass, and the sample output matches the expected elapsed-day, hour-index, and six-hour bucket calculations. Phase 8.1 is complete. Phase 8.2 — transaction amount features — remains pending and should be developed and validated separately.

## Phase 8.2 — Transaction Amount Features

**Status: Implementation and unit-test validation complete.**

### Objective

Create additional features from `TransactionAmt` to represent transaction magnitude, amount formatting patterns, and broad spending ranges. These features may help models identify patterns associated with fraudulent transactions without removing or modifying the original transaction amount.

### Features Implemented

| Feature | Transformation | Purpose |
|---|---|---|
| `log_transaction_amount` | Applies `log1p(TransactionAmt)` to non-negative values | Reduces right skew and makes large transaction amounts less dominant numerically |
| `amount_decimal_part` | Extracts the absolute fractional part of the amount and rounds it to three decimal places | Captures potential patterns in transaction amount formatting |
| `amount_bucket` | Groups amounts into predefined ranges | Represents broad transaction value categories |

### Amount Bucket Definitions

The `amount_bucket` feature uses the following ranges, informed by the exploratory data analysis conducted in Phase 6:

- `under_10`: Amount below 10
- `10_to_under_50`: Amount from 10 to below 50
- `50_to_under_100`: Amount from 50 to below 100
- `100_to_under_500`: Amount from 100 to below 500
- `500_to_under_1000`: Amount from 500 to below 1,000
- `1000_plus`: Amount of 1,000 or greater
- `negative`: Negative transaction amount
- `missing`: Missing transaction amount

The actual category labels should match those defined in the implementation.

### Design Decisions

- The original `TransactionAmt` column is retained without modification.
- `log_transaction_amount` is generated only for non-negative amounts; negative or missing values remain missing for this feature.
- `amount_decimal_part` is derived from the current transaction amount and rounded to three decimal places.
- Missing and negative amounts receive explicit categories in `amount_bucket` rather than being silently removed or clipped.
- Bucket boundaries are predefined and are not learned from validation or test data.
- No target information (`isFraud`) is used to construct these features.
- These features use only the current transaction's amount and do not require historical or future transaction information.

### Validation

The feature-engineering test suite was executed from the project environment:

```text
19 passed in 0.49s
```

All 19 tests passed, validating the combined Phase 8.1 and Phase 8.2 feature-engineering implementation and its tested input-handling behavior.

The notebook `notebooks/05_feature_engineering.ipynb` includes a sample inspection of `TransactionAmt`, `log_transaction_amount`, `amount_decimal_part`, and `amount_bucket`.

### Limitations and Next Steps

These features are candidates for downstream model evaluation; passing unit tests confirms implementation behavior, not predictive improvement. Their usefulness will be assessed during the designated modeling and feature-selection phases. The original transaction amount remains available for comparison with the engineered representations.

**Phase 8.2 exit status:** Implementation and unit-test validation complete. Full-dataset feature distribution review remains part of the broader Phase 8 validation.

## Phase 8.3 — Missingness Features

**Status:** Implementation and focused test validation complete.

### Objective

Create features that quantify missing values in the IEEE-CIS transaction dataset. Since missingness can reflect transaction or identity-information availability, these features preserve missingness patterns as potential model inputs rather than treating missing values as a reason to delete rows or columns.

### Features created

| Feature | Definition | Interpretation |
|---|---|---|
| `num_missing_features` | Count of missing values across raw predictor columns, excluding `TransactionID`, `TransactionDT`, `isFraud`, and previously generated Phase 8 features | Measures overall missingness for a transaction |
| `identity_available` | `1` if at least one available `id_*` field is non-missing; otherwise `0` | Indicates whether any identity information is observed |
| `num_missing_identity_features` | Count of missing values across available `id_*` columns | Quantifies missingness within identity-related fields |
| `num_missing_card_features` | Count of missing values across the available `card1` through `card6` columns | Quantifies missingness across the six card-related fields |

Only columns present in the input DataFrame are counted. If no identity or card columns are available, their respective counts default to zero.

### Implementation

The features are implemented in `src/data/feature_engineering.py` by `add_missingness_features()`.

The function returns a copy of the input DataFrame and preserves its original rows and values. It does not impute values, remove columns, drop rows, or use the target column to calculate any feature.

The generic missingness count excludes identifiers, the target, the timestamp, and previously created Phase 8.1 and Phase 8.2 features. Identity and card missingness counts are calculated separately using their respective source columns.

### Validation results

The following command was executed from the project root:

```powershell
pytest tests/test_feature_engineering.py -q
```

**Result:** `25 passed in 0.49s`.

The notebook smoke test was also inspected using ten sample rows from the existing training DataFrame.

Observed sample results included:

- `num_missing_features` ranged from 134 to 234 across the ten displayed rows.
- Rows with no observed identity fields had `identity_available = 0` and `num_missing_identity_features = 38`.
- Rows with observed identity information had `identity_available = 1`; the displayed examples had 17 and 14 missing identity fields, respectively.
- `num_missing_card_features` was either 0 or 1 in the displayed sample.

These values are observations from the ten-row sample, not full-dataset summary statistics.

### Leakage and modeling considerations

- `isFraud` is excluded from all missingness calculations.
- No target statistics or fitted dataset-level parameters are used.
- Missing values are counted as observed; no imputation or permanent data cleaning is performed in this subsection.
- The generic missingness count excludes the target, identifiers, timestamp, and earlier engineered Phase 8 features to avoid counting metadata or generated columns as raw predictors.
- Identity and card counts use the source columns available in the input DataFrame.
- These engineered features are candidates for later model evaluation. Their predictive value must be established through the project's designated validation process rather than assumed from their definitions.

### Phase 8.3 conclusion

The missingness feature function passed the combined 25-test feature-engineering test suite, and the ten-row notebook smoke test produced results consistent with the feature definitions. Phase 8.3 is complete for implementation and focused validation. Full-dataset feature-distribution review remains part of the broader Phase 8 validation.

## Phase 8.4 — Frequency Encoding

**Status:** Implementation, unit-test validation, and notebook smoke test complete.

### Objective

Create frequency-based features for selected categorical variables to represent how frequently a card identifier, email domain, or device category has appeared in the transaction history.

As required by the project outline, frequency statistics must use only training/history information available before the transaction being transformed. Computing frequencies over the full dataset would introduce information from future transactions and is therefore avoided.

### Features created

| Source column | Feature | Definition |
|---|---|---|
| `card1` | `card1_past_frequency` | Prior occurrences of the observed `card1` category divided by the number of all transactions at strictly earlier timestamps |
| `P_emaildomain` | `P_emaildomain_past_frequency` | Prior occurrences of the observed email-domain category divided by the number of all transactions at strictly earlier timestamps |
| `DeviceType` | `DeviceType_past_count` | Number of transactions with the same observed device type at strictly earlier timestamps |
| `DeviceType` | `DeviceType_past_frequency` | Prior occurrences of the observed device type divided by the number of all transactions at strictly earlier timestamps |
| `DeviceInfo` | `DeviceInfo_past_count` | Number of transactions with the same observed device-information category at strictly earlier timestamps |
| `DeviceInfo` | `DeviceInfo_past_frequency` | Prior occurrences of the observed device-information category divided by the number of all transactions at strictly earlier timestamps |

These are expanding, historical features rather than static frequencies calculated over the complete dataset.

### Implementation and missing categories

The features are implemented in `src/data/feature_engineering.py` by `add_frequency_features()`.

The function returns a copy of its input DataFrame, preserves the original row order and index, and does not use `isFraud` when calculating features.

The implementation follows these rules:

- Transactions sharing the same `TransactionDT` are processed as one timestamp batch. They do not contribute to one another's historical features.
- An observed category with no previous occurrences receives a historical count or frequency of zero, as applicable.
- A missing category remains missing for its corresponding frequency features; missing values are not treated as one shared entity.
- The historical frequency denominator includes all transactions at strictly earlier timestamps, including transactions whose value for the current categorical variable is missing.
- Source columns that are unavailable are skipped rather than causing the function to fail.
- Invalid timestamps are rejected, since reliable chronological ordering is required.

### Leakage prevention

For a transaction at timestamp \(t\), the numerator counts matching observed categories only at timestamps earlier than \(t\), and the denominator counts all transactions at timestamps earlier than \(t\).

No target-derived statistics, fraud rates, future category occurrences, or full-dataset frequency mappings are used. The function is deterministic and does not fit parameters from validation or test labels.

This construction is intended for chronological, history-aware inference. When the features are later generated for validation or test periods, only transaction attributes available earlier in the chronological replay may contribute to their history.

### Validation results

The following command was executed from the project root:

```powershell
pytest tests/test_feature_engineering.py -q
```

**Result:** `37 passed in 0.64s`.

The notebook smoke test was also inspected using the first 1,000 rows of the training DataFrame. The displayed records showed non-missing past frequencies for observed `card1` and email-domain values. In the displayed rows, `DeviceType` and `DeviceInfo` were missing, and their corresponding historical counts and frequency features correctly remained missing.

This was a sample-level check, not a full-dataset distribution analysis.

### Phase 8.4 conclusion

The frequency-feature implementation passed the focused test suite, including tests for strict past-only calculations, same-timestamp handling, missing categories, target independence, future-row invariance, and input-row preservation.

Phase 8.4 is complete for implementation and focused validation. Full-dataset feature-distribution and temporal-stability review remains part of the broader Phase 8 validation. Predictive usefulness will be assessed in the designated downstream modeling phases.

## Phase 8.5 — Categorical Combinations

**Status:** Implementation, unit-test validation, and notebook smoke test complete.

### Objective

Construct a small, carefully selected set of composite categorical features to capture combinations of card, address, email-domain, product, and device information. These features represent behavioral patterns that may not be fully expressed by the individual source columns.

The combinations follow the project's feature-engineering outline. They remain categorical candidates for Phase 9 and are not numerically encoded in this subsection.

### Features created

| Feature | Source columns | Purpose |
|---|---|---|
| `card1_addr1` | `card1` + `addr1` | Represents a card/address combination |
| `card1_email_domain` | `card1` + `P_emaildomain` | Represents a card/email-domain combination |
| `card1_product` | `card1` + `ProductCD` | Represents a card/product combination |
| `device_product` | `DeviceType` + `DeviceInfo` + `ProductCD` | Represents a device/product combination |

Components are joined in a fixed order using `::` as the separator. Missing components are represented explicitly by `<MISSING>`.

### Implementation

The features are implemented in `src/data/feature_engineering.py` by `add_categorical_combinations()`.

The function returns a copy of the input DataFrame, preserves its row order and index, and does not use the target column or fit dataset-level statistics.

A composite is generated only when all of its required source columns are available. If a required source column is absent, that composite is skipped. When a source value is missing, the missing component is represented explicitly rather than being converted into a string such as `"nan"`.

The implementation creates only the four selected composites; it does not generate arbitrary combinations of hundreds of categorical columns.

### Leakage considerations

- The composites use only source attributes from the current transaction.
- `isFraud` is not used to construct any feature.
- No category frequencies, fraud rates, target encodings, or other learned statistics are calculated in this subsection.
- The generated columns remain categorical candidates. Their encoding and downstream treatment are handled deliberately in Phase 9.
- The original source columns remain unchanged.

### Validation results

The following command was executed from the project root:

```powershell
pytest tests/test_feature_engineering.py -q
```

**Result:** `45 passed in 0.67s`.

The notebook smoke test in `notebooks/05_feature_engineering.ipynb` was also inspected using ten rows from the training DataFrame.

All four composite features were generated. The output showed examples such as `13926::315.0` for `card1_addr1`, `4497::gmail.com` for `card1_email_domain`, and `4497::H` for `card1_product`. Missing device components were represented explicitly, for example `<MISSING>::<MISSING>::W`.

The sample confirms the expected construction behavior; it does not establish that these features improve predictive performance.

### Phase 8.5 conclusion

The categorical-combination function passed the combined 45-test feature-engineering suite, and the notebook smoke test confirmed that the four selected features were generated with explicit missing-component markers.

Phase 8.5 is complete for implementation and focused validation. Predictive value and appropriate categorical encoding will be assessed in the designated downstream modeling phases.

## Phase 8.6 — Historical Behavioral Features

**Status:** Implementation, unit-test validation, and notebook smoke test complete.

### Objective

Construct historical transaction features that represent the previous behavior associated with selected entity proxies. Transaction history may reveal recurring activity patterns that are not captured by the current transaction's attributes alone.

The implementation follows the project outline and strictly uses information from transactions at earlier timestamps. It does not use `isFraud` or future transaction information.

### Entity proxies

Four entity proxies are used:

| Entity prefix | Source columns | Purpose |
|---|---|---|
| `card1` | `card1` | Represents history associated with a card identifier |
| `card1_addr1` | `card1` + `addr1` | Represents history for a card/address combination |
| `device` | `DeviceType` + `DeviceInfo` | Represents history associated with a device combination |
| `email_domain` | `P_emaildomain` | Represents history associated with an email domain |

These are behavioral proxies, not verified customer identities.

### Features created

Five features are constructed for each available entity proxy, producing up to 20 historical behavioral features:

| Feature suffix | Definition |
|---|---|
| `_prev_txn_count` | Number of transactions associated with the entity at strictly earlier timestamps |
| `_prev_avg_amount` | Average of the entity's previous non-missing transaction amounts |
| `_prev_max_amount` | Maximum of the entity's previous non-missing transaction amounts |
| `_seconds_since_prev` | Difference in seconds between the current timestamp and the entity's previous distinct transaction timestamp |
| `_prev_txn_count_24h` | Number of previous entity transactions within the preceding 24-hour window |

For example, `card1_prev_avg_amount` represents the average transaction amount observed for that card before the current transaction timestamp. The corresponding `_prev_txn_count_24h` feature counts prior transactions within the interval `[t - 86,400, t)`.

### Implementation

The features are implemented in `src/data/feature_engineering.py` by `add_historical_features()`.

The function validates the timestamp and transaction amount columns, generates entity-level history features, and attaches the results back to the original rows while preserving their order and index.

History calculations are performed chronologically. Transactions for the same entity at the same timestamp are aggregated into a single event before historical statistics are calculated. Consequently, transactions within the same timestamp batch cannot influence one another's historical features.

The implementation creates features only when the required entity columns are present. The device proxy requires `DeviceInfo`, while a missing `DeviceType` can be represented as an explicit component of the device key.

### Historical calculation and missing-value rules

- Previous transaction counts include transactions with missing amounts, because the transactions themselves still occurred.
- Previous average and maximum amounts use only non-missing transaction amounts.
- For an entity's first observed timestamp, previous transaction count and recent-window count are zero. Average amount, maximum amount, and time since the previous event remain missing when no valid earlier history exists.
- If required identifying fields are missing, the corresponding entity proxy is excluded for that row rather than grouping unrelated transactions under one missing key.
- The 24-hour window includes transactions exactly 86,400 seconds before the current timestamp and excludes the current timestamp.
- The `isFraud` target is never used in historical aggregation.

### Leakage prevention

Historical features must reflect information available before a transaction is evaluated. The following safeguards are implemented and tested:

- Only strictly earlier timestamps contribute to historical statistics.
- Transactions sharing a timestamp are treated as a batch, independent of row ordering.
- Future rows do not change historical feature values for existing transactions.
- Changing target labels does not change the generated historical features.
- The implementation does not use target-derived statistics or fraud labels in entity aggregation.

These features are designed for chronological, history-aware inference. During later validation and testing, the feature-generation process must preserve the same past-only information policy.

### Validation results

The focused feature-engineering test suite was executed from the project root:

```powershell
pytest tests/test_feature_engineering.py -q
```

**Result:** `60 passed in 1.06s`.

The tests cover all 20 feature columns across four available entity proxies, same-timestamp exclusion, entity-specific history, the 24-hour window boundary, missing transaction amounts, row-order and index preservation, target independence, future-row invariance, missing source columns, and invalid inputs.

The notebook smoke test in `notebooks/05_feature_engineering.ipynb` executed successfully using the first 5,000 rows of the training DataFrame and displayed the last ten rows of the sample.

The displayed output showed populated historical statistics for previously observed entities, zero prior counts for first occurrences, and missing values where the relevant entity key or prior amount history was unavailable. The sample confirms expected feature behavior but is not a full-dataset distribution review.

### Limitations and next steps

The historical features are candidate predictors, not proven model improvements. Their usefulness, redundancy, missingness, and temporal stability must be reviewed through the designated downstream model-selection process.

The full-dataset feature-generation run and the associated schema and temporal-stability summaries remain part of the broader Phase 8 validation.

### Phase 8.6 conclusion

The historical behavioral feature implementation passed all 60 focused feature-engineering tests, and the notebook smoke test completed successfully on a 5,000-row training sample.

Phase 8.6 is complete for implementation and focused validation. Full-dataset validation remains pending as part of the overall Phase 8 exit criteria.

## Phase 8.7 — Feature Selection and Diagnostic Review

**Status:** Initial feature-selection diagnostics, report generation, and focused validation complete. Final keep/drop decisions remain provisional pending downstream model evaluation.

### Objective

Review the engineered feature candidates for quality, redundancy, usefulness, and temporal stability before categorical encoding and model experimentation.

The procedure follows the project outline: exclude obvious identifiers from the predictor matrix, investigate constant and near-constant features, review extreme missingness, identify highly correlated numeric pairs, assess feature usefulness, and compare feature distributions between chronological training and validation periods.

Feature removal is not based on a single diagnostic. Rare patterns and missingness may carry useful fraud-related information, so all recommendations are recorded for review rather than applied indiscriminately.

### Development data and leakage controls

The notebook generated features for the chronological training and validation partitions only.

| Partition | Rows |
|---|---:|
| Training | 413,378 |
| Validation | 88,581 |
| Combined development data | 501,959 |

The engineered development dataset contains 474 columns. The final test period was excluded from this feature-selection workflow and was not used for the reported quality audit, mutual-information ranking, correlation analysis, validation permutation importance, or stability comparison.

`TransactionID` remains available for traceability and joins but is excluded from predictor candidates. `isFraud` is retained as the supervised target and is not included as a predictor.

### Step 1 — Feature quality audit

The training-partition audit identified `V107` as constant: it has one unique non-missing value and a missing rate of zero. This makes it a candidate for exclusion from model predictors, subject to recording the decision in the feature catalogue.

The audit flagged 24 near-constant features using the configured dominant-value threshold of 0.995. Examples include `C3`, `M1`, `V1`, `V14`, `V27`, `V28`, `V108`, `V111`, `V117`, `V240`, `V241`, and `V305`.

Six identity fields exceeded the 95% missingness review threshold:

| Feature | Training missing rate |
|---|---:|
| `id_07` | 99.0493% |
| `id_08` | 99.0493% |
| `id_21` | 99.0481% |
| `id_22` | 99.0471% |
| `id_23` | 99.0471% |
| `id_24` | 99.1269% |

These are review flags, not automatic deletion rules. Their potential information value and behavior over time should be assessed before finalizing predictor exclusions.

### Step 2 — Numeric redundancy review

Spearman correlation was calculated on a reproducible 50,000-row sample of the training partition. The report records highly correlated pairs at an absolute correlation threshold of 0.95.

Examples among the strongest pairs include:

| Feature A | Feature B | Spearman correlation |
|---|---|---:|
| `TransactionAmt` | `log_transaction_amount` | 1.000000 |
| `D9` | `elapsed_hour` | 1.000000 |
| `D4` | `D12` | 1.000000 |
| `TransactionDT` | `elapsed_day` | 0.999956 |
| `V15` | `V16` | 0.999953 |
| `V31` | `V32` | 0.999917 |

The raw transaction amount and its logarithmic transformation have identical rank ordering because the transformation is monotonic over valid non-negative amounts. Their usefulness can nevertheless differ across model families. Similarly, raw elapsed time and elapsed-day features encode closely related time information.

The perfect correlation reported between `D9` and `elapsed_hour` requires an additional semantic and row-level check before any redundancy decision is made. Other strongly correlated pairs also remain candidates for further investigation.

No feature is automatically removed by the correlation report.

### Step 3 — Mutual-information screening

Mutual information was calculated using a reproducible sample of up to 50,000 training rows. `TransactionID` and `isFraud` were excluded from the feature candidates, high-cardinality categorical variables above the configured category limit were marked as skipped, and missing numeric values were handled by training-sample median imputation for this diagnostic.

The strongest reported candidates were:

| Feature | Mutual information |
|---|---:|
| `V199` | 0.026951 |
| `V258` | 0.026252 |
| `V257` | 0.025584 |
| `V243` | 0.025505 |
| `V201` | 0.025204 |
| `V189` | 0.024430 |
| `V246` | 0.024161 |
| `V190` | 0.023953 |
| `V200` | 0.023684 |
| `V171` | 0.023575 |

The ranking is a univariate screening tool. It does not measure causal relevance, account fully for redundancy between predictors, or guarantee improvement in a trained fraud-risk model.

### Step 4 — Model-based and permutation importance pilot

A depth-5 decision tree with class balancing was fitted on a training sample of up to 50,000 rows, using the top 25 eligible mutual-information candidates. The fitted pipeline was evaluated using Average Precision on a sample of up to 10,000 validation rows. Permutation importance was calculated by shuffling each original feature on that validation sample.

The highest validation permutation-importance results were:

| Feature | Mean change in validation Average Precision | Standard deviation |
|---|---:|---:|
| `V258` | +0.065912 | 0.001262 |
| `V45` | +0.032481 | 0.001663 |
| `V257` | +0.021314 | 0.000534 |
| `V201` | +0.006644 | 0.000405 |
| `V242` | +0.005542 | 0.000518 |
| `V171` | +0.002726 | 0.000651 |

A positive value indicates that shuffling the feature reduced Average Precision on the chosen validation sample; a negative value indicates that performance improved after shuffling in this pilot.

The model-based impurity-importance ranking and permutation-importance ranking do not agree perfectly, which is expected because they measure different aspects of feature contribution. Correlated predictors can share or mask importance, and the restricted tree may not use every candidate.

These results are preliminary and do not establish a final feature ranking. Any final decision must be assessed through the designated modeling and validation procedures.

### Step 5 — Temporal stability

Feature-generation diagnostics were compared between training and validation periods for a selected set of candidates comprising high mutual-information features and selected raw, time, amount, missingness, frequency, and historical features.

The comparison showed higher validation missingness among several `V` features. For example, the missing rate for `V245`, `V222`, and `V259` increased from approximately 73.84% in training to 83.20% in validation, a change of approximately 9.36 percentage points. A group including `V242`, `V243`, `V246`, `V257`, and `V258` increased from approximately 75.60% to 84.56%, or about 8.95 percentage points.

`DeviceType_past_frequency` increased from approximately 74.02% missing in training to 82.81% in validation. The identity fields `id_19` and `id_17` also showed higher missingness and fewer observed unique values in validation.

The selected stability comparison contains the 25 features with the largest absolute missing-rate changes among the candidates analyzed. It is not a complete stability assessment of every feature in the dataset.

Several numeric features retained the same median across the two periods, but unchanged medians do not imply identical distributions. Missingness, range, quantiles, category availability, and history-feature behavior must be considered together.

The observed changes are evidence of temporal distribution differences, not by themselves proof that a feature is unusable.

### Generated deliverables

The feature-selection workflow generated the following reports:

- `reports/feature_catalogue.csv`
- `reports/feature_quality_report.csv`
- `reports/high_correlation_pairs.csv`
- `reports/mutual_information_ranking.csv`
- `reports/feature_importance_validation.csv`
- `reports/feature_stability_train_validation.csv`

The local development dataset was saved to `data/processed/feature_engineered_development.csv`. It contains the chronological training and validation rows with engineered features, excludes the final test period, and must remain uncommitted.

The feature-selection utilities and their tests are in `src/data/feature_selection.py` and `tests/test_feature_selection.py`.

### Validation results

The focused test command completed with:

```text
9 passed in 12.07s
```

The full project test suite completed with:

```text
84 passed in 2.29s
```

The notebook successfully generated the development feature data and the diagnostic reports. The train-validation comparison cell displayed the missing-rate differences and the observed unique-count changes.

### Phase 8.7 conclusion

The initial feature-selection review is complete. It identified a constant feature candidate (`V107`), near-constant and highly sparse variables requiring review, highly correlated numeric pairs, a set of mutual-information candidates, preliminary validation permutation-importance results, and missingness drift between training and validation.

These outputs are evidence for future model decisions rather than a final selected feature list. `TransactionID` is excluded from predictors, while other exclusions remain provisional except where a documented downstream decision is made. The final test partition remains untouched for feature-selection decisions.


---
---

# Phase 9 — Categorical Encoding

**Status:** Implementation, unit-test validation, and notebook validation complete.

### Objective

Convert categorical predictors into numerical representations suitable for downstream machine-learning models. The encoding strategy deliberately distinguishes low-cardinality categories from high-cardinality categories and handles missing and previously unseen values.

### Encoding strategy

Categorical columns were identified using the training partition, with a configured cardinality threshold of 20 distinct non-missing values.

| Encoding method | Number of input columns | Intended use |
|---|---:|---|
| One-hot encoding | 27 | Low-cardinality categorical variables |
| Frequency encoding | 16 | High-cardinality categorical variables |
| **Total** | **43** | Categorical input columns |

The encoding plan is based on training-set cardinality, not validation categories.

Low-cardinality fields include `ProductCD`, `DeviceType`, `card4`, `card6`, `time_bucket`, `amount_bucket`, and several identity and match-related fields.

High-cardinality fields include `card1`, `card2`, `card3`, `card5`, address fields, email domains, `DeviceInfo`, and selected categorical combinations such as `card1_addr1`, `card1_product`, and `card1_email_domain`.

Numeric-coded identifiers such as card and address fields are treated as categorical variables rather than naturally continuous measurements.

### Implementation

The implementation is contained in `src/data/categorical_encoding.py`.

The module provides:

- `infer_categorical_columns()` to create a training-derived encoding plan.
- `CategoryStringifier` to normalize category values and represent missing values explicitly for one-hot encoding.
- `TrainFrequencyEncoder` to learn category frequencies from the fitted training data.
- `build_categorical_encoder()` to combine the two encoding methods in a reusable scikit-learn `ColumnTransformer`.

For one-hot encoding, `OneHotEncoder(handle_unknown="ignore")` allows validation categories not observed during training to be transformed without an error. An unseen category produces no active one-hot indicator for that variable.

For frequency encoding, each observed category receives its frequency calculated from training rows only. Missing values are treated as an explicit category. A category unseen during training receives a frequency of zero during transformation.

The encoder is fitted on the training partition and then used unchanged on validation. Validation data does not determine the encoding plan, one-hot vocabulary, or frequency mappings.

### Leakage prevention and scope

- `TransactionID` is excluded from categorical predictors and retained separately for traceability.
- `isFraud` is excluded from all encoding inputs.
- No target encoding or fraud-rate mapping is calculated.
- The final test period is not used to fit or select the categorical encoding.
- Existing Phase 8 past-only frequency and historical behavioral features remain separate from the static, training-fitted frequency encoder implemented here.
- Numerical predictors are intentionally excluded from the categorical-only encoded matrix; their handling belongs to subsequent preprocessing and modeling phases.

Target encoding was not implemented because it is optional in the project outline and requires additional leakage-safe training and cross-validation logic.

### Validation results

The focused categorical-encoding tests passed, and the full project suite was executed:

```powershell
pytest -q
```

**Result:** `93 passed in 2.45s`.

The notebook `notebooks/05_feature_engineering.ipynb` generated the encoding plan, the encoding summary, and the encoded feature-name report. The same fitted encoder was applied to training and validation.

| Split | Rows | Encoded categorical columns | Sparse output |
|---|---:|---:|---|
| Training | 413,378 | 112 | Yes |
| Validation | 88,581 | 112 | Yes |

The output dimensions confirm that both splits have the same encoded feature space. The sparse representation is appropriate for the one-hot expansion and avoids unnecessarily storing the encoded matrix as a dense array.

### Generated deliverables

The notebook saved the following reports:

- `reports/categorical_encoding_plan.csv`
- `reports/categorical_encoding_summary.csv`
- `reports/categorical_encoded_feature_names.csv`

The fitted encoder and encoded matrices were kept as notebook objects; the large encoded matrices were not exported to CSV.

### Phase 9 conclusion

The categorical encoder passed its focused tests and the complete project test suite. The notebook successfully applied the training-fitted encoder to the training and validation partitions, producing 112 categorical output columns for each split.

Phase 9 is complete for implementation and validation. The encoder is a reusable component for downstream model preprocessing; the complete numeric-plus-categorical model matrix and model-specific transformations will be assembled in subsequent phases.


# Phase 10 — Scaling / Normalization

**Status:** Implementation, unit-test validation, and scaled-versus-unscaled model comparison complete.

### Objective

Prepare continuous numerical predictors for algorithms sensitive to feature magnitudes while preserving unscaled numerical inputs for tree-based algorithms.

The phase follows the project guideline: scaling is applied where appropriate rather than indiscriminately across every model or feature.

### Numeric feature identification

Numeric predictors were identified using the training partition and the categorical column classification established in Phase 9.

- Numeric-coded categorical variables such as `card1`, `card2`, and address fields were excluded from numeric scaling.
- `TransactionID` and `isFraud` were excluded from the predictor matrix.
- Numeric features with no observed training values were identified separately.
- The scaling plan identified 429 numeric features eligible for preprocessing and zero all-missing numeric features.

The resulting plan was saved to `reports/numeric_scaling_plan.csv`.

### Preprocessing strategy

The reusable implementation is provided in `src/data/numeric_scaling.py`.

For scaling-sensitive models, the numeric preprocessing sequence is:

1. Median imputation using training data.
2. Standardization using `StandardScaler`, fitted on training data.

For models that do not require scaling, median imputation is retained but standardization is skipped.

The existing Phase 9 categorical encoded matrix is reused without scaling its categorical output. This preserves the one-hot and training-fitted frequency representations.

The final numerical and categorical matrices are combined as sparse CSR matrices for the pilot comparison.

### Model-specific scaling decisions

| Model family | Numeric preprocessing |
|---|---|
| Logistic Regression | Median imputation + StandardScaler |
| SVM | Standardized numerical features |
| KNN | Standardized numerical features |
| Decision Tree | Median imputation without standardization |
| Random Forest | Generally no standardization |
| Gradient Boosting | Generally no standardization |

The implemented comparison focuses on Logistic Regression and Decision Tree to demonstrate the effect of scaling under the available project timeline. SVM and KNN were not separately benchmarked in this phase.

### Leakage prevention

- Numeric feature identification uses training data only.
- Median imputation statistics are fitted on training rows.
- StandardScaler mean and standard deviation are fitted on training rows.
- Validation data is transformed using the already-fitted training preprocessors.
- The final test partition is excluded from the experiment.
- The target and transaction identifier are not included in the scaling inputs.
- Categorical encodings from Phase 9 are reused rather than refitted using validation information.

### Validation results

The complete project test suite was executed:

```powershell
pytest -q
```

**Result:** `100 passed in 2.53s`.

The notebook experiment used 15,000 training rows and 5,000 validation rows. The combined feature matrices contained 541 columns, consisting of 112 categorical encoded columns and 429 numerical columns.

### Scaled versus unscaled comparison

| Model | Numeric treatment | Average Precision | ROC-AUC |
|---|---|---:|---:|
| Logistic Regression | Unscaled | 0.082089 | 0.681142 |
| Logistic Regression | StandardScaler | 0.321049 | 0.796650 |
| Decision Tree | Unscaled | 0.167742 | 0.642340 |
| Decision Tree | StandardScaler | 0.167742 | 0.642340 |

The experiment demonstrates that scaling substantially improved the Logistic Regression pilot's validation results, while the Decision Tree produced identical results with both treatments.

This is consistent with the different behavior of the two model families: Logistic Regression is sensitive to feature magnitudes and regularization, whereas ordinary decision-tree splits are generally invariant to monotonic feature scaling.

The comparison is a reproducible pilot experiment, not a final model-selection result. It uses a subset of the chronological training and validation partitions and should not be directly compared with metrics from experiments using different sample sizes or model configurations.

Class weighting has not been applied in this experiment; it will be investigated separately in Phase 11.

### Generated deliverables

The notebook `notebooks/05_feature_engineering.ipynb` generated:

- `reports/numeric_scaling_plan.csv`
- `reports/scaling_model_comparison.csv`

The reusable preprocessing implementation is in `src/data/numeric_scaling.py`, with tests in `tests/test_numeric_scaling.py`.

### Phase 10 conclusion

The numeric preprocessing implementation passed the complete 100-test project suite. The pilot experiment demonstrated the benefit of standardization for Logistic Regression and the lack of a meaningful scaling effect for the tested Decision Tree.

Phase 10 is complete for implementation and the planned model comparison. The final model-specific preprocessing pipelines will be assembled in Phase 13, using the appropriate scaling strategy for each model family.

# Phase 11 — Handling Class Imbalance

**Status:** Implementation, unit-test validation, and imbalance experiments complete.

### Objective

Address the severe class imbalance in the IEEE-CIS Fraud Detection dataset, where fraudulent transactions represent approximately 3.5% of labeled observations.

The objective is to investigate whether class weighting or training-only undersampling improves fraud detection performance compared with using the natural training distribution.

Average Precision is the primary comparison metric, supported by ROC-AUC, precision, recall, and F1-score.

### Original class distribution

The notebook experiments used a reproducible training sample of 15,000 rows and a validation sample of 5,000 rows.

| Split | Rows | Legitimate | Fraud | Fraud rate |
|---|---:|---:|---:|---:|
| Training | 15,000 | 14,468 | 532 | 3.5467% |
| Validation | 5,000 | 4,832 | 168 | 3.3600% |

The original validation distribution was retained throughout all experiments.

### Strategies implemented

**Experiment A — No special handling**

The natural class distribution was retained as the reference strategy for Logistic Regression and Decision Tree.

**Experiment B — Class weighting**

`class_weight="balanced"` was tested for Logistic Regression and Decision Tree. This increases the relative penalty for misclassifying the minority class without removing legitimate transactions.

**Experiment C — XGBoost class weighting**

The negative-to-positive class ratio was calculated from training labels:

```text
scale_pos_weight = 27.1955
```

This value was supplied to the XGBoost classifier using `scale_pos_weight`.

**Experiment D — Random undersampling**

Random undersampling was performed exclusively on the training sample using a 1:1 majority-to-minority ratio.

The resulting training dataset contained 1,064 transactions: 532 legitimate and 532 fraudulent. The validation dataset remained unchanged.

**Experiment E — SMOTE**

SMOTE was not implemented. Given the heterogeneous and high-dimensional feature representation, synthetic transactions may not reliably represent realistic financial transactions. Under the project timeline, the priority was to compare natural training, class weighting, and random undersampling.

### Experimental results

All experiments used the same training and validation samples established during the Phase 10 pilot.

| Model | Strategy | Average Precision | ROC-AUC | Precision | Recall |
|---|---|---:|---:|---:|---:|
| XGBoost | `scale_pos_weight` | 0.344172 | 0.802643 | 0.210784 | 0.511905 |
| Logistic Regression | No special handling | 0.321049 | 0.796650 | 0.558442 | 0.255952 |
| Logistic Regression | Balanced class weights | 0.253936 | 0.755693 | 0.116751 | 0.547619 |
| Decision Tree | Balanced class weights | 0.189422 | 0.716724 | 0.134884 | 0.517857 |
| Logistic Regression | Random undersampling (1:1) | 0.172385 | 0.722209 | 0.070175 | 0.619048 |
| Decision Tree | No special handling | 0.167742 | 0.642340 | 0.659091 | 0.172619 |
| Decision Tree | Random undersampling (1:1) | 0.117754 | 0.730860 | 0.117008 | 0.577381 |

Precision, recall, and F1 were calculated at the default threshold of 0.5. Average Precision and ROC-AUC evaluate the probability ranking over thresholds.

### Key findings

1. XGBoost with `scale_pos_weight` achieved the highest Average Precision (0.344172) and ROC-AUC (0.802643) among the tested strategies.
2. Unweighted Logistic Regression achieved the second-highest Average Precision (0.321049) and the highest precision (0.558442) among these pilot experiments.
3. Logistic Regression with balanced class weights increased recall from 0.255952 to 0.547619, but precision decreased from 0.558442 to 0.116751.
4. Decision Tree class weighting improved Average Precision from 0.167742 to 0.189422 and increased recall.
5. Random undersampling increased recall for both models but substantially reduced Average Precision. The reduction in legitimate training observations may have discarded useful information.

### Interpretation and model-selection implications

The pilot suggests that class weighting can improve the detection of minority-class transactions, but improvements in recall may involve substantial increases in false positives.

XGBoost with `scale_pos_weight` is the most promising imbalance configuration from this experiment. Unweighted Logistic Regression remains an important reference because it demonstrated stronger precision and competitive Average Precision.

Random undersampling is not prioritized for the subsequent main model experiments because its Average Precision was lower than the corresponding natural-distribution experiments.

These findings are preliminary and must be re-evaluated with the larger development dataset and the temporal validation procedures in later phases. They do not establish a final model or threshold.

### Leakage prevention

- Training labels alone were used to calculate the class ratio.
- Random undersampling was applied only to the training sample.
- Validation retained its original class distribution.
- The final test partition was not used in any imbalance experiment.
- Any future resampling during cross-validation must occur inside the training fold only.

### Validation results

Focused imbalance tests:

```text
8 passed
```

Complete project test suite:

```text
108 passed
```

### Generated deliverables

- `src/data/imbalance.py`
- `tests/test_imbalance.py`
- `reports/imbalance_class_distribution.csv`
- `reports/imbalance_experiment_results.csv`
- `notebooks/05_feature_engineering.ipynb`

### Phase 11 conclusion

Phase 11 successfully compared natural class distribution, balanced class weighting, XGBoost positive-class weighting, and random undersampling.

XGBoost with `scale_pos_weight` produced the strongest Average Precision in the pilot, while unweighted Logistic Regression remained competitive. Undersampling was not selected as a preferred approach.

Phase 11 is complete for implementation and pilot validation. Final imbalance-strategy selection will be revisited during full model experimentation and temporal evaluation.
