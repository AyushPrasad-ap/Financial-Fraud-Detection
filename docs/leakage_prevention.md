# Leakage Prevention Ledger

This document records the principal information-leakage risks considered in the IEEE-CIS Financial Fraud Detection project, the safeguards used, and the boundaries of the evidence. It complements the project README and the detailed reports/notebooks.

The guiding rule is: **a feature, fitted transformation, model-selection decision, or threshold used for a transaction at time *t* must not depend on information that would only become available after *t*.**

## 1. Chronological data partitioning

| Potential leakage | Why it is dangerous | Project safeguard | Status |
|---|---|---|---|
| Randomly mixing earlier and later transactions across the only train/test split | Future-period patterns can influence model development and overstate future performance | Sort by `TransactionDT`; use chronological 70% train / 15% validation / 15% final test | Implemented |
| Using the final test period to select features, models, hyperparameters, or threshold | The holdout ceases to be an independent final evaluation | Keep the last 15% aside; make model/threshold decisions using training folds and validation data | Implemented |
| Allowing training data to extend into a temporal validation fold | A fold can no longer represent predicting a later period from earlier history | Use four expanding chronological folds; verify each fold's maximum training `TransactionDT` is earlier than its validation start | Implemented |
| Treating `TransactionDT` as a real calendar timestamp | Unsupported calendar assumptions can distort temporal conclusions | Treat it as elapsed seconds from an unknown reference point; use elapsed-day/hour features only | Implemented |

## 2. Learned preprocessing and encodings

| Potential leakage | Why it is dangerous | Project safeguard | Status |
|---|---|---|---|
| Fitting imputation statistics before the split or on all rows | Validation/test distribution information influences training transformations | Fit imputation inside the scikit-learn pipeline using only the applicable training partition/fold | Implemented |
| Fitting scaling parameters on validation/test data | Future distribution statistics affect the training representation | Scaling is disabled in the selected HistGradientBoosting pipeline; where scaling is used for model experiments, it is fitted within the training-fold pipeline | Implemented / model-dependent |
| Learning one-hot category vocabulary from validation/test | Future categories affect the training feature space | Fit category handling/one-hot vocabulary in the training pipeline; transform later data with that fitted encoder | Implemented |
| Calculating static frequency encodings from the full dataset | Future transactions affect the category-frequency representation | Fit static high-cardinality frequency encoders on the relevant training partition only; unseen categories follow the encoder's configured behavior | Implemented |
| Using fraud labels to calculate target/fraud-rate encodings before a split | Validation/test labels become part of predictor values | The project does not use target encoding as a predictor-generation method; frequency features are count-based and do not use `isFraud` | Not used; risk avoided |
| Selecting columns after inspecting final-test performance | Test labels influence the feature set | Feature diagnostics/selection use development data; final test is reserved for final evaluation | Implemented |

## 3. Past-only transaction and behavioral features

This project creates frequency and historical behavioral features. These require explicit temporal controls because a global aggregation over all transactions would leak future activity.

| Potential leakage | Why it is dangerous | Project safeguard | Status |
|---|---|---|---|
| Computing card/email/device frequency over the complete dataset | A transaction receives information about category occurrences that happen later | Phase 8 past-only frequencies count only transactions with strictly earlier timestamps | Implemented |
| Computing entity average/max amount using all transactions | The feature includes future amounts unavailable at scoring time | Historical behavioral features use prior transaction records only | Implemented |
| Counting transactions at timestamp *t* as prior history for another row at the same timestamp | Simultaneous observations can influence one another without a known within-timestamp order | Same-timestamp rows are staged and committed as a batch; none of the batch sees another row's update | Implemented in inference; same-timestamp logic is tested |
| Using target labels in historical feature state | Prior fraud outcomes could enter a feature even when those labels would not be available at scoring time | The implemented history state uses transaction time, amount, and entity attributes; it does not use `isFraud` labels | Implemented |
| Calculating a historical feature from future validation/test rows | Later transactions influence earlier validation/test observations | Process rows chronologically and calculate each row's history from preceding observations only | Implemented |
| Reusing a future transaction's history after an out-of-order request | The state may be updated with a later event before an earlier one arrives | API inference enforces chronological arrival and returns HTTP 409 for out-of-order transactions | Implemented |
| Assuming engineered history exists when a cloud process starts | The model may be assumed to have the same history context as the local warm-start experiment | Cloud deployment explicitly uses `cold_start`; initial history is empty and the API reports this mode | Disclosed limitation |

**Entity-key caveat:** `card1`, card/address, device, and email-domain combinations are observable proxies. They are not verified customer identifiers and do not establish customer-level generalization.

**Inference parity caveat:** the serialized artifact contains the fitted preprocessing and classifier, while Phase 8 feature functions are called upstream by the inference code. The inference pipeline reuses those functions and maintains history state. On the recorded local 32-transaction warm-start check, the maximum difference from the corresponding Phase 21 probabilities was approximately `9.8e-17`. This establishes parity for that tested sample/configuration, not for every possible input or the cloud cold-start mode.

## 4. Class imbalance and resampling

| Potential leakage | Why it is dangerous | Project safeguard | Status |
|---|---|---|---|
| Applying random undersampling before separating validation/test data | The validation/test population is altered using training preparation | Imbalance comparisons are applied to the designated training sample, leaving its validation observations separate | Implemented for pilot experiments |
| Computing XGBoost `scale_pos_weight` from all data or validation labels | The class ratio incorporates future/held-out target information | Calculate the ratio from the current training labels; recalculate it within each temporal training fold during tuning | Implemented |
| Applying SMOTE before cross-validation | Synthetic observations can mix information across folds | SMOTE is not used in the final pipeline; no claim is made that synthetic resampling improved the selected model | Not used |
| Using final-test labels to select an imbalance strategy | Final evaluation leaks back into model design | Imbalance experiments are evaluated during development; final-test data remains reserved | Implemented |

The selected final estimator is HistGradientBoosting. Do not describe it as a SMOTE-trained model or imply that XGBoost-specific `scale_pos_weight` was applied to HistGradientBoosting.

## 5. Model selection and decision threshold

| Potential leakage | Why it is dangerous | Project safeguard | Status |
|---|---|---|---|
| Tuning hyperparameters on the final test set | The test set becomes part of model development | Tune on four expanding training-period folds; use validation for model decisions | Implemented |
| Treating tuned CV score as an independent final score | Reusing folds for tuning introduces selection optimism | Report CV as a development/selection result and use the later chronological test for final metrics | Documented caveat |
| Selecting threshold using test labels | The test set influences the operating policy | Select threshold `0.21` by maximum F1 on validation data; freeze it before final testing | Implemented |
| Changing the threshold after seeing final-test results | Final test information is used to improve the reported operating point | Preserve the selected 0.21 threshold in the final test report; alternative 0.25 remains a validation-only operating point | Implemented |
| Treating probabilities and decisions as the same thing | Classification behavior can be tuned using information from the wrong stage | Generate probabilities first; apply the separate threshold policy after scoring | Implemented |

The 0.21 threshold is a validation-selected maximum-F1 operating point, not a cost-optimized production policy. On the final test it produced a 1.6421% false-positive rate. Operational threshold selection would require real false-positive/false-negative costs and review-capacity requirements.

## 6. Target and identifier handling

| Potential leakage | Why it is dangerous | Project safeguard | Status |
|---|---|---|---|
| Keeping `isFraud` among model inputs | The answer is directly exposed to the model | Remove `isFraud` from feature-generation/model input; use it only as the supervised target and later for metric calculation | Implemented |
| Using `TransactionID` as an ordinary predictor | An identifier can act as a hidden ordering or dataset-membership proxy | Exclude `TransactionID` from the 472 model predictor columns; retain it for request identity/output only | Implemented |
| Treating anonymized columns as known business attributes | Unsupported semantics can create false feature interpretations | Document only known column behavior; describe anonymized fields by their available identifiers | Implemented |

For the final test, predictions are generated from the fitted model before test labels are aligned for metric calculation. Test labels are used for the final report's metrics, not for feature creation, preprocessing fitting, model fitting, or threshold choice.

## 7. API and deployment consistency

| Potential leakage or parity failure | Why it is dangerous | Project safeguard | Status |
|---|---|---|---|
| Training preprocessing differs from API preprocessing | The deployed service may interpret features differently from the evaluated model | Persist fitted preprocessing and estimator together; run the same Phase 8 feature functions before calling the artifact | Implemented |
| Categorical composite keys differ between training and inference | A value may map to a different category at inference | Preserve integer/string numeric representations for composite identifiers; parity-tested in local inference | Implemented |
| API state is modified by simultaneous prediction requests without synchronization | Predictions can observe inconsistent state updates | Serialize access to mutable inference history with a process-local lock | Implemented |
| Public demo is reported as warm-started when it is not | Cloud outputs are misrepresented as equivalent to offline test outputs | Use `FRAUD_HISTORY_MODE=cold`; report `history_mode` in `/model-info`; state the missing history limitation | Implemented and disclosed |
| Raw competition or transaction-level derived data is copied into public deployment | Exposes data governed by competition terms and makes the demo depend on private data | Exclude `data/` from Docker context and run cloud service without the development-history CSV | Implemented |

## 8. Final evaluation and interpretation controls

- The final chronological test contains 88,581 rows and is used after model/threshold choices are frozen.
- Average Precision / PR-AUC, ROC-AUC, precision, recall, F1, FPR, Brier score, and top-K metrics are reported; accuracy is not used as the main success measure.
- Validation error analysis and SHAP examples are clearly identified as validation analyses, not final-test explanations.
- SHAP and permutation importance are described as model-attribution methods, not causal evidence.
- The final-test top-100 precision is calculated across the entire test partition, not per day.
- Cloud synthetic smoke-test predictions are presented as API functionality checks, not model-performance evidence.

## 9. Explicitly not implemented

The following items are not claimed as completed safeguards or features:

- No target-encoding system is used, so no fold-local target encoder is claimed.
- No SMOTE-based final training pipeline is used.
- No verified customer identifier or true customer-disjoint evaluation is available.
- No production labels, model-feedback store, persistent feature-history database, or cross-instance shared state is connected to the public API.
- No automated drift detector, monitoring dashboard, alerting system, or automatic retraining workflow is currently implemented; these are specified as monitoring/future-work requirements.

## 10. Review checklist

Before changing the data pipeline, model, threshold, or inference logic, verify:

- [ ] Chronological boundaries are created before fitting learned transformations.
- [ ] Every temporal fold fits its own preprocessing using only the fold's training slice.
- [ ] Static category mappings/frequency encoders are fitted only on the relevant training data.
- [ ] Past-only features use strictly earlier transaction information and no target labels.
- [ ] Same-timestamp rows do not update one another's history.
- [ ] Any class weighting or resampling uses only the current training fold/sample.
- [ ] `isFraud` and `TransactionID` are excluded from model predictors.
- [ ] Feature selection, hyperparameter tuning, and threshold selection do not use the final test labels.
- [ ] Final test metrics are reported at the frozen threshold.
- [ ] API feature generation matches the validated inference pipeline.
- [ ] Cloud cold-start behavior is clearly distinguished from local warm-start inference.
- [ ] Raw Kaggle CSVs and transaction-level development/test outputs remain outside public source control and deployment.
