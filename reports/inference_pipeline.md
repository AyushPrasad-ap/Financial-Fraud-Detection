# Phase 23 — Build the Inference Pipeline

## 1. Objective

The objective of Phase 23 was to build an inference pipeline that accepts raw IEEE-CIS transaction data, validates the input, reconstructs the required Phase 8 engineered features, and generates fraud-risk predictions using the persisted Phase 22 model.

The pipeline converts raw transaction information into a fraud probability and an operational decision using the persisted threshold.

## 2. Inference Architecture

The implemented workflow is:

Raw Transaction JSON  
↓  
Pydantic Input Validation  
↓  
Phase 8 Feature Engineering  
↓  
Past-Only Frequency and Historical Features  
↓  
Persisted ML Pipeline  
↓  
Fraud Probability Estimation  
↓  
Threshold-Based Decision  
↓  
Structured Inference Response

## 3. Model Configuration

| Parameter | Value |
|---|---|
| Model | HistGradientBoosting |
| Model version | 1.0.0 |
| Expected model features | 472 |
| Original transaction features | 432 |
| Engineered features | 40 |
| Decision threshold | 0.21 |
| Model artifact | `artifacts/fraud_model.joblib` |

The saved model includes the fitted preprocessing pipeline and classifier. Upstream Phase 8 feature engineering is performed separately during inference.

## 4. Implementation

Created `src/fraud_detection/inference.py`.

The implementation includes:

- Dynamic Pydantic request validation based on the persisted model feature schema.
- Reuse of existing time, amount, missingness, and categorical-combination transformations.
- Incremental categorical frequency calculations.
- Past-only historical behavioral features.
- Historical state initialization using existing development transactions.
- Same-timestamp transaction batching to prevent temporal leakage.
- Chronological transaction validation.
- Loading of the persisted model and threshold configuration.
- Fraud probability generation and threshold-based decisions.

The original Phase 8 feature representation was preserved, including the integer representation of `card1` and floating-point representation of `addr1` when generating categorical combinations.

## 5. Historical Context Management

Historical features are generated using transactions observed strictly before the transaction being scored.

The inference engine supports:

- Historical development-data initialization.
- Previous transaction counts.
- Historical average and maximum transaction amounts.
- Time since previous transaction.
- Previous transaction counts within a 24-hour window.
- Past categorical frequencies.

Transactions sharing the same timestamp are staged and committed together, preventing them from influencing each other's historical features.

The inference engine was initialized using 501,959 development-period transactions without using fraud labels for historical feature generation.

## 6. Automated Testing

Created `tests/test_inference.py`.

The complete project test suite was executed successfully.

| Validation | Result |
|---|---:|
| Total tests passed | 188 |
| Tests failed | 0 |
| Execution time | 5.11 seconds |

Command:

`pytest -q`

Additional inference-specific validation covered input validation, historical feature parity, chronological processing, same-timestamp handling, warm-start behavior, model input schema, and failed-prediction handling.

## 7. Notebook Validation

Created `notebooks/16_inference_pipeline.ipynb`.

The notebook loaded the persisted model, initialized historical context, selected 32 unseen final-test transactions, and passed raw transaction fields into the inference engine.

Fraud labels were not used during this inference experiment.

### 7.1 Probability Reproducibility

The newly generated inference probabilities were compared against the previously stored Phase 21 final-test predictions.

| Metric | Result |
|---|---:|
| Transactions compared | 32 |
| Maximum absolute probability difference | 9.80118763926896e-17 |
| Mean absolute probability difference | 4.543484729072067e-17 |
| Transaction ID alignment | Passed |
| Probability comparison using `np.allclose()` | Passed |

The probability comparison used:

`np.allclose(inference_probabilities, phase21_probabilities, rtol=1e-8, atol=1e-10)`

The comparison passed successfully.

### 7.2 Decision Validation

The inference decisions were independently checked against the persisted threshold of 0.21.

All 32 sampled transaction decisions matched the expected Phase 21 threshold-based decisions.

### 7.3 Reproducibility Evidence

Generated:

`reports/inference_reproducibility_sample.csv`

This file contains the transaction ID, inference probability, Phase 21 probability, absolute difference, and inference decision.

## 8. Limitations

- Historical transaction state is maintained in memory and must be initialized again when the inference process restarts.
- The implementation assumes chronological transaction arrival and sequential processing.
- Distributed and concurrent inference processing is outside the scope of this phase.
- Reproducibility was verified on a 32-transaction sample rather than the entire final test set.

## 9. Conclusion

Phase 23 successfully established the raw-transaction inference pipeline using the persisted Phase 22 model.

The implementation reuses existing feature-engineering components, preserves historical feature calculations, prevents same-timestamp information leakage, validates incoming transaction data, and generates structured fraud-risk decisions.

The complete project test suite passed with 188 tests.

The 32-transaction reproducibility experiment demonstrated near-exact agreement between newly generated inference probabilities and the previously saved Phase 21 predictions.

**Phase 23 Status: COMPLETED**

Next Phase: Phase 24 — FastAPI Integration.