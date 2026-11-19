# Phase 22 — Model Persistence & Versioning

**Status:** Complete. The selected fitted pipeline was persisted, metadata and threshold configuration were saved, artifact integrity was verified, and prediction reproducibility checks passed.

## 1. Objective

Convert the selected HistGradientBoosting fraud-detection model into a reusable, versioned artifact.

The persistence package contains:

- The complete fitted scikit-learn preprocessing and estimator pipeline.
- Model metadata describing the model, training data, feature schema, dependencies, source-code commit, and evaluation evidence.
- The frozen classification threshold and decision rule.

The final chronological test labels were not used to fit the persisted model, estimate preprocessing statistics, or select the threshold.

## 2. Selected model and frozen configuration

| Attribute | Value |
|---|---|
| Model version | `1.0.0` |
| Model | `HistGradientBoostingClassifier` |
| Training rows | 501,959 (original training + validation) |
| Raw input features | 472 |
| Transformed features | 541 |
| Primary threshold | 0.21 |
| Threshold strategy | Maximum validation F1 |
| Alternative threshold | 0.25 (inactive; illustrative FPR <= 1% scenario) |
| Random state | 42 |

The estimator configuration persisted in metadata is:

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

The saved pipeline has the following steps:

```text
preprocessor
    -> to_dense
        -> classifier
```

The Phase 13 preprocessing configuration is retained: `scale_numeric=False`, `low_cardinality_threshold=20`, and `dense_output=True`.

## 3. Training and dataset provenance

The pipeline was refitted using the complete 85% development period, comprising 501,959 chronologically ordered transactions. The final 15% test partition was excluded from fitting.

| Provenance field | Recorded value |
|---|---|
| Dataset version | `ieee-cis-engineered-v1-9e44ee3783e91117` |
| Engineered dataset rows | 590,540 |
| Engineered dataset SHA-256 | `84641eb717eb03ec57595141557d8ffeb67d4de8f8d95d63c8828dd275286166` |
| Training-target rows | 501,959 |
| Training-target SHA-256 | `c61011b121c971971f436650b31e719eb0b7a72607c12f1ce2a1212fa586cd9d` |
| Training-transaction-ID SHA-256 | `0c0a74b9862fe674660bb69a0f8706dc845bd16bd4797c9b17d364bf30602815` |
| Feature-schema SHA-256 | `6452e4b38f714967bc44221f944676bfa38e05d2e5e929f4897a5089ae4da158` |
| Git commit | `96e82b7f8efa75406b44134e2a0e4e2585577943` |
| Git working tree at metadata capture | Clean |

The recorded training fraud rate was 3.5023%.

The reproducibility fit took 404.008 seconds (approximately 6.73 minutes). This is the runtime recorded in the saved metadata and agrees with the executed notebook's output.

## 4. Persisted artifacts

The following files were generated in `artifacts/`:

| File | Size | Purpose |
|---|---:|---|
| `fraud_model.joblib` | 1,171,748 bytes (1.1175 MiB) | Complete fitted preprocessing + model pipeline |
| `model_metadata.json` | 31,448 bytes | Version, provenance, feature schema, package versions, training and evaluation metadata, and artifact fingerprint |
| `threshold_config.json` | 787 bytes | Model version, threshold, class mapping, decision rule and selection rationale |

### 4.1 Model artifact checksum

SHA-256:

```text
57bc96b7cb8a977889eb52339f67165406f287d5cdf7ff9a8ff78026828dbdfb
```

The checksum calculated directly from the uploaded `fraud_model.joblib` matches the checksum recorded in `model_metadata.json`. The actual file size also matches the metadata value.

### 4.2 Frozen threshold configuration

The threshold configuration records:

- Model version: `1.0.0`
- Model: `HistGradientBoosting`
- Threshold: `0.21`
- Decision rule: predict fraud when positive-class probability is greater than or equal to 0.21.
- Selection source: Phase 17 validation data.
- Selection strategy: Maximum validation F1.
- Class mapping: `0 = Legitimate`, `1 = Fraud`.

The alternative threshold of 0.25 is recorded but inactive.

## 5. Software environment

The metadata records:

| Component | Version |
|---|---|
| Python | 3.12.0 |
| scikit-learn | 1.9.1 |
| NumPy | 2.5.3 |
| pandas | 3.0.6 |
| joblib | 1.6.0 |
| SciPy | 1.18.1 |

The saved pipeline should be loaded in a compatible environment using the recorded dependency versions. Cross-version loading of pickle/joblib-based scikit-learn artifacts is not guaranteed. Only load joblib artifacts from a trusted source because deserialization can execute code.

## 6. Persistence and reproducibility validation

### 6.1 Artifact creation

The notebook successfully created all three expected artifacts in `artifacts/`.

### 6.2 Reload and prediction round-trip

The saved pipeline was reloaded with checksum verification enabled. The loaded object contained the expected pipeline steps:

```text
['preprocessor', 'to_dense', 'classifier']
```

On the 32-row smoke-test sample, the maximum and mean absolute probability differences between the in-memory pipeline and the reloaded artifact were both zero at the printed precision:

```text
Maximum prediction difference: 0.000000000000000
Mean prediction difference: 0.000000000000000
MODEL SERIALIZATION ROUND-TRIP CHECK PASSED.
```

### 6.3 Reproducibility against Phase 21

The reloaded persisted pipeline was also compared against the saved Phase 21 probabilities on a 20-transaction final-test feature sample. Only transaction features and previously saved probabilities were used; no test labels were loaded for this check.

```text
Maximum difference from Phase 21 test probabilities: 0.000000000000
Phase 21 probability reproducibility check PASSED.
```

This confirms that the persisted pipeline reproduces the saved Phase 21 predictions on the sampled feature rows.

## 7. Upstream feature-engineering contract

The persisted joblib artifact contains the complete fitted Phase 13 preprocessing pipeline and HistGradientBoosting estimator. It does **not** contain the upstream Phase 8 feature-engineering functions.

The model expects an already engineered transaction DataFrame with the 472 raw input columns recorded in `model_metadata.json`.

The required upstream transformations are:

- `add_time_features`
- `add_amount_features`
- `add_missingness_features`
- `add_frequency_features`
- `add_categorical_combinations`
- `add_historical_features`

Historical behavioral features require prior transaction context. The joblib model does not itself maintain historical entity state. Phase 23 must therefore connect raw transaction validation, upstream feature generation and the persisted pipeline, and must define how historical state is supplied and updated without using future transactions.

## 8. Evaluation evidence retained in metadata

The metadata preserves the Phase 16 validation metrics, Phase 17 threshold-selection metrics and Phase 21 final-test metrics for traceability.

The final-test metrics recorded in the metadata are:

| Metric | Final test |
|---|---:|
| Average Precision | 0.554651 |
| ROC-AUC | 0.910311 |
| Precision | 0.536021 |
| Recall | 0.526111 |
| F1-score | 0.531020 |
| False Positive Rate | 0.016421 |
| Brier score | 0.021414 |
| Precision@100 | 0.970000 |
| Recall@100 | 0.031463 |

These are stored as historical evaluation evidence. They were not used to fit the persisted pipeline or change the frozen threshold.

## 9. Test-suite validation

The complete project test suite passed:

```text
180 passed in 3.80s
```

The user supplied the full-suite result. A separate focused-only Pytest output was not supplied; the persistence tests were included in the complete suite.

## 10. Versioning policy

The persisted artifact is version `1.0.0`.

For future versions, use the following practical policy:

| Version change | Appropriate use |
|---|---|
| Patch (1.0.x) | Metadata or packaging correction without changing model behavior or input contract |
| Minor (1.x.0) | Compatible retraining or model configuration update |
| Major (x.0.0) | Breaking change to the model's input-feature contract or inference interface |

Each released version should preserve its own model artifact, metadata, threshold configuration, source-code commit and dataset manifest. Existing artifacts should not be silently overwritten.

## 11. Generated deliverables

- `src/fraud_detection/persistence.py`
- `tests/test_persistence.py`
- `notebooks/15_model_persistence_versioning.ipynb`
- `artifacts/fraud_model.joblib`
- `artifacts/model_metadata.json`
- `artifacts/threshold_config.json`

## Phase 22 conclusion

Phase 22 successfully persisted the selected HistGradientBoosting pipeline as a versioned joblib artifact, together with metadata and the frozen threshold configuration.

The artifact checksum and size matched the metadata. Reloading the artifact reproduced the original pipeline's probabilities exactly on the smoke-test sample, and the persisted pipeline reproduced the saved Phase 21 probabilities exactly on the 20-row feature sample.

The full project test suite passed all 180 tests.

**Phase 22 — Model Persistence & Versioning is complete.** The next phase is Phase 23 — Build the Inference Pipeline. It must accept raw transaction input, apply the documented upstream feature-engineering contract, invoke the persisted pipeline, and return a fraud probability and threshold-based decision while respecting the historical-context requirements.
