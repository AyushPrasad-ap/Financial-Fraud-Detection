# Financial Fraud Detection
<!-- 
[![CI](https://github.com/AyushPrasad-ap/Financial-Fraud-Detection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AyushPrasad-ap/Financial-Fraud-Detection/actions/workflows/ci.yml) -->

An end-to-end machine-learning project for ranking potentially fraudulent transactions and converting predicted fraud risk into an alert decision. The project uses the IEEE-CIS Fraud Detection dataset and emphasizes chronological evaluation, leakage-safe feature engineering, class-imbalance-aware experimentation, error analysis, explainability, reproducible inference, and lightweight deployment.

**Hosted API demo:** [financial-fraud-detection-api-8qsa.onrender.com](https://financial-fraud-detection-api-8qsa.onrender.com/docs) 

**Interactive API docs:** [Swagger UI](https://financial-fraud-detection-api-8qsa.onrender.com/docs) 

**Repository:** [AyushPrasad-ap/Financial-Fraud-Detection](https://github.com/AyushPrasad-ap/Financial-Fraud-Detection)


> **Demo and data notice:** The hosted service is a portfolio demonstration, not a production fraud-control system. Its recorded deployment configuration uses `cold_start` history mode and does not load the private IEEE-CIS development-history data. The free host may spin down while inactive, so availability and first-request latency can vary. The Kaggle CSV files and transaction-level derived data are not included in this repository or the cloud deployment. See [Limitations](#20-limitations) before interpreting a live response.

## Project at a glance

| Item | Result |
|---|---|
| Dataset | IEEE-CIS Fraud Detection |
| Labelled transactions | 590,540 |
| Fraud prevalence | 3.499% |
| Validation design | Chronological 70% train / 15% validation / 15% final test |
| Model inputs | 472 (432 original predictors + 40 engineered features) |
| Transformed pipeline features | 541 |
| Selected estimator | `HistGradientBoostingClassifier` |
| Persisted model version | `1.0.0` |
| Selected decision threshold | `0.21`, selected on validation data |
| Final-test Average Precision | **0.554651** |
| Final-test ROC-AUC | **0.910311** |
| Final-test precision / recall / F1 | **53.60% / 52.61% / 0.5310** |
| Final-test Precision@100 | **97.00%** |
| API | FastAPI (`/health`, `/predict`, `/model-info`) |
| Packaging and CI | Docker, GitHub Actions |
| Hosting | Render Free Web Service (cold-start demonstration mode) |

## System architecture

```text
IEEE-CIS transaction + identity CSVs
                 │
                 ▼
      Join on TransactionID
                 │
                 ▼
    Chronological 70 / 15 / 15 split
                 │
                 ▼
   Cleaning and exploratory analysis
                 │
                 ▼
   Current-transaction feature building
   + strictly past-only history features
                 │
                 ▼
   Fold-fitted preprocessing and encoding
                 │
                 ▼
   Baselines → model comparison → temporal CV
                 │
                 ▼
       Hyperparameter selection
                 │
                 ▼
    Validation threshold selection (0.21)
                 │
                 ▼
  Refit on train + validation; test once
                 │
                 ▼
   Versioned preprocessing/model artifact
                 │
                 ▼
 FastAPI → Docker → GitHub Actions → Render
```

The deployed service accepts a raw transaction payload, recreates the Phase 8 features, updates process-local historical state, applies the persisted preprocessing/model pipeline, and returns a fraud probability with a threshold-based `FLAG` or `PASS` decision. The current Render service deliberately starts without historical development data; its output is therefore not equivalent to locally warm-started inference.

---

## 1. Problem Statement

Fraud detection is an imbalanced, time-dependent binary classification problem. A transaction is labelled legitimate (`0`) or fraudulent (`1`), but a useful system should do more than emit a hard class. It should estimate a transaction's fraud probability and apply a separate decision policy to decide whether the transaction should be flagged for review.

The project investigates whether a model can rank fraudulent transactions effectively on a later time period while avoiding future-information leakage and managing the trade-off between missed fraud and false alerts.

## 2. Business Objective

The intended decision-support workflow is:

1. Receive transaction attributes available at scoring time.
2. Estimate the probability that the transaction is fraudulent.
3. Compare that probability with a configurable decision threshold.
4. Return an alert decision for a downstream review process.

The model is not connected to a bank, payment processor, customer account, or real fraud-review workflow. The threshold used here is a research/demo operating point, not a threshold approved against real operational costs or investigator capacity.

## 3. Dataset

The project uses the [IEEE-CIS Fraud Detection competition dataset on Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection/data). The labelled training data contains two files:

- `train_transaction.csv` — transaction attributes and the `isFraud` target.
- `train_identity.csv` — additional identity/device attributes for a subset of transactions.

The files are joined with a **left join on `TransactionID`**. The resulting labelled dataset contains 590,540 transactions. The identity file contains 144,233 rows, so identity attributes are not available for every transaction. The overall fraud prevalence is approximately 3.499% (20,663 fraud cases).

| Chronological partition | Rows | Fraud cases | Fraud rate |
|---|---:|---:|---:|
| Train (70%) | 413,378 | 14,538 | 3.5169% |
| Validation (15%) | 88,581 | 3,042 | 3.4341% |
| Final test (15%) | 88,581 | 3,083 | 3.4804% |
| **Total** | **590,540** | **20,663** | **3.4990%** |

`TransactionDT` is elapsed time from an unknown reference point, not a verified calendar timestamp. Time-derived fields are therefore described as elapsed-day/hour buckets, not real-world dates or local clock times. Many dataset predictors are anonymized; the project does not assign unsupported business meanings to them.

**Obtaining the data:** Download the competition files from Kaggle after accepting the competition terms, then place the two CSV files under `data/raw/`. The dataset is not redistributed by this repository.

## 4. Data Challenges

The main challenges identified in the audit were:

- **Class imbalance:** only about 3.5% of the labelled transactions are fraudulent, making accuracy alone misleading.
- **Missingness:** the joined dataset has substantial missingness, particularly because identity records are absent for many transactions.
- **Categorical cardinality:** card, address, email-domain, and device columns contain categorical values with varying cardinalities.
- **Temporal structure:** transaction behavior can change over time, so a random-only split would not reflect the intended future-scoring setting.
- **Anonymized predictors:** many `C*`, `D*`, `V*`, and identity fields have no fully documented semantic interpretation.
- **History dependence:** frequency and behavioral features must use only information from earlier transactions.

The audit reported 0 exact duplicate rows and 0 duplicated `TransactionID` values in the joined data. Repeated observable card/address/device combinations were not automatically treated as duplicate transactions.

## 5. Data Cleaning

Cleaning was evidence-led rather than based on indiscriminate row/column deletion:

- Missingness was examined by feature, row, fraud class, and time period. Missing values were not globally dropped; missingness itself can carry signal.
- Duplicate checks were performed for full rows and `TransactionID`. Repeated combinations of observable transaction attributes were retained unless there was evidence of a data error.
- Numeric extremes were investigated rather than automatically removed. Large transaction amounts may represent legitimate activity or fraud-related behavior.
- The original `TransactionAmt` was retained; a `log1p` representation was engineered as an additional feature.
- Missing-value imputation and category handling are learned within the training portion of the fitted preprocessing pipeline, then applied to validation/test/inference data.
- Empty/whitespace strings and suspicious data representations were reviewed without imposing arbitrary semantic normalization on anonymized categories.

The cleaning analysis did not justify blanket deletion of the high-missingness fields or outliers.

## 6. Exploratory Data Analysis

The EDA examined the class distribution, transaction amount on raw and log scales, fraud patterns over elapsed time, product categories, missingness, feature cardinality, split-to-split distribution changes, amount buckets, identity availability, and selected correlations.

Selected figures from `reports/figures/`:

### Class distribution

![IEEE-CIS class distribution](reports/figures/01_class_distribution.png)

### Fraud rate over elapsed time

![Fraud rate over elapsed time](reports/figures/04_fraud_rate_over_time.png)

`TransactionDT` is an elapsed-time measure, so this plot should not be interpreted as a calendar-date trend.

## 7. Validation Strategy

The data is sorted by `TransactionDT` and divided chronologically into 70% training, 15% validation, and 15% final test partitions. This keeps the latest 15% as an out-of-time holdout.

Four expanding chronological folds are also used within the training period. Each fold fits its own preprocessing pipeline using only that fold's training observations and evaluates on the next time block. This assesses how ranking performance changes as the evaluation period moves forward.

The final test set was excluded from model selection, hyperparameter tuning, feature-selection decisions, and threshold selection. It was used for the final evaluation after those decisions were frozen. Because the folds were also used during tuning, the tuned cross-validation score is not treated as an independent final performance estimate.

## 8. Feature Engineering

The model receives 432 original predictor columns and 40 engineered features (472 inputs in total). Feature engineering includes:

- **Time:** `elapsed_day`, `elapsed_hour`, and six-hour `time_bucket` from `TransactionDT`.
- **Amount:** `log_transaction_amount`, `amount_decimal_part`, and `amount_bucket`, while retaining the original amount.
- **Missingness:** total and feature-group missingness indicators, including identity availability.
- **Past-only frequency:** historical occurrence/frequency features for selected card, email-domain, and device categories.
- **Categorical combinations:** four combinations involving card, address, email-domain, product, and device attributes.
- **Historical behavior:** prior transaction count, average/max previous amount, time since the previous transaction, and previous transaction count within 24 hours for selected entity proxies.

Historical entity keys (such as card, card/address, device, and email-domain combinations) are **proxies**, not verified customer identities. For each transaction, the historical calculations use strictly earlier observations; transactions with the same timestamp are handled as a batch so they do not update one another's history. The feature-generation logic does not use `isFraud` to calculate these statistics.

The fitted preprocessing pipeline transforms the 472 model inputs into 541 features for the selected estimator. Further details are in [`reports/feature_engineering.md`](reports/feature_engineering.md) and [`reports/feature_catalogue.csv`](reports/feature_catalogue.csv).

## 9. Class Imbalance

Average Precision / PR-AUC is the primary ranking metric because the positive class is rare. The project established a Dummy baseline and compared logistic regression, decision trees, random forests, HistGradientBoosting, and XGBoost.

Imbalance experiments included class weighting and 1:1 random undersampling for selected pilot models. XGBoost used `scale_pos_weight`, calculated from the applicable training labels (and recalculated within each temporal training fold during CV). These experiments were kept separate from validation/test data. The final selected estimator is HistGradientBoosting; it was selected on temporal validation evidence, not because SMOTE or a resampling technique was applied to the final model. SMOTE was not used in the final pipeline.

## 10. Model Experiments

The initial comparison included:

- Dummy Classifier — negative-control baseline.
- Logistic Regression — linear reference model.
- Decision Tree — single-tree nonlinear baseline.
- Random Forest — bagged tree ensemble.
- HistGradientBoosting — histogram-based gradient-boosted trees.
- XGBoost — gradient-boosted tree challenger with training-derived class weighting.

Average Precision was the primary comparison metric. In the four-fold expanding temporal evaluation, HistGradientBoosting achieved the highest mean Average Precision (**0.575285**) and led in all four individual folds. XGBoost achieved mean Average Precision of 0.523873; Random Forest achieved 0.520609. The selected model therefore came from measured comparisons rather than choosing a complex estimator without baselines.

See [`reports/model_experimentation.md`](reports/model_experimentation.md), [`reports/temporal_cross_validation.md`](reports/temporal_cross_validation.md), and [`reports/model_selection.md`](reports/model_selection.md).

## 11. Hyperparameter Tuning

HistGradientBoosting and XGBoost were tuned using four expanding chronological folds, with Average Precision as the optimization metric. The best HistGradientBoosting configuration achieved mean four-fold Average Precision of **0.584094** (standard deviation **0.023772**).

The selected parameters were:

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

The same folds were used for tuning and model selection, so this score is a model-development result rather than an unbiased final estimate. Final performance is reported separately on the untouched chronological holdout. Details: [`reports/hyperparameter_tuning.md`](reports/hyperparameter_tuning.md).

## 12. Evaluation

The final model was refitted on the combined training and validation partitions (501,959 transactions). The final chronological test partition contains 88,581 transactions, including 3,083 fraud cases. The threshold was frozen at 0.21 based on validation data before the final test evaluation.

**Final chronological test results — HistGradientBoosting, threshold = 0.21**

| Metric | Final test |
|---|---:|
| Average Precision / PR-AUC | **0.554651** |
| ROC-AUC | **0.910311** |
| Precision | **0.536021** |
| Recall | **0.526111** |
| F1-score | **0.531020** |
| False Positive Rate | **0.016421** |
| Brier score | **0.021414** |
| Precision@100 | **0.970000** |
| Recall@100 | **0.031463** |

At the selected threshold, the confusion matrix was:

| | Predicted legitimate | Predicted fraud |
|---|---:|---:|
| Actual legitimate | 84,094 | 1,404 |
| Actual fraud | 1,461 | 1,622 |

Precision@100 is calculated across the entire final test period: 97 of the 100 highest-scoring transactions were fraudulent. It is not a daily top-100 metric. Accuracy is not used as the primary success criterion because of class imbalance.

![Final test confusion matrix](reports/figures/27_final_test_confusion_matrix.png)

![Final test calibration curve](reports/figures/26_final_test_calibration.png)

The Brier score and calibration curve assess probability reliability; no calibration transformation was fitted using final-test labels. Full metrics and methodology: [`reports/final_test_report.md`](reports/final_test_report.md).

## 13. Error Analysis

False-positive and false-negative analysis was performed on the validation partition, not on the final test set. The main slice analysis used HistGradientBoosting at the alternative validation threshold of 0.25 (the point chosen to satisfy an illustrative false-positive-rate limit of 1%). At that threshold, the validation confusion counts were 1,413 true positives, 834 false positives, 84,705 true negatives, and 1,629 false negatives.

Notable descriptive patterns included lower recall for `ProductCD = W` and for transactions without identity/device information. These slices overlap and should not be interpreted as independent causes of model errors. The analysis is observational and does not establish that any one feature causes a false positive or false negative. See [`reports/error_analysis.md`](reports/error_analysis.md).

## 14. Explainability

The project used permutation feature importance and SHAP to inspect model behavior, including global rankings and selected local examples (a high-confidence fraud, a false positive, a false negative, and a borderline transaction). `C1` and `C14` appeared prominently in both global analyses; transaction amount and selected `V*` and historical features also contributed.

The SHAP implementation used a permutation-based explainer for the selected HistGradientBoosting model. The global SHAP analysis used a small validation sample and is exploratory. Feature attributions describe how the fitted model's output is associated with its inputs; they do not establish causal effects or explain all segment-level error patterns.

![Global SHAP feature summary](reports/figures/25_shap_global_summary.png)

Details and local explanations: [`reports/model_explainability.md`](reports/model_explainability.md).

## 15. Final Model

| Property | Persisted value |
|---|---|
| Estimator | `HistGradientBoostingClassifier` |
| Model version | `1.0.0` |
| Training data | 501,959 chronological train + validation rows |
| Input schema | 472 raw/engineered columns |
| Transformed features | 541 |
| Decision threshold | 0.21 |
| Threshold strategy | Maximum F1 on validation data |
| Training date in model metadata | 2026-11-19 |

The versioned artifact at `artifacts/fraud_model.joblib` contains the fitted preprocessing and classifier pipeline. Metadata and the decision threshold are stored separately in `artifacts/model_metadata.json` and `artifacts/threshold_config.json`. The model artifact does not contain the Phase 8 feature-generation functions; the inference code calls the same feature functions before passing the resulting inputs to the persisted pipeline.

## 16. Inference API

The FastAPI application is defined in `app/main.py`.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Confirms that the inference engine is initialized |
| `POST` | `/predict` | Validates and scores a raw transaction |
| `GET` | `/model-info` | Returns model version, training date, feature-schema version, and history mode |
| `GET` | `/docs` | Interactive Swagger UI |

A prediction response has the following shape:

```json
{
  "transaction_id": 900000001,
  "fraud_probability": 0.03428109833979493,
  "decision": "PASS",
  "model_version": "1.0.0"
}
```

The response above is the recorded result of a synthetic cloud smoke test; it is not a benchmark prediction or a claim about model accuracy. The decision rule is `FLAG` when the probability is greater than or equal to `0.21`, otherwise `PASS`. Invalid payloads are rejected by validation; chronologically out-of-order transactions return HTTP 409.

### Example request

```bash
curl -X POST "https://financial-fraud-detection-api-8qsa.onrender.com/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "TransactionID": 900000001,
    "TransactionDT": 18000000,
    "TransactionAmt": 149.99,
    "ProductCD": "W",
    "card1": 999991,
    "addr1": 999.0,
    "P_emaildomain": "example.test",
    "DeviceType": "desktop",
    "DeviceInfo": "synthetic-demo-device"
  }'
```

Optional input attributes may be omitted and are handled according to the fitted schema/preprocessing behavior. For repeatable local inference with the same historical context used during model validation, run the API in warm mode and provide the generated development-history file. The public deployment is configured for cold-start demo mode instead.

## 17. Docker

The Docker image uses `python:3.12-slim`, installs the pinned runtime dependencies from `requirements-docker.txt`, copies the API/source code and persisted model artifacts, excludes the dataset, and runs as a non-root user.

Build and run the public-demo configuration locally:

```bash
docker build -t financial-fraud-detection:1.0.0 .
docker run --rm -p 8000:8000 \
  -e FRAUD_HISTORY_MODE=cold \
  -e PORT=8000 \
  financial-fraud-detection:1.0.0
```

Open [http://localhost:8000/docs](http://localhost:8000/docs). To use warm-start mode locally, provide the expected development-history CSV at the configured path (or set `FRAUD_HISTORY_PATH`); do not bake that private transaction-level file into the Docker image.

## 18. Monitoring

Phase 29 delivers a monitoring **design**, not a live observability stack. The design covers service request count/latency/error rate/availability/resource usage; input data quality; feature drift; score-distribution drift; delayed-label performance (precision, recall, PR-AUC, FPR, calibration); and concept drift.

The current API exposes a health endpoint and emits application/access logs. Render provides service logs and resource/deployment information. The project does not currently include a persistent metrics store, monitoring dashboard, scheduled drift computation, automated alerting, label feedback store, or automatic retraining. See [`reports/monitoring_design.md`](reports/monitoring_design.md).

## 19. Reproducibility

### Environment

- Python **3.12** is required (`pyproject.toml` restricts Python to 3.12.x).
- Install the project and development tooling:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### Data preparation and notebooks

1. Download the two Kaggle CSV files and place them in `data/raw/`.
2. Generate the merged interim dataset:

```bash
python src/data/make_dataset.py
```

This writes `data/interim/train_merged.csv`. The numbered notebooks in `notebooks/` document the data audit, cleaning, EDA, baselines, feature work, model experiments, temporal validation, tuning, final evaluation, persistence, inference, and API validation. Run the notebooks in their documented sequence and ensure required intermediate data files have been generated. The repository does not currently provide a single `make train` command or a one-command end-to-end training orchestrator.

### Automated checks

```bash
ruff check app src tests
python -m pytest -q
```

The latest recorded complete local suite contained **207 passing tests**. GitHub Actions runs linting, the complete test suite, Docker build-input checks, and a Docker image build on pushes to `main` and pull requests targeting `main`. The latest workflow run on the Phase 29 commit completed successfully.

### Run the API locally without the dataset (demo mode)

The API can run against the tracked model artifacts in cold-start mode without the Kaggle CSVs:

```bash
# Windows PowerShell:
$env:FRAUD_HISTORY_MODE = "cold"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```bash
# macOS / Linux:
FRAUD_HISTORY_MODE=cold python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Warm mode is the default when the environment variable is omitted; it requires the generated `data/processed/feature_engineered_development.csv` with the expected development row count.

### Deployment and versioning

`render.yaml` describes the Render Docker Web Service, health-check path, free plan, and cold-start environment. The current cloud service uses `FRAUD_HISTORY_MODE=cold`. The tracked model artifacts are version `1.0.0`; model metadata records the training date and dataset/feature schema version. The GitHub Actions workflow builds the container but does not publish it to a container registry.

## 20. Limitations

- **Portfolio demonstration only:** this project is not validated for use in live financial decisions, payment authorization, or customer treatment.
- **Dataset scope:** IEEE-CIS is a historical, anonymized competition dataset. Its features and fraud prevalence may not represent a current institution or payment stream.
- **Unknown feature semantics:** many predictors are anonymized; interpretation is limited to documented attributes and observed behavior.
- **No verified customer identifier:** historical entity keys are proxies and do not prove customer-level generalization.
- **Threshold trade-off:** 0.21 maximizes validation F1, but its final-test false-positive rate is 1.6421%. A real deployment would need a threshold selected against measured review capacity and the costs of missed fraud and false alerts.
- **Cold-start cloud history:** Render starts with empty historical state. Early predictions do not have the development warm-start context used in local reproducibility checks. History is held in process memory and can reset when the service sleeps or restarts.
- **Free hosting behavior:** the Render Free Web Service may spin down after inactivity, so the first request can be delayed. The deployment is not designed for high availability or production-scale traffic.
- **Monitoring and feedback:** no persistent telemetry, delayed-label collection, alerting, or automatic model retraining is implemented.
- **Operational controls:** the public demo is not a secured production API and does not implement a full production authentication, authorization, abuse-protection, or incident-response system.
- **Reproducibility workflow:** model development is documented through numbered notebooks; the repository does not yet expose a single end-to-end training CLI.
- **Explainability:** permutation importance and SHAP are model-attribution tools, not causal explanations; the global SHAP sample is exploratory.

## 21. Future Work

1. Add a durable, shared history/state store so historical features remain consistent across process restarts and multiple API instances.
2. Add API authentication, rate limiting, request quotas, structured aggregate telemetry, and a monitoring dashboard with alert rules.
3. Establish a delayed-label feedback process and evaluate precision, recall, PR-AUC, FPR, calibration, and concept drift on chronological production windows.
4. Automate reproducible training, evaluation, model registration, and controlled redeployment without exposing Kaggle data.
5. Evaluate cost-sensitive threshold policies with real review-capacity and false-positive/false-negative cost assumptions.
6. Expand temporal and entity-proxy robustness checks, while avoiding claims that proxy keys are verified customer identities.
7. Expand explainability validation and local explanations on larger, carefully selected samples.
8. Add load/performance tests and production security hardening before considering any real operational use.

---

## Repository layout

```text
Financial-Fraud-Detection/
├── .github/
│   └── workflows/
│       └── ci.yml
├── app/
│   └── main.py
├── artifacts/
│   ├── fraud_model.joblib
│   ├── model_metadata.json
│   └── threshold_config.json
├── docs/
│   ├── problem_definition.md
│   └── leakage_prevention.md
├── notebooks/                 # numbered research and validation notebooks
├── reports/                   # phase reports, tables, CSV summaries and figures
│   └── figures/
├── src/
│   ├── data/                   # data preparation, cleaning and feature engineering
│   └── fraud_detection/        # pipelines, model evaluation, inference and persistence
├── tests/                      # pytest unit and integration tests
├── .dockerignore
├── .gitignore
├── Dockerfile
├── pyproject.toml
├── render.yaml
└── requirements-docker.txt
```

`data/` is intentionally absent from the public repository. Download the competition data independently and generate local intermediate/processed files as described above.

## Documentation and reports

- [Problem definition](docs/problem_definition.md)
- [Leakage prevention ledger](docs/leakage_prevention.md)
- [Data audit](reports/data_audit.md)
- [Cleaning decisions](reports/data_cleaning.md)
- [EDA](reports/eda.md)
- [Chronological split strategy](reports/split_strategy.md)
- [Feature engineering](reports/feature_engineering.md)
- [Temporal cross-validation](reports/temporal_cross_validation.md)
- [Hyperparameter tuning](reports/hyperparameter_tuning.md)
- [Threshold optimization](reports/threshold_optimization.md)
- [Final unseen-test report](reports/final_test_report.md)
- [Error analysis](reports/error_analysis.md)
- [Explainability](reports/model_explainability.md)
- [Inference pipeline](reports/inference_pipeline.md)
- [Testing](reports/testing.md)
- [Docker](reports/docker.md)
- [CI/CD](reports/cicd.md)
- [Cloud deployment](reports/deployment.md)
- [Monitoring design](reports/monitoring_design.md)

## Acknowledgements

The project uses the IEEE-CIS Fraud Detection competition data. Dataset access and use are governed by the competition's terms on Kaggle. This repository does not redistribute the dataset.
