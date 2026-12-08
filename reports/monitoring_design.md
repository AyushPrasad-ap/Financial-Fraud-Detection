# Phase 29 — Monitoring Design

## 1. Objective

This document defines how the Financial Fraud Detection system should be monitored after deployment. The objective is to identify service instability, invalid incoming transaction data, changes in transaction distributions, changes in fraud-score distributions, and eventual deterioration in model performance.

This phase is a **monitoring design**, not a production observability implementation. No monitoring agent, metrics database, dashboard, scheduled drift job, or paid monitoring service is introduced. The design follows the project outline's Phase 29 requirements (system metrics, data quality, data drift, prediction drift, model performance, and concept drift).

The deployed service is the existing FastAPI application packaged as a Docker image and hosted as a Render Free Web Service.

## 2. Current System Context

| Component | Current configuration |
|---|---|
| Dataset used for model development | IEEE-CIS Fraud Detection |
| Selected model | HistGradientBoostingClassifier |
| Model version | `1.0.0` |
| Model input schema | 472 features (432 raw features and 40 engineered features) |
| Decision threshold | `0.21` |
| API | FastAPI: `/health`, `/predict`, `/model-info` |
| Container | Docker |
| Hosting | Render Free Web Service |
| Deployment history mode | `cold_start` |
| API health check | `/health` |

The cloud service deliberately runs in `cold_start` mode. It does not load the private IEEE-CIS development-history CSV. The in-memory historical feature state begins empty and is updated only from successfully processed requests received by the running process.

Consequently, cloud predictions do not have the same initial historical context as the Phase 23 validation experiment, which was warm-started with development data. The model's Phase 21 evaluation metrics must not be presented as measured performance on live cloud traffic.

## 3. Monitoring Objectives

Monitoring should answer five operational questions:

1. **Is the API available and responsive?** Check request volume, latency, errors, CPU and memory.
2. **Are incoming transactions valid?** Check missing fields, schema compatibility, invalid numerical values and unseen categories.
3. **Has the input population changed?** Compare production feature distributions with an approved training/development reference.
4. **Have model scores changed?** Monitor fraud-probability distributions and the proportion of transactions flagged by the configured threshold.
5. **Is the model still effective?** Once reliable fraud labels become available, measure predictive performance over time.

Monitoring observations should trigger investigation. They should not automatically change the model, threshold, or deployment configuration.

## 4. System Monitoring

The following service-level measurements are relevant to the deployed API.

| Metric | What to observe | Why it matters |
|---|---|---|
| Request count | Total requests and requests by endpoint over time | Identifies traffic changes and unexpected request volume |
| Request latency | Median and upper-percentile latency (for example p95) by endpoint | Identifies slow inference and cold-start delays |
| Error rate | HTTP 4xx and 5xx responses, with particular attention to 5xx | Separates invalid client requests from application/runtime failures |
| Availability | Health-check success, service restarts and periods when the service is unavailable | Identifies downtime and failed starts |
| CPU usage | CPU utilization during build/runtime and busy periods | Helps identify resource saturation |
| Memory usage | Runtime memory and possible memory-related restarts | Important given the constrained free instance resources |

### Current evidence and implementation status

- `GET /health` returns the service health response and is configured as the Render health-check path.
- Uvicorn emits request/access logs, which can help investigate requests and HTTP status codes.
- Render provides service-level deployment, log and resource information through its dashboard.
- The application does **not** currently implement a dedicated metrics endpoint, persistent request counter, latency histogram, alerting rule, or monitoring dashboard.

For the current portfolio deployment, basic manual inspection of the Render service status, logs and available resource graphs is sufficient. Persistent telemetry collection is future work, not a Phase 29 deliverable.

## 5. Data Quality Monitoring

The API should continue to enforce the input contract before feature generation and prediction. Data-quality observations should cover:

| Check | What to monitor | Expected response |
|---|---|---|
| Required identifiers/time | Missing or invalid `TransactionID` and `TransactionDT` | Reject the request through request validation |
| Numeric validity | Non-numeric, non-finite or invalid numeric values | Reject invalid input; do not pass it to the model |
| Optional fields | Frequency of omitted or null optional transaction fields | Track aggregate missingness because missingness can be informative |
| Schema compatibility | Unexpected fields or changes to the expected feature contract | Reject incompatible input and investigate the client/schema change |
| Categorical values | New or unseen category values | Track their frequency; confirm the fitted encoder's defined unseen-category behavior |
| Generated feature schema | Presence and order of the expected 472 model input columns | Treat a mismatch as an inference error and do not silently score with a partial schema |

The project intentionally supports optional/missing transaction information. Missing optional values are not automatically an API failure; a change in their rate may, however, indicate a changed upstream data source.

The IEEE-CIS dataset contains anonymized predictors. Monitoring should describe observable columns and engineered features without inventing business meanings for anonymized fields.

### Data-handling rule

Do not store or send the raw IEEE-CIS competition dataset to the public hosting service for monitoring. Do not log complete transaction payloads. Prefer aggregate counts, schema/error summaries and score distributions. Avoid recording sensitive or identifying transaction details in general application logs.

## 6. Data Drift Monitoring

Data drift is a change in the distribution of incoming feature values compared with the reference population used during model development.

### Reference and production populations

- **Reference:** training/development-period feature distributions computed in the controlled local project environment.
- **Production:** aggregate feature distributions from incoming cloud requests, grouped over an appropriate observation window.

Compare important raw and engineered features, for example:

- `TransactionAmt` and `log_transaction_amount`
- `TransactionDT`-derived time features
- `ProductCD`
- `card1` and selected categorical combinations
- `P_emaildomain`
- identity availability and missingness indicators
- selected frequency and historical features, interpreted with the active history mode in mind

Numeric features can be compared using distribution summaries, quantiles and suitable statistical distance tests. Categorical features can be compared using category proportions, including the share of previously unseen values. Any drift statistic should be interpreted alongside sample size and business context; a statistical difference alone does not establish a model failure.

### Cold-start interpretation

The production service starts with empty historical state. Historical/frequency features in early cloud requests therefore differ by design from the warm-started development reference. Comparisons involving these features must account for the `cold_start` deployment mode and the age/volume of the in-memory request history. Do not label this expected initialization difference as unexpected drift.

The private development CSV should remain outside the public service and the public repository. A future monitoring implementation can use safely exported aggregate reference statistics instead of moving the underlying competition data.

## 7. Prediction Drift Monitoring

Prediction drift concerns changes in the distribution of the model's fraud scores, independent of whether labels are immediately available.

Monitor:

- Distribution of `fraud_probability` across score bands.
- Mean, median and selected percentiles of the score distribution.
- Percentage of scores at or above the configured threshold (`0.21`).
- `FLAG` and `PASS` proportions over time.
- Changes by broad, non-sensitive transaction segments where sample sizes are adequate.

The project outline illustrates this using the share of scores in the `0.00–0.10` range: a change from 80% in training to 40% in production may indicate that something has changed. This is an investigation signal, not proof of degraded model quality.

### Interpretation

A shift in fraud-score distribution can result from changes in the input population, cold-start history, model behavior, or upstream data handling. Investigate the input distributions and deployment history before drawing conclusions. Do not automatically change the 0.21 threshold in response to score drift.

## 8. Model Performance Monitoring

Prediction scores alone cannot establish whether the model is still detecting fraud correctly. Performance monitoring requires reliable ground-truth labels that become available after transactions are reviewed or otherwise confirmed.

When labels become available, evaluate performance over chronological windows and compare it with the project's validation/test evidence. Track:

| Metric | Monitoring purpose |
|---|---|
| Precision | Fraction of flagged transactions that are actually fraudulent |
| Recall | Fraction of fraudulent transactions successfully flagged |
| PR-AUC / Average Precision | Ranking quality under class imbalance |
| False Positive Rate (FPR) | Rate of legitimate transactions incorrectly flagged |
| Calibration | Agreement between predicted probabilities and observed fraud frequency |

Report the number of labelled transactions and fraud prevalence alongside every metric. For a low fraud rate, small windows may contain too few positive examples for stable conclusions. Use sufficiently large windows and compare like-for-like time periods.

The deployed cold-start service does not currently collect or persist fraud labels. Therefore, live precision, recall, PR-AUC, FPR and calibration are **not currently measurable** from the public API alone. The Phase 21 final unseen-test metrics remain offline evaluation results, not live production metrics.

## 9. Concept Drift

Concept drift is a change in the relationship between transaction features and the fraud target. In this project, fraud strategies can change over time, weakening relationships learned from historical transactions and potentially degrading model performance.

The monitoring sequence is:

```text
Fraud strategy or transaction behavior changes
                    ↓
Previously learned feature/target relationships weaken
                    ↓
Prediction quality may deteriorate
                    ↓
Delayed fraud labels confirm or reject the concern
                    ↓
Investigate, validate and decide whether retraining is justified
```

A change in input data or score distribution is a possible early warning, but confirmed concept drift requires labelled outcomes or other credible evidence that the relationship with the target has changed.

## 10. Alerting and Corrective Actions

No automated alerting system is implemented in this phase. The following response plan defines what should happen if monitoring observations become available.

| Signal | Investigation / corrective action |
|---|---|
| Health checks fail or service repeatedly restarts | Inspect Render deployment/runtime logs, verify startup configuration and model artifact availability |
| Sustained increase in 5xx responses | Inspect application exceptions, input patterns and resource usage; roll back to the last known-good deployment if needed |
| Increased latency or memory pressure | Inspect request volume and feature-generation behavior; simplify or optimize only after identifying the bottleneck |
| Increase in invalid requests or schema errors | Check the client/data integration and feature contract; do not silently coerce incompatible payloads |
| Significant feature-distribution change | Compare the affected feature against the reference period and investigate upstream data changes |
| Significant score/FLAG-rate change | Check input drift, history mode, request mix and model version before changing any decision policy |
| Degraded metrics after labels arrive | Verify label quality and sample size, perform chronological error analysis, and evaluate a candidate model offline |
| Suspected concept drift | Re-run time-aware validation and model comparison; deploy a replacement only after review and testing |

Thresholds for alerts should be established from observed baseline variability and operational requirements. This document does not invent fixed production alert thresholds because the project does not yet have sustained production telemetry or labelled production history.

## 11. Current Deployment Limitations

The following limitations are important when interpreting observations from the current public deployment:

1. **Free-instance sleep/cold start:** The Render Free service may spin down after inactivity. The first request after sleep can be delayed while the instance wakes.
2. **Cold-start historical features:** The service runs with `FRAUD_HISTORY_MODE=cold`. It does not load the 501,959-row development history used by the local Phase 23 warm-start validation.
3. **In-memory state:** New request history exists only in the running process. A service restart or sleep/wake cycle can reset this history. Multiple instances would not share the same state.
4. **No durable telemetry store:** Request statistics, score distributions and feature summaries are not currently collected in a persistent monitoring database.
5. **No production labels:** The public inference API does not receive confirmed fraud outcomes, so live model performance metrics cannot currently be calculated.
6. **No custom alerting/dashboard:** Monitoring is limited to available hosting-platform status/logs and the API health endpoint; no dedicated metrics dashboard or alert routing has been built.
7. **No public API authentication/rate limiting:** The current demonstration API should not be treated as a production financial service. Public access should be constrained before handling real financial or personal transaction data.
8. **Competition-data restriction:** The private IEEE-CIS data should not be uploaded to the public host or exposed through monitoring logs/storage.

The deployed service is a zero-cost portfolio demonstration. It is not presented as a production-grade fraud decision service.

## 12. Future Improvements

If the project is extended beyond the current zero-cost demonstration, practical improvements include:

- Add lightweight structured logs containing request timing, status, model version and aggregate outcomes without recording full transaction payloads.
- Track request count, latency and error-rate metrics over time.
- Export aggregate training-reference statistics locally and compare them with production aggregates without transferring the source competition data.
- Persist score summaries and deployment metadata in an appropriately governed store.
- Add a controlled process for importing delayed fraud labels and computing time-windowed performance metrics.
- Establish drift/alert thresholds from observed baselines and route alerts to an operator.
- Persist and share historical feature state if the service evolves into a multi-instance application.
- Add authentication, rate limiting and stronger operational controls before processing real transactions.
- Schedule retraining only after drift investigation, time-aware validation and model approval; do not automatically retrain on unverified production data.

These are future improvements, not implemented features of the current deployment. No paid monitoring service or additional infrastructure is required to complete this design phase.

## 13. Conclusion

Phase 29 defines a practical monitoring strategy for the deployed Financial Fraud Detection system. It covers system health, input data quality, feature drift, prediction-score drift, delayed-label model performance and fraud-specific concept drift.

The current project has a health endpoint, hosting-platform logs/status, a versioned model and a documented cold-start inference mode. It does not yet implement a persistent metrics pipeline, drift detector, model-performance evaluator for production labels, alerting system or monitoring dashboard.

The design explicitly accounts for the zero-cost Render deployment, cold-start historical context, in-memory state limitations and restrictions on sharing the IEEE-CIS competition data.

**Phase 29 Status: COMPLETED — Monitoring design documented.**

Next Phase: **Phase 30 — Final Project Documentation.**
