# MaintainIQ 2.0 — Engineering Upgrade Plan

Status: implementation roadmap. This document distinguishes verified current limitations from proposed work. No production capability is claimed until code, tests, and deployment checks pass.

## Live implementation tracker (updated 2026-12-29)

- [x] Phase 0: create isolated maintainiq-2.0 branch; add Python 3.12 compile/test GitHub Actions workflow; add deterministic unit tests for temporal partition boundaries and train-only imputation.
- [x] Phase 1A implementation: three chronological partitions; train-only category/imputation/scaling fit; calibration-only candidate selection, isotonic calibration, and threshold selection; untouched-test metrics including Brier score; persist model preprocessing/calibrator metadata; consume persisted calibration in health-score and SHAP inference.
- [x] Phase 0 CI verification: latest GitHub Actions run passed dependency installation, Python compile checks, and the full pytest suite. Full model pipelines still need execution.
- [x] Phase 1A code/test verification: CI suite passes. [ ] Regenerate artifacts and inspect fresh final model-card/calibration diagnostics.
- [x] Phase 1B implementation: construct event/right-censoring bounds through the 60-day horizon; train XGBoost AFT on event and censored rows; use chronological train/validation/untouched-test partitions; add event-only error, median baseline, sampled Harrell C-index, model-card metadata, and unit tests.
- [x] Phase 1B code/test verification: CI suite passes, including censoring-boundary tests. [ ] Execute the AFT training pipeline and inspect fresh model-card metrics.
- [x] Phase 1C implementation: expanding-window classifier evaluation on development data with fold-level PR-AUC/ROC-AUC/Brier score; final-test classifier subgroup diagnostics by plant, machine type and criticality; RUL subgroup event-only MAE/RMSE and censoring-rate diagnostics; unit tests.
- [x] Phase 1C code/test verification: CI suite passes, including expanding-window and subgroup tests. [ ] Execute classifier/RUL pipelines and inspect fold stability and subgroup sample sizes before interpreting metrics.
- [x] Phase 8 implementation: liveness/readiness endpoints with model/data artifact checks; bounded inputs and pagination; production fail-closed tokens for telemetry, admin writes, and paid analyst calls; Render bootstrap; non-root Docker image; secret/data `.dockerignore`; CI Docker build and API container smoke test. [ ] Verify hosted Render startup, persistent-storage assumptions, and live external provider calls.

- [x] Phase 2 initial implementation: bounded SQLite telemetry queue; payload validation; idempotent event IDs and conflict detection; deterministic synthetic telemetry producer; batch consumer; rule-based demo alerts; API ingestion/status/alerts endpoints. [ ] Add production authentication, distributed broker/worker, event streaming UI, and external adapter validation.
- [x] Phase 3 initial implementation: historical PSI/KS and missingness diagnostics comparing early and late synthetic feature windows; JSON report and API endpoint. [ ] Add scheduled monitoring over live telemetry, reference/model version tracking, and labelled-outcome performance drift evaluation.

- [x] Phase 4 initial implementation: bounded what-if adjustments for vibration, temperature, load, and operating hours; rebuild latest rolling sensor features; compare baseline/scenario calibrated failure scores; flag extrapolation beyond training feature ranges; add Streamlit scenario UI. [ ] Validate with fresh trained artifacts and consider a physics-based twin only with defensible equipment equations.

- [x] Phase 5 initial implementation: SQLite work-order register, one-active-order-per-machine guard, validated state transitions, required actor/reason, immutable audit entries, recommendation-to-work-order API, and read-only Streamlit register. [ ] Add technician capacity/skills, inventory, time windows, budget optimisation, and external CMMS integration.
- [x] Phase 6 initial implementation: bounded PDF/TXT/Markdown ingestion, page-aware chunking, TF-IDF lexical retrieval, cited excerpts, low-score abstention, admin-token-protected uploads, and injection-safe excerpt-only response. [ ] Add semantic embeddings, stronger document extraction evaluation, and optional grounded generation with citation checks.

- [x] Phase 7 initial implementation: reproducible per-machine intervention-effectiveness sensitivity report (25/50/75% hypothetical reduction), break-even effectiveness, API endpoint, and scenario UI integration. [ ] Validate KPI reconciliation against Power BI/SQL exports and author/refresh a genuine PBIX in Power BI Desktop if available.

## Product direction

MaintainIQ is an industrial predictive-maintenance portfolio platform for a fictional manufacturer. The dataset is synthetic. The goal of 2.0 is to improve model validity, operational realism, observability, and decision traceability—not to add duplicate dashboards.

## Verified baseline

- Synthetic multi-plant dataset and reproducible data-generation pipeline.
- Data-quality validation, SQL analytics, feature engineering, statistics, anomaly detection.
- Failure classifiers, censor-aware AFT RUL survival modelling, SHAP explainability, risk scoring, business-impact estimates.
- Bounded local telemetry queue and historical feature-distribution drift diagnostics (initial implementation; not production streaming or live model-performance monitoring).
- Rule-based recommendations, knapsack scheduling, local deterministic GenAI fallback and optional LLM integration.
- FastAPI, Streamlit, SQLite default, PostgreSQL schema/support, Power BI export/DAX/Power Query documentation.
- Audited simulated work-order lifecycle and local manual retrieval with page citations.
- Interactive what-if scenario page and historical model-monitoring page in Streamlit.
- Current failure-model reference metrics are modest (ROC-AUC ~0.66; PR-AUC ~0.07) and must remain honestly reported.
- RUL model is documented as not beating the naive baseline (-2.1%).
- The 2.0 classifier uses a dedicated calibration partition and untouched final test; calibration and subgroup outputs still require a successful full-pipeline run.
- Live provider-backed LLM calls have not been verified with a real key.
- A real .pbix is not included; Docker has not been verified against a live daemon.

## Phase 0 — Safety and reproducibility

1. Preserve the existing main branch and work on a dedicated upgrade branch.
2. Run the current test suite and pipeline before changing model logic; record baseline outputs.
3. Capture dependency versions, dataset seed, model metrics, and generated artifact hashes.
4. Keep all synthetic data, simulated telemetry, and illustrative financial estimates explicitly labelled.
5. Do not commit secrets, real personal data, or credentials.

Acceptance:
- Existing tests pass before modifications.
- Baseline pipeline can be reproduced from documented commands.
- No baseline metric is silently replaced by a more favourable run.

## Phase 1 — ML validity and evaluation

### 1A. Leakage-safe probability calibration
- Create chronological train, calibration/validation, and untouched final test partitions.
- Fit preprocessing and candidate models only on training data.
- Select calibration method on calibration data (compare sigmoid and isotonic where sample size supports it).
- Evaluate discrimination and calibration once on the untouched test set.
- Report Brier score, reliability bins/diagram data, calibration error, PR-AUC, ROC-AUC, precision, recall, F1, confusion matrix, and threshold-specific metrics.
- Persist split dates, feature names, model version, calibration method, and threshold rationale in model artifacts.

### 1B. RUL target and baseline audit
- Inspect how days_to_next_failure is constructed and how machines without an observed future failure are represented.
- Explicitly distinguish observed failure times from right-censored observations.
- Compare against defensible baselines (training median, age/usage heuristic) on the same temporal holdout.
- Evaluate MAE/RMSE and error by machine type, plant, and remaining-life band.
- If censoring is material, evaluate a survival-analysis approach rather than forcing ordinary regression.
- Keep the current negative finding until a new method demonstrably beats the baseline on untouched data.

### 1C. Robust validation
- Add rolling-origin / expanding-window evaluation across multiple date cutoffs.
- Report mean and dispersion of PR-AUC, ROC-AUC, recall, precision, Brier score, and RUL errors.
- Add subgroup checks and class-prevalence reporting.
- Choose thresholds using validation data and explicit false-negative/false-positive cost assumptions, never the final test set.

Acceptance:
- No preprocessing, threshold selection, calibration, or model selection uses the final test partition.
- Repeated temporal evaluation is reproducible.
- Model card generated from actual run outputs.

## Phase 2 — Streaming sensor intelligence

- Add a provider-neutral telemetry ingestion interface with schema validation, timestamp normalization, machine identity validation, and idempotency keys.
- Implement a deterministic telemetry simulator for portfolio demonstrations; label it as simulated.
- Add a bounded event queue and consumer; begin with a lightweight local implementation, then optionally support Redis Streams behind configuration.
- Process incoming readings into rolling features and anomaly events.
- Expose health/readiness endpoints, event counts, consumer lag, rejected payload counts, and last-ingested timestamp.
- Add WebSocket or polling updates to the UI only after API and event processing tests are stable.

Acceptance:
- Duplicate events do not create duplicate readings or alerts.
- Invalid payloads are rejected with actionable errors.
- Events are traceable from ingestion to alert.
- Simulator can be disabled and real telemetry adapter can be configured without rewriting business logic.

## Phase 3 — Model and data observability

- Track feature distributions and missingness against a versioned reference dataset.
- Add drift checks (PSI and/or statistical tests) with minimum sample-size safeguards.
- Separate data drift from concept/performance drift; performance drift requires labelled outcomes.
- Record model version, training window, feature schema, metrics, and artifact checksum.
- Add monitoring reports and retraining recommendations; do not auto-retrain or replace a model without evaluation/approval.
- Add alert deduplication and severity thresholds.

Acceptance:
- Monitoring distinguishes drift signals from confirmed model degradation.
- No claim of performance drift without fresh labels.
- Model promotion requires passing evaluation gates.

## Phase 4 — Digital Twin / scenario simulator

- Build a transparent, deterministic what-if simulator over the existing synthetic machine state.
- Allow controlled changes to load, temperature, vibration, operating hours, and maintenance timing.
- Recompute derived features and show the resulting model score/risk and decision changes.
- Display assumptions, input ranges, and uncertainty; clearly label outputs as scenario estimates, not physical guarantees.
- Avoid presenting model extrapolations outside training ranges as reliable.

Acceptance:
- Same inputs and seed produce the same result.
- Scenario output is compared with baseline and includes assumptions.
- UI warns when inputs are outside the model's supported range.

## Phase 5 — Maintenance execution workflow

- Extend recommendations into a work-order state machine: proposed → approved → assigned → in progress → completed / cancelled.
- Add technician skills/availability, spare-parts inventory, maintenance windows, machine criticality, and budget constraints to scheduling.
- Use OR-Tools only if the constraints justify it; preserve a transparent baseline optimizer for comparison.
- Record decisions, overrides, reasons, and timestamps in an audit trail.
- Distinguish planned/simulated completion from real maintenance execution.

Acceptance:
- Invalid state transitions are rejected.
- Schedule respects all hard constraints.
- Every recommendation and override has traceable rationale.

## Phase 6 — Grounded maintenance-document assistant

- Support user-provided equipment manuals and maintenance SOPs.
- Extract text with page metadata, chunk by document structure, embed, and retrieve relevant passages.
- Answers must cite document name and page; abstain when retrieval is weak.
- Keep structured machine telemetry context separate from retrieved document evidence.
- Add prompt-injection tests, file-type/size limits, and secret/PII handling.
- Keep deterministic no-key mode available; live provider integration remains optional and requires user-supplied credentials.

Acceptance:
- Every document-grounded claim has a source citation.
- Unsupported questions produce an abstention.
- Tests cover malicious document instructions and retrieval failures.

## Phase 7 — BI and business decision layer

- Preserve existing CSV marts and semantic definitions.
- Add a reproducible Power BI build guide and validate all source columns/measures.
- If a PBIX is authored manually in Power BI Desktop, commit only if licensing/tooling permits and validate refresh.
- Add scenario comparisons for expected downtime exposure and maintenance cost using documented assumptions and sensitivity ranges.
- Avoid claiming realized savings from synthetic data.

Acceptance:
- KPI definitions reconcile to SQL outputs.
- DAX measures have documented grain and filter behaviour.
- Financial estimates are clearly marked illustrative.

## Phase 8 — Security, deployment, and reliability

- Add authentication and role-based access only with a supported identity provider; never use a hard-coded demo password as security.
- Enforce authorization server-side, not only by hiding UI controls.
- Add audit events for sensitive actions, secure configuration, request limits, and safe error responses.
- Verify Docker build and startup in CI.
- Add API smoke tests and database migration checks.
- Review Render storage/ephemeral filesystem behaviour before relying on local SQLite for persistence.
- Do not provision paid databases, queues, or external APIs without explicit approval.

Acceptance:
- CI runs tests, lint/type checks where configured, Docker build, and API smoke tests.
- Secrets are supplied through environment configuration and never committed.
- Deployment persistence and backup assumptions are documented.

## Recommended implementation order

1. Phase 0 baseline and regression checks.
2. Phase 1 ML validity (highest priority).
3. Phase 2 telemetry ingestion and event processing.
4. Phase 3 monitoring and model registry.
5. Phase 4 scenario simulator.
6. Phase 5 work-order lifecycle and constrained scheduling.
7. Phase 6 manual-grounded RAG.
8. Phase 7 BI and scenario economics.
9. Phase 8 security and deployment hardening.

## Portfolio claims policy

Allowed: "Built a synthetic-data industrial predictive-maintenance platform with time-aware ML evaluation, anomaly detection, explainability, optimisation, and simulated telemetry."

Not allowed unless independently demonstrated: "Reduced factory downtime by X%", "deployed in a real factory", "predicts failures accurately in production", or "saved INR X".

Every phase must include code, tests, documentation, and an evidence-based acceptance result before being marked complete.
