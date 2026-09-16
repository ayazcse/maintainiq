# Architecture

## Business scenario

**Nova Manufacturing Group** operates four plants:

| Plant | Location | Climate profile (drives environmental simulation) |
|---|---|---|
| Plant A | Pune, Maharashtra | Moderate |
| Plant B | Chennai, Tamil Nadu | Hot & humid |
| Plant C | Ludhiana, Punjab | Dry, variable |
| Plant D | Pantnagar, Uttarakhand | Humid, cool |

Across the four plants, 300 machines of six types (CNC machines, hydraulic presses,
compressors, industrial pumps, conveyor systems, industrial motors) run continuously,
generating sensor telemetry, production output, and maintenance events over a 2-year window
(2024-01-01 to 2025-12-31). The business problem: unplanned downtime, emergency maintenance,
and production loss are expensive and hard to plan around. MaintainIQ exists to shift the
organization from reactive/calendar-based maintenance toward a risk-prioritized, evidence-based
maintenance program.

## Pipeline (end to end)

```
RAW SIMULATION (src/data_generation)
   │  wear-state simulation → sensor readings, operations, production,
   │  maintenance, failures, work orders, environmental data
   ▼
DATA QUALITY (src/validation)
   │  21 rules: duplicates, FK integrity, physical bounds, cost sanity, ...
   ▼
WAREHOUSE (database/schema, src/ingestion)
   │  star schema, loaded into SQLite (default) or PostgreSQL (tested live)
   ▼
SQL ANALYTICS (sql/analytics)
   │  27 business queries — MTBF, MTTR, availability, Pareto, cohorts, ...
   ▼
FEATURE ENGINEERING (src/feature_engineering)
   │  daily (machine, date) grain; rolling 3/7/21-day sensor drift features;
   │  leakage-safe forward-looking label (failure_within_7d)
   ▼
EDA / STATISTICS (src/statistics)
   │  hypothesis tests, confidence intervals, SPC control limits
   ▼
ANOMALY DETECTION (src/anomaly_detection)
   │  rolling z-score/IQR (univariate) + Isolation Forest (multivariate)
   ▼
FAILURE PREDICTION (src/models)                 RUL ESTIMATION (src/forecasting)
   │  LogReg / RandomForest / XGBoost,              │  XGBoost regression on
   │  time-aware split, calibrated probability       │  days_to_next_failure (censored)
   ▼                                                 ▼
EXPLAINABILITY (src/explainability)  ──────────────────┘
   │  SHAP: global importance + per-machine local explanation
   ▼
RISK ENGINE (src/risk_engine)
   │  0-100 health score (transparent weighted formula) + root cause narrative
   ▼
BUSINESS IMPACT (src/risk_engine/business_impact.py)
   │  risk → ₹ expected failure cost, potential avoided loss
   ▼
DECISION ENGINE (src/recommendations)  +  OPTIMIZER (src/optimization)
   │  rule-based priority queue                knapsack capacity allocation
   ▼
GENAI ANALYST (src/llm)
   │  question routing → structured context (grounded) → LLM or local template
   ▼
API (src/api)  +  APP (app/)  +  POWER BI (dashboard/)
```

## Why this shape

- **Two parallel "risk" outputs (health score + business impact) instead of one.** A 0-100
  health score is what an engineer wants; a ₹ figure is what a plant manager wants. Both are
  derived from the same underlying model output, not two independent models — this mirrors how
  real BI/analytics teams serve different audiences from one source of truth.
- **A rule-based decision engine sits on top of the ML model, not instead of it.** The failure
  classifier produces a probability; a small, auditable IF/THEN table converts that (plus
  criticality and financial exposure) into an action. This keeps the "why did the system tell me
  to do X" answer inspectable by a non-data-scientist, which matters a great deal in a
  maintenance/ops context where trust in automation is earned slowly.
- **SQL analytics and the Python ML feature store are two separate paths from the same warehouse,**
  not one built from the other. This is a deliberate, common real-world pattern: BI/reporting
  stays in SQL for auditability and speed, while ML feature engineering happens in pandas for
  flexibility (rolling windows, leakage control). See `docs/ml_methodology.md`.
- **The GenAI layer never touches raw data or calls a model at answer time** — it only reads
  already-computed reports (`data/processed/reports/*`). This bounds the "surface area" for
  hallucination to formatting, not fact invention (see `docs/genai.md`).

## Data flow at a glance

| Stage | Reads from | Writes to |
|---|---|---|
| Data generation | (simulation parameters) | `data/synthetic/*.parquet` |
| Validation | `data/synthetic/*.parquet` | `data/processed/reports/data_quality_report.csv` |
| Warehouse load | `data/synthetic/*.parquet` | SQLite/Postgres |
| SQL analytics | SQLite/Postgres | (ad hoc / notebook) |
| Feature engineering | `data/synthetic/*.parquet` | `data/processed/features_daily.parquet` |
| EDA | `data/synthetic/*.parquet` | `data/processed/reports/eda_findings.json` |
| Anomaly detection | `features_daily.parquet` | `data/processed/anomalies_daily.parquet` |
| Failure prediction | `features_daily.parquet` | `data/processed/models/failure_model.pkl`, `failure_model_card.json` |
| RUL | `features_daily.parquet` | `data/processed/models/rul_model.pkl`, `rul_model_card.json` |
| Explainability | model + `features_daily.parquet` | `shap_global_importance.csv` |
| Health score | model + anomalies + features | (computed on demand; `machine_health_scores.csv`) |
| Business impact | health score + `fact_failures` | `business_impact.csv` |
| Decision engine | business impact | `maintenance_recommendations.csv` |
| Optimizer | recommendations | `optimized_schedule.csv` |
| GenAI / API / App | all `reports/*` + parquet | (served live) |
