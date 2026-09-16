# Portfolio Website Content

## Project title
MaintainIQ — AI-Powered Predictive Maintenance & Industrial Operations Intelligence Platform

## Tagline
From raw sensor data to a maintenance decision — with the receipts.

## Problem
Manufacturers running large equipment fleets lose money to unplanned downtime, emergency
repairs, and reactive (calendar-based rather than risk-based) maintenance. For a fictional
4-plant, 300-machine manufacturer (Nova Manufacturing Group), I built a system to answer: which
machines are likely to fail, when, why, what will it cost, and what should be done about it —
end to end, from raw telemetry to a recommended action.

## Solution
A full pipeline: a physically-motivated synthetic data simulator → a data quality engine → a
PostgreSQL-tested star-schema warehouse → 27 SQL analytics queries → leakage-safe ML feature
engineering → dual anomaly detection → a compared-and-evaluated failure prediction model with
SHAP explainability → a transparent 0-100 health score → a financial impact model → a rule-based
maintenance decision engine with capacity-constrained optimization → a grounded GenAI analyst →
a Streamlit app, FastAPI, and Power BI dashboard.

## Architecture
```
Raw simulation -> Data quality -> Warehouse (Postgres/SQLite) -> SQL analytics
     -> Feature engineering -> EDA/statistics -> Anomaly detection
     -> Failure prediction + RUL -> Explainability (SHAP) -> Health score
     -> Business impact -> Decision engine + Optimizer -> GenAI analyst
     -> API + Streamlit app + Power BI
```
(Full diagram: `docs/architecture.md` in the repo.)

## Features
- 300-machine, 4-plant synthetic industrial dataset with correlated wear/sensor/failure dynamics
  (876K+ sensor readings, 1,000+ failures, 20,000+ maintenance events)
- 21-rule automated data quality engine
- PostgreSQL schema genuinely installed, applied, and loaded (1.24M rows, FK-enforced) — not
  just written
- 27 SQL analytics queries (CTEs, window functions, rolling aggregates), all executed against
  live PostgreSQL
- Leakage-safe ML pipeline: 3 models compared under a time-aware split, business-driven
  threshold selection, isotonic probability calibration
- Dual anomaly detection (rolling z-score/IQR + Isolation Forest)
- SHAP explainability (global + per-machine)
- Transparent 0-100 health score and rule-based maintenance decision engine
- Knapsack-based capacity-constrained maintenance scheduler
- GenAI analyst: grounded Q&A with a free local fallback mode and optional real-LLM routing,
  explicit "insufficient evidence" handling for out-of-domain questions
- FastAPI (10 endpoints) + Streamlit app (6 pages) + Power BI exports/DAX/page spec
- 56 passing pytest tests covering data generation, validation, features, models, risk engine,
  GenAI analyst, and API

## Technology
Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, SQL (PostgreSQL/SQLite), SQLAlchemy,
FastAPI, Streamlit, Plotly, Power BI/DAX/Power Query, pytest, Docker.

## ML approach
7-day binary failure classification (Logistic Regression / Random Forest / XGBoost compared,
time-aware split, ROC-AUC 0.664 selected model), Remaining Useful Life regression (XGBoost,
honestly reported as not beating a naive baseline), SHAP explainability, isotonic probability
calibration, dual anomaly detection. Full methodology and leakage-prevention writeup:
`docs/ml_methodology.md`.

## AI layer
A retrieval-then-generate GenAI analyst: question routing to structured context built only from
pre-computed analytics (never raw data, never invented), then a real LLM call
(Anthropic/OpenAI, if configured) or a deterministic zero-cost local template — both constrained
to the same six-section FINDING/EVIDENCE/RISK/BUSINESS IMPACT/RECOMMENDED ACTION/LIMITATIONS
format and the same "insufficient evidence" fallback for anything outside the data. Full
writeup: `docs/genai.md`.

## Business impact (of the system's design, not a real company)
Translates ML risk into financial terms using a documented cost model; a rule-based decision
engine converts risk + criticality + financial exposure into a prioritized, auditable
maintenance queue; a knapsack optimizer improves capacity-constrained scheduling by roughly 4%
over naive prioritization in the reference run.

## What I'd highlight in a demo
1. The AI Analyst answering "Why is machine M-0026 high risk?" with real SHAP-derived evidence
2. The Predictive Maintenance page showing the honestly-reported model comparison table
3. The maintenance priority queue and the "why" behind each recommendation
4. The data quality report catching a genuine 5-sigma outlier
5. The documented bugs I found and fixed (SHAP background, probability calibration) — process,
   not just output

## Screenshots to capture
See `docs/screenshots_plan.md` for the exact list and what each one should show.

## Links
- GitHub: [repo link]
- Live demo (if deployed): [link]
- Full documentation index: see the repo's README
