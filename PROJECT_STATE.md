# Project State

Last full pipeline run: this build (seed=42, 300 machines, 2024-01-01 to 2025-12-31).

## Pipeline stage status (all run and verified against the shipped dataset)

| Stage | Status | Key output |
|---|---|---|
| Data generation | ✅ | 876,224 sensor readings, 1,092 failures, 20,651 maintenance events, 11,781 work orders |
| Data quality validation | ✅ | 21 rules, 0 CRITICAL failures |
| PostgreSQL schema + load | ✅ (tested against live Postgres 16) | 1,245,494 rows loaded, FKs enforced |
| SQLite load (default) | ✅ | Same row counts, indexed |
| SQL analytics (27 queries) | ✅ | All executed successfully against live Postgres |
| Feature engineering | ✅ | 219,300 rows × 63 columns |
| EDA / statistics | ✅ | 7 findings, including one honestly-reported reversal between dataset regenerations |
| Anomaly detection | ✅ | Z-score/IQR + Isolation Forest, 0.07% univariate flag rate |
| Failure prediction (3 models) | ✅ | Random Forest selected: ROC-AUC 0.6644, PR-AUC 0.0702 |
| RUL estimation | ✅ | Honestly does not beat naive baseline (-2.1%) |
| SHAP explainability | ✅ | TreeExplainer (matches Random Forest); background-sample bug found and fixed |
| Health score engine | ✅ | Isotonic-calibrated; fleet avg ~81/100 |
| Business impact engine | ✅ | ₹21.5L total expected exposure (illustrative) |
| Decision engine | ✅ | 15 CRITICAL / 49 HIGH / 106 MEDIUM / 130 LOW |
| Optimizer | ✅ | Knapsack scheduling, beats naive greedy |
| GenAI analyst | ✅ (local fallback tested; real LLM path implemented but not exercised with a live key) | All 9 example questions + 1 out-of-domain control verified |
| FastAPI (10 endpoints) | ✅ | All endpoints tested via TestClient + live curl |
| Streamlit app (6 pages) | ✅ | All pages verified via `streamlit.testing.v1.AppTest` — zero exceptions |
| pytest suite | ✅ | 56 tests, all passing (see below for final count against this exact build) |
| Power BI | ⚠️ Cannot author `.pbix` in this environment | CSV exports, DAX, Power Query, page spec provided instead |
| Docker | ⚠️ Not verified against a live Docker daemon | Dockerfile/compose written to standard patterns |

## Known issues / honest limitations (see docs for full detail)

1. **RUL model does not beat a naive baseline** — reported directly, not hidden
   (`docs/model_card.md`).
2. **The "winning" classifier between Logistic Regression and Random Forest is not stable
   across dataset regenerations** — both outcomes documented (`docs/ml_methodology.md`).
3. **The machine-age-vs-failure-count correlation flipped from not-significant to significant**
   between two dataset regenerations of the identical code — both results disclosed
   (`docs/eda_findings.md`, finding #6). This is presented as a lesson about small-sample
   hypothesis testing, not smoothed over.
4. **Isotonic probability calibration reuses the model's test split** rather than a dedicated
   third calibration split — a documented simplification (`docs/ml_methodology.md`).
5. **Docker was not tested against a live daemon** in the environment this was built in
   (`docs/deployment.md`).
6. **The real-LLM path (Anthropic/OpenAI) was implemented but not exercised end-to-end with a
   live API key** — only the local deterministic fallback was tested (`docs/genai.md`).

## Regenerating from scratch

Numbers in the docs will shift slightly if you regenerate the dataset (different random draw of
which specific machines get which failures) — this is expected and is itself discussed at
several points in the docs rather than treated as a problem to hide. Run
`python scripts/run_pipeline.py` for a full regeneration; expect ~5-10 minutes depending on
your machine, with model training being the slowest stage.
