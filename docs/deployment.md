# Deployment Guide

## Windows 11 + PowerShell (primary supported path)

**Prerequisites:** Python 3.12 (the version used by GitHub Actions), Git (optional). Python 3.13 compatibility is not part of the CI verification matrix.

```powershell
# 1. Extract the ZIP and open PowerShell in the MaintainIQ folder
cd MaintainIQ

# 2. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1
# If PowerShell blocks script execution:
#   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
copy .env.example .env
# Edit .env if you want to change machine count, date range, or point at PostgreSQL.
# Defaults (DB_ENGINE=sqlite, no LLM key) work out of the box.

# 5. Run the full pipeline (runtime depends on CPU, machine count, and model stages)
python scripts\run_pipeline.py

# 6. Launch the app
streamlit run app\Home.py
# API (separate terminal, optional):
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

### Common Windows issues

| Symptom | Fix |
|---|---|
| `cannot be loaded because running scripts is disabled` | `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`, then re-activate the venv |
| `pip install` fails on a package needing a C compiler | Upgrade pip and use the Python 3.12 CI target; Python 3.13 is not part of the verified dependency matrix |
| `psycopg2-binary` has no wheel for your Python version | You only need it if using `DB_ENGINE=postgres`; the default `DB_ENGINE=sqlite` needs no database driver at all — leave it uninstalled and skip that line in requirements.txt |
| Streamlit opens but pages show "Pipeline outputs not found" | Run `python scripts\run_pipeline.py` first — the app never runs the pipeline itself |
| Port 8501/8000 already in use | `streamlit run app\Home.py --server.port 8502`, or find/stop the other process |

## PostgreSQL setup (optional — SQLite is the zero-setup default)

**This project's schema was built and tested against a real PostgreSQL 16 instance** (installed,
schema applied, full 1.24M-row dataset loaded with foreign keys enforced, and analytical queries
run against it — see `docs/sql_analytics.md`). To use Postgres instead of the SQLite default:

```powershell
# Install PostgreSQL for Windows from https://www.postgresql.org/download/windows/
# Then, using psql or pgAdmin:
createdb maintainiq
psql -d maintainiq -f database\schema\postgres_schema.sql

# Edit .env:
#   DB_ENGINE=postgres
#   POSTGRES_HOST=localhost
#   POSTGRES_PORT=5432
#   POSTGRES_DB=maintainiq
#   POSTGRES_USER=<your user>
#   POSTGRES_PASSWORD=<your password>

pip install -r requirements-postgres.txt
python -m src.ingestion.load_warehouse
```

Everything downstream (feature engineering, models, app, API) reads from
`data/processed/*.parquet` / `data/synthetic/*.parquet` directly and does not require the
warehouse to be loaded at all for the ML/app pipeline to work — the warehouse (SQLite or
Postgres) exists specifically to support the SQL analytics layer
(`sql/analytics/business_queries.sql`) and any BI tool (Power BI, DBeaver, psql) you want to
point at it directly.

## Docker

`Dockerfile` and `docker-compose.yml` are provided for containerized use. A successful live
Docker build and container startup have not yet been independently verified, so this is not
described as production-certified.

The Render Blueprint points to `scripts/start_api.sh`. On a fresh ephemeral instance the
script checks for required generated artifacts, runs `scripts/run_pipeline.py` when
`AUTO_RUN_PIPELINE=true` and artifacts are missing, then starts Uvicorn on the platform `PORT`.
The API `/ready` endpoint is the Render readiness probe. Configure `TELEMETRY_INGEST_TOKEN`, `TELEMETRY_ADMIN_TOKEN`, `MAINTAINIQ_ADMIN_TOKEN`, and
`MAINTAINIQ_ANALYST_TOKEN` as Render secrets before enabling telemetry, work-order/document
writes, or the analyst endpoint. The pipeline may be resource-intensive on a free
instance; validate memory and startup time before relying on it. The SQLite telemetry queue,
work-order register, and manual index are ephemeral unless a persistent disk is mounted.


```powershell
docker compose up --build
```

## Model monitoring (future work)

This project trains models once against a fixed historical window and evaluates on a
time-based holdout — appropriate for a portfolio demonstration, but a production deployment
would add:
- Scheduled re-scoring with drift checks (e.g., population stability index on the feature
  distributions between training and current scoring data)
- Tracking prediction distribution over time (is the model suddenly flagging 40% of the fleet as
  high-risk instead of the historical ~5%? — that's a signal something upstream changed)
- Missing-feature monitoring (a sensor going offline should degrade gracefully, not silently
  zero-fill forever)
- Threshold re-calibration on a schedule, not a one-time fit (see `docs/ml_methodology.md`,
  "What I would change in production")

The historical PSI/KS and missingness report is generated by the pipeline and exposed at `/monitoring/drift`. Scheduled live drift monitoring, prediction-distribution monitoring, labelled-outcome performance monitoring, and automatic recalibration are not implemented as running services yet. The telemetry queue is a separate ingestion demonstration, not a substitute for model monitoring.

## Reproducibility checklist

1. `git clone` / extract ZIP
2. `python -m venv venv && .\venv\Scripts\Activate.ps1`
3. `pip install -r requirements.txt`
4. `copy .env.example .env`
5. `python -m src.data_generation.generate_data`
6. `python -m src.validation.data_quality`
7. `python -m src.ingestion.load_warehouse`
8. `python -m src.feature_engineering.build_features`
9. `python -m src.monitoring.drift`
10. `python -m src.statistics.eda`
11. `python -m src.anomaly_detection.detect`
12. `python -m src.models.failure_prediction`
13. `python -m src.forecasting.rul_estimation`
14. `python -m src.explainability.explain`
15. `python -m src.risk_engine.business_impact`
16. `python -m src.scenario.economics`
17. `python -m src.recommendations.decision_engine`
18. `python -m src.optimization.scheduler`
19. `streamlit run app\Home.py`

Steps 5-18 are exactly what `scripts\run_pipeline.py` runs in order — use the individual
commands only if you want to inspect or re-run one stage.
