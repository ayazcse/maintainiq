# Deployment Guide

## Windows 11 + PowerShell (primary supported path)

**Prerequisites:** Python 3.13.x (3.12 also works — this project was built and tested on 3.12),
Git (optional, for pushing to GitHub).

```powershell
# 1. Extract the ZIP and open PowerShell in the MaintainIQ folder
cd MaintainIQ

# 2. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1
# If PowerShell blocks script execution:
#   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# 3. Install dependencies
pip install -r requirements.txt --break-system-packages
# (--break-system-packages is a no-op / harmless on a venv; included since some
#  Windows Python installs are "externally managed" similarly to recent Linux distros)

# 4. Configure environment
copy .env.example .env
# Edit .env if you want to change machine count, date range, or point at PostgreSQL.
# Defaults (DB_ENGINE=sqlite, no LLM key) work out of the box.

# 5. Run the full pipeline (~5-8 minutes on a typical laptop)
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
| `pip install` fails on a package needing a C compiler (rare on 3.13) | Install the latest pip (`python -m pip install --upgrade pip`) — recent wheels cover Windows/3.13 for every package in `requirements.txt` except optionally `psycopg2-binary` |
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

pip install psycopg2-binary --break-system-packages
python -m src.ingestion.load_warehouse
```

Everything downstream (feature engineering, models, app, API) reads from
`data/processed/*.parquet` / `data/synthetic/*.parquet` directly and does not require the
warehouse to be loaded at all for the ML/app pipeline to work — the warehouse (SQLite or
Postgres) exists specifically to support the SQL analytics layer
(`sql/analytics/business_queries.sql`) and any BI tool (Power BI, DBeaver, psql) you want to
point at it directly.

## Docker

`Dockerfile` and `docker-compose.yml` are provided (application container + PostgreSQL
container) for anyone who wants a containerized setup. **These were written but not verified
against a running Docker daemon in the environment this project was built in** (no Docker
service available there) — they follow standard patterns (multi-stage not needed given the
pure-Python stack; `depends_on` + healthcheck for Postgres readiness) but you should treat them
as a documented starting point to validate on your machine, not as independently tested the way
the SQLite/PostgreSQL-native path above was.

```powershell
docker compose up --build
```

## Model monitoring (what exists, and what a production system would add)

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

None of this is implemented as a running service in this repo — it's called out here explicitly
as a known gap rather than implied to exist.

## Reproducibility checklist

1. `git clone` / extract ZIP
2. `python -m venv venv && .\venv\Scripts\Activate.ps1`
3. `pip install -r requirements.txt --break-system-packages`
4. `copy .env.example .env`
5. `python -m src.data_generation.generate_data`
6. `python -m src.validation.data_quality`
7. `python -m src.ingestion.load_warehouse`
8. `python -m src.feature_engineering.build_features`
9. `python -m src.statistics.eda`
10. `python -m src.anomaly_detection.detect`
11. `python -m src.models.failure_prediction`
12. `python -m src.forecasting.rul_estimation`
13. `python -m src.explainability.explain`
14. `python -m src.risk_engine.health_score`
15. `python -m src.risk_engine.business_impact`
16. `python -m src.recommendations.decision_engine`
17. `python -m src.optimization.scheduler`
18. `streamlit run app\Home.py`

Steps 5-17 are exactly what `scripts\run_pipeline.py` runs in order — use the individual
commands only if you want to inspect or re-run one stage.
