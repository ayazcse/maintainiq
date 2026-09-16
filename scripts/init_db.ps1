# scripts/init_db.ps1 — load the generated data into the warehouse
# (SQLite by default; set DB_ENGINE=postgres in .env first if you want Postgres.
#  For Postgres, also run: psql -d maintainiq -f database\schema\postgres_schema.sql
#  before this script — see docs/deployment.md.)
$ErrorActionPreference = "Stop"

& .\venv\Scripts\Activate.ps1

Write-Host "Loading warehouse..." -ForegroundColor Cyan
python -m src.ingestion.load_warehouse

Write-Host "`nDatabase load complete." -ForegroundColor Green
