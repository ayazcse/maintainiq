# scripts/run_pipeline.ps1 — full pipeline, thin wrapper around the Python orchestrator
$ErrorActionPreference = "Stop"

& .\venv\Scripts\Activate.ps1

python scripts\run_pipeline.py
