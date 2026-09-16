# scripts/start_app.ps1 — launch the Streamlit app (and optionally the API)
$ErrorActionPreference = "Stop"

& .\venv\Scripts\Activate.ps1

Write-Host "Starting MaintainIQ Streamlit app on http://localhost:8501 ..." -ForegroundColor Cyan
Write-Host "(Run 'uvicorn src.api.main:app --port 8000' in a separate terminal for the API.)"
streamlit run app\Home.py
