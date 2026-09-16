# scripts/generate_data.ps1 — generate the synthetic dataset and validate it
$ErrorActionPreference = "Stop"

& .\venv\Scripts\Activate.ps1

Write-Host "Generating synthetic dataset..." -ForegroundColor Cyan
python -m src.data_generation.generate_data

Write-Host "`nRunning data quality validation..." -ForegroundColor Cyan
python -m src.validation.data_quality

Write-Host "`nData generation complete." -ForegroundColor Green
