# scripts/train_models.ps1 — feature engineering + model training + explainability
$ErrorActionPreference = "Stop"

& .\venv\Scripts\Activate.ps1

Write-Host "Building features..." -ForegroundColor Cyan
python -m src.feature_engineering.build_features

Write-Host "`nRunning EDA / statistics..." -ForegroundColor Cyan
python -m src.statistics.eda

Write-Host "`nRunning anomaly detection..." -ForegroundColor Cyan
python -m src.anomaly_detection.detect

Write-Host "`nTraining failure prediction models..." -ForegroundColor Cyan
python -m src.models.failure_prediction

Write-Host "`nTraining RUL model..." -ForegroundColor Cyan
python -m src.forecasting.rul_estimation

Write-Host "`nComputing SHAP explainability..." -ForegroundColor Cyan
python -m src.explainability.explain

Write-Host "`nModel training complete." -ForegroundColor Green
