# scripts/setup.ps1 — one-time environment setup
$ErrorActionPreference = "Stop"

Write-Host "MaintainIQ setup starting..." -ForegroundColor Cyan

if (-not (Test-Path "venv")) {
    Write-Host "Creating virtual environment..."
    python -m venv venv
}

Write-Host "Activating virtual environment..."
& .\venv\Scripts\Activate.ps1

Write-Host "Upgrading pip..."
python -m pip install --upgrade pip

Write-Host "Installing dependencies from requirements.txt..."
pip install -r requirements.txt --break-system-packages

if (-not (Test-Path ".env")) {
    Write-Host "Creating .env from .env.example..."
    Copy-Item ".env.example" ".env"
} else {
    Write-Host ".env already exists, leaving it as-is."
}

Write-Host "`nSetup complete." -ForegroundColor Green
Write-Host "Next: .\scripts\generate_data.ps1   (or)   python scripts\run_pipeline.py"
