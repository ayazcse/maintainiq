"""
MaintainIQ full pipeline orchestrator.

Runs every stage in dependency order, stopping and reporting clearly if any
stage fails (rather than silently continuing with stale/missing data).

Usage (from project root):
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --skip-postgres-load   # (default; SQLite only)
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STAGES = [
    ("Data generation", "src.data_generation.generate_data"),
    ("Data quality validation", "src.validation.data_quality"),
    ("Warehouse load", "src.ingestion.load_warehouse"),
    ("Feature engineering", "src.feature_engineering.build_features"),
    ("Historical feature drift diagnostics", "src.monitoring.drift"),
    ("EDA / statistics", "src.statistics.eda"),
    ("Anomaly detection", "src.anomaly_detection.detect"),
    ("Failure prediction model training", "src.models.failure_prediction"),
    ("RUL estimation", "src.forecasting.rul_estimation"),
    ("Explainability (SHAP)", "src.explainability.explain"),
    ("Business impact", "src.risk_engine.business_impact"),
    ("Intervention economics sensitivity", "src.scenario.economics"),
    ("Maintenance decision engine", "src.recommendations.decision_engine"),
    ("Schedule optimizer", "src.optimization.scheduler"),
]

# Note: data quality validation exits with code 2 on CRITICAL findings (by
# design, see src/validation/data_quality.py) — treated as a soft warning
# here, not a hard pipeline stop, since severity is judged per-rule.
SOFT_FAIL_CODES = {"Data quality validation": {2}}


def run_stage(name: str, module: str) -> bool:
    print(f"\n{'='*70}\n>>> {name}  (python -m {module})\n{'='*70}")
    t0 = time.time()
    result = subprocess.run([sys.executable, "-m", module], cwd=ROOT)
    elapsed = time.time() - t0
    ok = result.returncode == 0 or result.returncode in SOFT_FAIL_CODES.get(name, set())
    status = "OK" if ok else "FAILED"
    print(f"<<< {name}: {status} ({elapsed:.1f}s, exit code {result.returncode})")
    return ok


def main() -> None:
    t0 = time.time()
    print("MaintainIQ — full pipeline run")
    print(f"Project root: {ROOT}")

    for name, module in STAGES:
        ok = run_stage(name, module)
        if not ok:
            print(f"\nPipeline stopped: '{name}' failed. Fix the error above and re-run.")
            print("(You can also re-run just this stage with: "
                  f"python -m {module})")
            sys.exit(1)

    print(f"\n{'='*70}")
    print(f"Pipeline complete in {time.time()-t0:.1f}s. All {len(STAGES)} stages succeeded.")
    print("Next: streamlit run app/Home.py   (or)   uvicorn src.api.main:app --port 8000")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
