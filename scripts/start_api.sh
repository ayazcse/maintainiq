#!/usr/bin/env sh
# Render/API entrypoint. Generate synthetic artifacts on a fresh ephemeral
# instance, then start the API only after the pipeline has succeeded.
set -eu

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export LOKY_MAX_CPU_COUNT="${LOKY_MAX_CPU_COUNT:-1}"

if [ "${AUTO_RUN_PIPELINE:-true}" = "true" ]; then
  if ! python - <<'PY'
from config.settings import PATHS

required = [
    PATHS.reports / "business_impact.csv",
    PATHS.reports / "maintenance_recommendations.csv",
    PATHS.reports / "optimized_schedule.csv",
    PATHS.data_synthetic / "dim_machine.parquet",
    PATHS.data_synthetic / "fact_failures.parquet",
    PATHS.data_synthetic / "fact_maintenance.parquet",
    PATHS.data_processed / "anomalies_daily.parquet",
    PATHS.reports / "drift_report.json",
    PATHS.reports / "scenario_economics.csv",
    PATHS.models / "failure_model.pkl",
    PATHS.models / "rul_model.pkl",
]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    print("Generated artifacts missing:")
    print("\n".join(missing))
    raise SystemExit(1)
print("Existing pipeline artifacts found; skipping regeneration.")
PY
  then
    echo "No complete artifact set found; running the synthetic-data pipeline."
    python scripts/run_pipeline.py
  fi
fi

PORT="${PORT:-8000}"
exec uvicorn src.api.main:app --host 0.0.0.0 --port "$PORT" --workers 1
