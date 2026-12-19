#!/bin/sh
set -eu
# Free-tier demo profile keeps memory and CPU usage bounded.
python scripts/run_pipeline.py
exec uvicorn src.api.main:app --host 0.0.0.0 --port "${PORT:-10000}"
