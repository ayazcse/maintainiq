#!/bin/sh
set -eu
# Each Render service has its own filesystem, so build its local analytics artifacts.
python scripts/run_pipeline.py
exec streamlit run app/Home.py --server.port "${PORT:-10000}" --server.address 0.0.0.0
