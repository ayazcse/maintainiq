# Staging

No separate staging SQL layer is used — `src/ingestion/load_warehouse.py` loads directly from
the generated Parquet files into warehouse tables that already match the target schema (the
"staging" transformation — cleaning, typing, deduplication — happens in
`src/data_generation/engine.py` and `src/validation/data_quality.py` before load). In a project
ingesting from messier real-world sources, this folder would hold `stg_*` SQL models
(dbt-style) that clean raw loaded tables before they reach the warehouse proper.
