# Seed data

No static seed data is needed — the full dataset is generated programmatically by
`src/data_generation/generate_data.py` and loaded via `src/ingestion/load_warehouse.py`. This
folder is kept as a placeholder for the conventional project layout; if you add real reference
data that shouldn't be regenerated (e.g. a fixed list of real plant addresses), it would go here.
