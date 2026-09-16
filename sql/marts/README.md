# Marts

This project's "marts" layer is the set of CSV/parquet outputs in `data/processed/reports/` and
`dashboard/exports/` (business_impact, maintenance_recommendations, machine_health_scores, etc.),
produced by the Python risk-engine modules rather than materialized SQL views, since they depend
on ML model output that SQL alone can't produce. Pure-SQL aggregate marts (e.g. a materialized
`mart_monthly_plant_kpis` view) would go here in a larger project — the analytical views in
`database/schema/postgres_schema.sql` (`vw_machine_context`, `vw_daily_machine_summary`) are a
starting point for that pattern.
