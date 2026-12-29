# Power BI Command Center — Recreation Guide

**Power BI Desktop is proprietary and cannot be authored programmatically in this environment,
so no `.pbix` file is included or faked.** What's provided instead, so recreating the dashboard
is copy-paste work rather than guesswork:

- Clean, curated CSV exports: [`dashboard/exports/`](../dashboard/exports/) (star schema
  dimensions + the key analytical marts — failures, business impact, recommendations, optimized
  schedule, health scores, data quality report)
- DAX measures, ready to paste: [`dashboard/dax/measures.dax`](../dashboard/dax/measures.dax)
- Power Query M load steps: [`dashboard/powerquery/load_steps.pq`](../dashboard/powerquery/load_steps.pq)
- This page: exact page-by-page visual mapping

The full-grain sensor/operations/production/maintenance/work-order fact tables are **not**
duplicated as CSV (they'd add ~35MB+ of redundant data to a portfolio ZIP) — instead, connect
Power BI directly to the PostgreSQL or SQLite warehouse for those (see Option B in
`load_steps.pq` and `docs/deployment.md`), which is also the more realistic BI-developer pattern
for tables at this grain.

## Step-by-step

1. **Import data.** Get Data > Folder > `dashboard/exports/`. Apply the Power Query steps in
   `load_steps.pq` per table (promote headers, set types). Mark `dim_date` as a Date Table.
2. **Build relationships** (Model view) per the list at the bottom of `load_steps.pq`.
3. **Paste the DAX measures** from `measures.dax` into a new measures table.
4. **Build the 7 pages** below.

## Page 1 — Executive Operations Command Center
**KPI cards:** `[OEE % (approx)]`, `[Availability %]`, `[MTBF (days)]`, `[MTTR (hours)]`,
`[Total Downtime Hours]`, `[Total Maintenance Cost]`, `[Machines At Risk]`,
`[Total Expected Financial Exposure]`.
**Visuals:** line chart of failures by month (risk trend) — `fact_failures[timestamp]` (month) ×
`[Failure Count]`; clustered bar of `[Total Downtime Hours]` by `dim_plant[plant_name]`; donut of
machine count by `maintenance_recommendations[health_band]`; bar of `[Total Maintenance Cost]`
by month; table of top 10 `maintenance_recommendations` sorted by `composite_urgency_score` desc.

## Page 2 — Machine Health
Table/matrix: `machine_health_scores` (or `maintenance_recommendations`) with health_score,
failure_probability, machine_type_id, plant_id, criticality — conditionally formatted (color
scale) on `health_score`. Drill-through page: select a machine to filter a card set showing
health score, failure probability, and (if sensor data connected via Option B) sensor trend
line charts.

## Page 3 — Predictive Maintenance
Histogram of `failure_probability` (from `maintenance_recommendations`), colored by `priority`.
Table of highest-risk machines. Card set showing model performance
(`failure_model_card.json` values, entered as a small manual table or DAX measures against a
static import of that JSON's `models_compared` array) — PR-AUC, ROC-AUC, precision, recall per
model. RUL distribution (if `days_to_next_failure` imported from `features_daily.parquet` via
Option B).

## Page 4 — Failure Analysis
Pareto chart: `failure_type_id` × count, with a cumulative % line (Power BI's native Pareto
visual, or a combo chart with a running-total measure). Bar of failure count by severity. Bar of
`downtime_hours` and `production_loss_units` by `machine_type_id`. Line chart of failure count
by month, colored by severity.

## Page 5 — Maintenance Intelligence
Donut: `[Preventive Maintenance %]` vs `[Corrective Maintenance %]`. Cards: `[MTBF (days)]`,
`[MTTR (hours)]`, `[Total Maintenance Cost]`, `[Emergency to Preventive Cost Ratio]`. Table of
`optimized_schedule` filtered to `optimized_schedule_today = TRUE`. Bar of maintenance backlog —
`fact_work_orders` filtered `status = "OPEN"`, by `priority` (requires Option B import of
fact_work_orders, or a small manual backlog-by-priority summary table).

## Page 6 — Plant Performance
Bar/column combo: `[Availability %]` and `[OEE % (approx)]` by `dim_plant[plant_name]`. Bar of
`[Total Downtime Hours]` and `[Total Maintenance Cost]` by plant. Bar of `[Failure Rate (per
machine)]` by plant, matching the SQL ranking in `docs/sql_analytics.md` query 19.

## Page 7 — AI Decision Center
Table of `maintenance_recommendations` filtered to `priority = "CRITICAL"`: machine_id, risk
(failure_probability), action, expected_failure_impact_inr. Pair this page with a screenshot or
embedded note referencing the live AI Analyst in the Streamlit app (`app/pages/5_AI_Analyst.py`)
or `POST /ask` — Power BI itself doesn't call the GenAI analyst live, but this page mirrors its
"Critical Machine Snapshot" section using the same underlying `maintenance_recommendations.csv`.

## Notes on realism

Every visual above is driven by columns that exist in the actual CSV exports or database — this
guide does not reference any field that isn't genuinely present. If a number looks off after
import, re-run `python -m src.recommendations.decision_engine` and
`python -m src.optimization.scheduler` to regenerate the underlying reports, then refresh in
Power BI (Home > Refresh).


## MaintainIQ 2.0 scenario economics export

The pipeline also creates `data/processed/reports/scenario_economics.csv`. It reports per-machine
expected exposure without intervention, preventive intervention cost, break-even assumed
effectiveness, and net expected value at hypothetical 25%, 50%, and 75% effectiveness levels.
These are sensitivity scenarios over synthetic model estimates, not observed savings. Import
this CSV as a separate scenario table; do not aggregate it as realized financial performance.
