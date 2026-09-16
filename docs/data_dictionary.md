# Data Dictionary

All tables live in `data/synthetic/*.parquet` (generated) and are loaded into the warehouse by
`src/ingestion/load_warehouse.py`. Row counts below are from the reference generation run
(seed=42, 300 machines, 2024-01-01 to 2025-12-31).

## Dimensions

### `dim_plant` (4 rows)
| Column | Type | Description |
|---|---|---|
| plant_id | varchar(10) PK | e.g. `P01` |
| plant_name | varchar | e.g. "Plant A - Pune" |
| city, state | varchar | Location |
| climate | varchar | Drives environmental simulation (`moderate`, `hot_humid`, `dry_variable`, `humid_cool`) |

### `dim_machine_type` (6 rows)
| Column | Type | Description |
|---|---|---|
| machine_type_id | varchar PK | e.g. `CNC_Machine` |
| machine_type_name, category | varchar | Display name / category |
| capacity_units_per_hour | int | Rated output (0 for non-production utility machines) |
| maintenance_interval_days | int | Manufacturer-nominal preventive interval (before simulation scaling) |

### `dim_product` (6 rows) — product_id, product_name
### `dim_failure_type` (15 rows) — failure_type_id, failure_type_name (e.g. `Bearing_Failure`)
### `dim_maintenance_type` (5 rows) — `PREVENTIVE`, `PREDICTIVE_INSPECTION`, `CORRECTIVE`, `EMERGENCY`, `OVERHAUL`
### `dim_date` (731 rows) — standard calendar dimension (year/quarter/month/week/day_of_week/is_weekend)

### `dim_machine` (300 rows)
| Column | Type | Description |
|---|---|---|
| machine_id | varchar(12) PK | `M-0001` .. `M-0300` |
| machine_type_id | FK → dim_machine_type | |
| plant_id | FK → dim_plant | |
| manufacturer, model | varchar | |
| installation_date | date | Gamma-distributed age (median ~3y, long tail to 10y) |
| criticality | varchar | `LOW` / `MEDIUM` / `HIGH` / `CRITICAL` (weights 20/35/30/15%) |

## Facts

### `fact_environmental` (2,924 rows — plant × day)
plant_id, date_id, ambient_temperature_c, humidity_pct, external_conditions.
Seasonal sinusoid + noise, parameterized per plant's climate profile.

### `fact_sensor_readings` (876,224 rows)
machine_id, timestamp, load_percent, vibration_mm_s, temperature_c, pressure_bar,
rotational_speed_rpm, acoustic_db, power_kw, humidity_pct.
Grain: one row per machine per 6-hour interval while the machine is operating (no rows during
downtime). Each sensor = machine-type baseline + load effect + wear effect + ambient effect + noise.

### `fact_operations` (219,300 rows — machine × day)
machine_id, date_id, hours_run, avg_load_percent, uptime_flag. Always present, even on down days
(hours_run=0, uptime_flag=False).

### `fact_production` (112,455 rows)
machine_id, date_id, product_id, batch_id, units_produced, defect_rate, utilization_percent.
Only for production-capable machine types (CNC, Hydraulic Press, Conveyor). batch_id groups
2-6 consecutive operating days.

### `fact_maintenance` (20,651 rows)
maintenance_id (PK), machine_id, maintenance_type_id, timestamp, technician, parts_cost,
labor_cost, duration_hours, reason, outcome (`COMPLETED`/`NO_ACTION`/`MINOR_ADJUSTMENT`/
`INCOMPLETE_REPAIR`), linked_failure_id (nullable — populated for corrective/emergency events).

### `fact_failures` (1,092 rows)
failure_id (PK), machine_id, failure_type_id, timestamp, severity (`MINOR`/`MODERATE`/`MAJOR`/
`CRITICAL`), downtime_hours, production_loss_units, maintenance_id (FK — the repair event),
wear_at_failure (the simulator's internal wear state at time of failure — useful for validating
the simulation, not a real-world sensor).

### `fact_work_orders` (11,781 rows)
work_order_id (PK), machine_id, created_at, priority, status (`OPEN`/`CLOSED`),
assigned_technician, maintenance_id (nullable — null for still-open backlog items),
description.

## Derived analytical tables

### `data/processed/features_daily.parquet` (219,300 rows × 63 columns)
One row per (machine_id, date). Built by `src/feature_engineering/build_features.py`. Key
column families:
- `{sensor}_mean/_std/_max` — daily aggregate of each sensor
- `{sensor}_mean_roll3d/_roll7d/_roll21d` — rolling means at 3 windows
- `{sensor}_mean_drift_3v21` — short-term minus long-term rolling mean (the primary wear-drift signal)
- `days_since_last_maintenance`, `days_since_last_preventive`, `n_maintenance_last_30d/90d`,
  `n_failures_to_date` — maintenance recency/frequency, computed as-of each day (no future leakage)
- `machine_age_days`, `machine_type_id`, `plant_id`, `criticality` — metadata
- `failure_within_7d` (label, forward-looking), `days_to_next_failure` (RUL label — **excluded**
  from classifier features; see `docs/ml_methodology.md`)

### `data/processed/anomalies_daily.parquet`
Per (machine, date): univariate z-score/IQR flags per sensor, `multivariate_anomaly_score`
(Isolation Forest, 0-100), `severity`, `contributing_signals`.

### `data/processed/reports/*` (consumed by the app, API, and GenAI analyst)
`machine_health_scores.csv`, `business_impact.csv`, `maintenance_recommendations.csv`,
`optimized_schedule.csv`, `failure_model_card.json`, `rul_model_card.json`,
`shap_global_importance.csv`, `eda_findings.json`, `data_quality_report.csv`.
