-- ============================================================================
-- MaintainIQ — PostgreSQL schema (star schema: dimensions + fact tables)
-- ============================================================================
-- This is the canonical, production-target schema. The local demo pipeline
-- (src/ingestion/load_warehouse.py) runs the same logical model against
-- SQLite by default for zero-setup reproducibility; SQLite gets an
-- auto-generated equivalent schema (no SERIAL/native FK enforcement, but the
-- same tables, columns and grain). To run for real against PostgreSQL:
--   1. createdb maintainiq
--   2. psql -d maintainiq -f database/schema/postgres_schema.sql
--   3. set DB_ENGINE=postgres in .env, then re-run the ingestion script.
-- See docs/deployment.md.
-- ============================================================================

-- ---------------------------------------------------------------- DIMENSIONS

CREATE TABLE IF NOT EXISTS dim_plant (
    plant_id        VARCHAR(10)  PRIMARY KEY,
    plant_name      VARCHAR(100) NOT NULL,
    city            VARCHAR(80),
    state           VARCHAR(80),
    climate         VARCHAR(40)
);

CREATE TABLE IF NOT EXISTS dim_machine_type (
    machine_type_id             VARCHAR(40) PRIMARY KEY,
    machine_type_name           VARCHAR(80) NOT NULL,
    category                    VARCHAR(60),
    capacity_units_per_hour     INTEGER NOT NULL DEFAULT 0,
    maintenance_interval_days   INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_product (
    product_id      VARCHAR(20) PRIMARY KEY,
    product_name    VARCHAR(120) NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_failure_type (
    failure_type_id     VARCHAR(60) PRIMARY KEY,
    failure_type_name   VARCHAR(100) NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_maintenance_type (
    maintenance_type_id     VARCHAR(40) PRIMARY KEY,
    maintenance_type_name   VARCHAR(80) NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_date (
    date_id       INTEGER PRIMARY KEY,          -- YYYYMMDD
    date          DATE NOT NULL UNIQUE,
    year          SMALLINT NOT NULL,
    quarter       SMALLINT NOT NULL,
    month         SMALLINT NOT NULL,
    month_name    VARCHAR(12) NOT NULL,
    week          SMALLINT NOT NULL,
    day_of_week   SMALLINT NOT NULL,
    day_name      VARCHAR(12) NOT NULL,
    is_weekend    BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_machine (
    machine_id          VARCHAR(12) PRIMARY KEY,
    machine_type_id     VARCHAR(40) NOT NULL REFERENCES dim_machine_type(machine_type_id),
    plant_id            VARCHAR(10) NOT NULL REFERENCES dim_plant(plant_id),
    manufacturer        VARCHAR(60),
    model                VARCHAR(30),
    installation_date   DATE NOT NULL,
    criticality         VARCHAR(10) NOT NULL CHECK (criticality IN ('LOW','MEDIUM','HIGH','CRITICAL'))
);
CREATE INDEX IF NOT EXISTS idx_dim_machine_plant ON dim_machine(plant_id);
CREATE INDEX IF NOT EXISTS idx_dim_machine_type ON dim_machine(machine_type_id);

-- ---------------------------------------------------------------------- FACTS

CREATE TABLE IF NOT EXISTS fact_environmental (
    plant_id                VARCHAR(10) NOT NULL REFERENCES dim_plant(plant_id),
    date_id                 INTEGER NOT NULL REFERENCES dim_date(date_id),
    ambient_temperature_c   NUMERIC(6,2),
    humidity_pct            NUMERIC(6,2),
    external_conditions     VARCHAR(20),
    PRIMARY KEY (plant_id, date_id)
);

CREATE TABLE IF NOT EXISTS fact_sensor_readings (
    reading_id           BIGSERIAL PRIMARY KEY,
    machine_id           VARCHAR(12) NOT NULL REFERENCES dim_machine(machine_id),
    "timestamp"          TIMESTAMP NOT NULL,
    load_percent         NUMERIC(6,2),
    vibration_mm_s        NUMERIC(8,3),
    temperature_c         NUMERIC(8,3),
    pressure_bar          NUMERIC(8,3),
    rotational_speed_rpm  NUMERIC(10,3),
    acoustic_db            NUMERIC(8,3),
    power_kw               NUMERIC(8,3),
    humidity_pct           NUMERIC(6,2)
);
CREATE INDEX IF NOT EXISTS idx_sensor_machine_ts ON fact_sensor_readings(machine_id, "timestamp");
CREATE INDEX IF NOT EXISTS idx_sensor_ts ON fact_sensor_readings("timestamp");

CREATE TABLE IF NOT EXISTS fact_operations (
    machine_id         VARCHAR(12) NOT NULL REFERENCES dim_machine(machine_id),
    date_id            INTEGER NOT NULL REFERENCES dim_date(date_id),
    hours_run          NUMERIC(5,2) NOT NULL,
    avg_load_percent   NUMERIC(6,2) NOT NULL,
    uptime_flag        BOOLEAN NOT NULL,
    PRIMARY KEY (machine_id, date_id)
);
CREATE INDEX IF NOT EXISTS idx_ops_date ON fact_operations(date_id);

CREATE TABLE IF NOT EXISTS fact_production (
    production_id        BIGSERIAL PRIMARY KEY,
    machine_id            VARCHAR(12) NOT NULL REFERENCES dim_machine(machine_id),
    date_id               INTEGER NOT NULL REFERENCES dim_date(date_id),
    product_id            VARCHAR(20) NOT NULL REFERENCES dim_product(product_id),
    batch_id              VARCHAR(20) NOT NULL,
    units_produced        INTEGER NOT NULL CHECK (units_produced >= 0),
    defect_rate           NUMERIC(6,4) NOT NULL CHECK (defect_rate >= 0 AND defect_rate <= 1),
    utilization_percent   NUMERIC(6,2) NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_prod_machine_date ON fact_production(machine_id, date_id);
CREATE INDEX IF NOT EXISTS idx_prod_batch ON fact_production(batch_id);

CREATE TABLE IF NOT EXISTS fact_maintenance (
    maintenance_id       VARCHAR(15) PRIMARY KEY,
    machine_id            VARCHAR(12) NOT NULL REFERENCES dim_machine(machine_id),
    maintenance_type_id   VARCHAR(40) NOT NULL REFERENCES dim_maintenance_type(maintenance_type_id),
    "timestamp"           TIMESTAMP NOT NULL,
    technician             VARCHAR(20),
    parts_cost              NUMERIC(12,2) NOT NULL CHECK (parts_cost >= 0),
    labor_cost               NUMERIC(12,2) NOT NULL CHECK (labor_cost >= 0),
    duration_hours            NUMERIC(6,2) NOT NULL,
    reason                     TEXT,
    outcome                    VARCHAR(30),
    linked_failure_id          VARCHAR(15)
);
CREATE INDEX IF NOT EXISTS idx_maint_machine_ts ON fact_maintenance(machine_id, "timestamp");
CREATE INDEX IF NOT EXISTS idx_maint_type ON fact_maintenance(maintenance_type_id);

CREATE TABLE IF NOT EXISTS fact_failures (
    failure_id            VARCHAR(15) PRIMARY KEY,
    machine_id             VARCHAR(12) NOT NULL REFERENCES dim_machine(machine_id),
    failure_type_id         VARCHAR(60) NOT NULL REFERENCES dim_failure_type(failure_type_id),
    "timestamp"              TIMESTAMP NOT NULL,
    severity                  VARCHAR(10) NOT NULL CHECK (severity IN ('MINOR','MODERATE','MAJOR','CRITICAL')),
    downtime_hours             NUMERIC(6,2) NOT NULL CHECK (downtime_hours > 0),
    production_loss_units      INTEGER NOT NULL DEFAULT 0,
    maintenance_id              VARCHAR(15) REFERENCES fact_maintenance(maintenance_id),
    wear_at_failure               NUMERIC(6,4)
);
CREATE INDEX IF NOT EXISTS idx_fail_machine_ts ON fact_failures(machine_id, "timestamp");
CREATE INDEX IF NOT EXISTS idx_fail_type ON fact_failures(failure_type_id);

CREATE TABLE IF NOT EXISTS fact_work_orders (
    work_order_id         VARCHAR(15) PRIMARY KEY,
    machine_id              VARCHAR(12) NOT NULL REFERENCES dim_machine(machine_id),
    created_at                TIMESTAMP NOT NULL,
    priority                   VARCHAR(10) NOT NULL,
    status                      VARCHAR(10) NOT NULL CHECK (status IN ('OPEN','CLOSED')),
    assigned_technician           VARCHAR(20),
    maintenance_id                 VARCHAR(15) REFERENCES fact_maintenance(maintenance_id),
    description                     TEXT
);
CREATE INDEX IF NOT EXISTS idx_wo_machine ON fact_work_orders(machine_id);
CREATE INDEX IF NOT EXISTS idx_wo_status ON fact_work_orders(status);

-- ---------------------------------------------------------------- ANALYTICAL VIEWS

CREATE OR REPLACE VIEW vw_machine_context AS
SELECT
    m.machine_id, m.machine_type_id, mt.machine_type_name, mt.category,
    m.plant_id, p.plant_name, m.manufacturer, m.model,
    m.installation_date, m.criticality,
    mt.capacity_units_per_hour, mt.maintenance_interval_days
FROM dim_machine m
JOIN dim_machine_type mt ON mt.machine_type_id = m.machine_type_id
JOIN dim_plant p ON p.plant_id = m.plant_id;

CREATE OR REPLACE VIEW vw_daily_machine_summary AS
SELECT
    o.machine_id, o.date_id, o.hours_run, o.avg_load_percent, o.uptime_flag,
    s.avg_vibration, s.avg_temperature, s.avg_power
FROM fact_operations o
LEFT JOIN (
    SELECT machine_id,
           CAST(TO_CHAR("timestamp", 'YYYYMMDD') AS INTEGER) AS date_id,
           AVG(vibration_mm_s) AS avg_vibration,
           AVG(temperature_c) AS avg_temperature,
           AVG(power_kw) AS avg_power
    FROM fact_sensor_readings
    GROUP BY machine_id, CAST(TO_CHAR("timestamp", 'YYYYMMDD') AS INTEGER)
) s ON s.machine_id = o.machine_id AND s.date_id = o.date_id;
