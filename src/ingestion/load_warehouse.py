"""
Load the generated synthetic Parquet tables into the analytical warehouse
(SQLite by default, PostgreSQL if DB_ENGINE=postgres). Table order respects
foreign-key dependencies (dimensions first, then facts).

Usage:
    python -m src.ingestion.load_warehouse
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
from sqlalchemy import text

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import DB, PATHS  # noqa: E402
from src.utils.db import get_engine  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("ingestion.load_warehouse")

# Load order matters for FK integrity on PostgreSQL (SQLite is lenient but we
# keep the same order for consistency between environments).
LOAD_ORDER = [
    "dim_plant", "dim_machine_type", "dim_product", "dim_failure_type",
    "dim_maintenance_type", "dim_date", "dim_machine",
    "fact_environmental", "fact_sensor_readings", "fact_operations",
    "fact_production", "fact_maintenance", "fact_failures", "fact_work_orders",
]

# Chunked writes keep memory bounded for the larger fact tables.
CHUNK_SIZE = 20_000


def _create_sqlite_schema(engine) -> None:
    """SQLite gets a lightweight, type-loose equivalent schema (created by
    pandas.to_sql on first write) — no separate DDL file is needed since
    SQLite has no native SERIAL/FK enforcement benefit here. Primary-key /
    uniqueness rules are instead enforced upstream by the Data Quality Engine
    (src/validation/data_quality.py), matching how many real lakehouse
    pipelines validate before, not only at, the database layer.
    """
    return


def load_all() -> None:
    t0 = time.time()
    engine = get_engine()
    log.info("Loading warehouse | engine=%s | target=%s", DB.engine,
              DB.sqlalchemy_url.split("@")[-1] if "@" in DB.sqlalchemy_url else DB.sqlalchemy_url)

    if DB.engine == "sqlite":
        _create_sqlite_schema(engine)

    with engine.begin() as conn:
        if DB.engine == "postgres":
            # Truncate in FK-safe reverse order for a clean reload.
            for table in reversed(LOAD_ORDER):
                conn.execute(text(f"TRUNCATE TABLE {table} CASCADE"))
        else:
            for table in reversed(LOAD_ORDER):
                conn.execute(text(f"DELETE FROM {table}") if _table_exists(conn, table) else text("SELECT 1"))

    total_rows = 0
    for table in LOAD_ORDER:
        path = PATHS.data_synthetic / f"{table}.parquet"
        if not path.exists():
            log.warning("Missing %s — skipping (run data generation first).", path)
            continue
        df = pd.read_parquet(path)
        if_exists = "append" if DB.engine == "postgres" else "replace"
        df.to_sql(table, engine, if_exists=if_exists, index=False, chunksize=CHUNK_SIZE, method="multi")
        total_rows += len(df)
        log.info("Loaded %-24s %10s rows", table, f"{len(df):,}")

    log.info("Warehouse load complete: %s total rows in %.1fs", f"{total_rows:,}", time.time() - t0)

    if DB.engine == "sqlite":
        _create_sqlite_indexes(engine)


def _create_sqlite_indexes(engine) -> None:
    stmts = [
        "CREATE INDEX IF NOT EXISTS idx_sensor_machine_ts ON fact_sensor_readings(machine_id, timestamp)",
        "CREATE INDEX IF NOT EXISTS idx_sensor_ts ON fact_sensor_readings(timestamp)",
        "CREATE INDEX IF NOT EXISTS idx_ops_date ON fact_operations(date_id)",
        "CREATE INDEX IF NOT EXISTS idx_ops_machine ON fact_operations(machine_id)",
        "CREATE INDEX IF NOT EXISTS idx_prod_machine_date ON fact_production(machine_id, date_id)",
        "CREATE INDEX IF NOT EXISTS idx_maint_machine_ts ON fact_maintenance(machine_id, timestamp)",
        "CREATE INDEX IF NOT EXISTS idx_fail_machine_ts ON fact_failures(machine_id, timestamp)",
        "CREATE INDEX IF NOT EXISTS idx_wo_machine ON fact_work_orders(machine_id)",
        "CREATE INDEX IF NOT EXISTS idx_machine_plant ON dim_machine(plant_id)",
        "CREATE INDEX IF NOT EXISTS idx_machine_type ON dim_machine(machine_type_id)",
    ]
    with engine.begin() as conn:
        for s in stmts:
            conn.execute(text(s))
    log.info("Created %s SQLite indexes.", len(stmts))


def _table_exists(conn, table: str) -> bool:
    try:
        conn.execute(text(f"SELECT 1 FROM {table} LIMIT 1"))
        return True
    except Exception:
        return False


if __name__ == "__main__":
    load_all()
