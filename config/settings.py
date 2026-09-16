"""
MaintainIQ — central configuration.

Every module reads configuration from here rather than hardcoding paths,
seeds, or connection strings. Values are sourced from environment variables
(loaded from `.env` via python-dotenv) with sane defaults so the project
runs out of the box on a clean machine.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Resolve project root regardless of current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env(key: str, default: str) -> str:
    val = os.getenv(key)
    return val if val not in (None, "") else default


def _env_int(key: str, default: int) -> int:
    try:
        return int(_env(key, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Paths:
    root: Path = PROJECT_ROOT
    data_raw: Path = PROJECT_ROOT / "data" / "raw"
    data_processed: Path = PROJECT_ROOT / "data" / "processed"
    data_synthetic: Path = PROJECT_ROOT / "data" / "synthetic"
    models: Path = PROJECT_ROOT / "data" / "processed" / "models"
    reports: Path = PROJECT_ROOT / "data" / "processed" / "reports"
    dashboard_exports: Path = PROJECT_ROOT / "dashboard" / "exports"
    sql_analytics: Path = PROJECT_ROOT / "sql" / "analytics"

    def ensure(self) -> None:
        for p in (
            self.data_raw, self.data_processed, self.data_synthetic,
            self.models, self.reports, self.dashboard_exports,
        ):
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DBConfig:
    engine: str = _env("DB_ENGINE", "sqlite")
    sqlite_path: Path = PROJECT_ROOT / _env("SQLITE_PATH", "data/processed/maintainiq.db")
    pg_host: str = _env("POSTGRES_HOST", "localhost")
    pg_port: str = _env("POSTGRES_PORT", "5432")
    pg_db: str = _env("POSTGRES_DB", "maintainiq")
    pg_user: str = _env("POSTGRES_USER", "maintainiq_user")
    pg_password: str = _env("POSTGRES_PASSWORD", "changeme")

    @property
    def sqlalchemy_url(self) -> str:
        if self.engine == "postgres":
            return (
                f"postgresql+psycopg2://{self.pg_user}:{self.pg_password}"
                f"@{self.pg_host}:{self.pg_port}/{self.pg_db}"
            )
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{self.sqlite_path}"


@dataclass(frozen=True)
class SimConfig:
    random_seed: int = _env_int("RANDOM_SEED", 42)
    n_machines: int = _env_int("N_MACHINES", 300)
    n_plants: int = _env_int("N_PLANTS", 4)
    start_date: str = _env("SIM_START_DATE", "2024-01-01")
    end_date: str = _env("SIM_END_DATE", "2025-12-31")
    sensor_interval_hours: int = _env_int("SENSOR_INTERVAL_HOURS", 6)


@dataclass(frozen=True)
class LLMConfig:
    provider: str = _env("LLM_PROVIDER", "")
    api_key: str = _env("LLM_API_KEY", "")
    model: str = _env("LLM_MODEL", "claude-sonnet-4-6")

    @property
    def fallback_mode(self) -> bool:
        return not (self.provider and self.api_key)


@dataclass(frozen=True)
class APIConfig:
    host: str = _env("API_HOST", "127.0.0.1")
    port: int = _env_int("API_PORT", 8000)


PATHS = Paths()
DB = DBConfig()
SIM = SimConfig()
LLM = LLMConfig()
API = APIConfig()
LOG_LEVEL = _env("LOG_LEVEL", "INFO")

# Prediction horizon for the "failure within N days" classification target.
FAILURE_HORIZON_DAYS = 7

# Machine health score band thresholds (0-100 scale).
HEALTH_BANDS = (
    (85, 100, "Healthy"),
    (65, 85, "Watch"),
    (40, 65, "At Risk"),
    (0, 40, "Critical"),
)

# Simple business cost assumptions (INR), documented in docs/business_logic.md.
# These are illustrative planning assumptions, not observed real-world costs.
COST_ASSUMPTIONS = {
    "downtime_cost_per_hour_by_criticality": {"LOW": 4000, "MEDIUM": 9000, "HIGH": 18000, "CRITICAL": 32000},
    "emergency_maintenance_multiplier": 2.6,   # corrective/emergency vs preventive cost multiplier
    "preventive_inspection_cost": 6500,
    "avg_production_loss_value_per_unit": 180,
}
