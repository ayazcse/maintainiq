"""
MaintainIQ synthetic data simulator.

Design principle (documented in full at docs/data_generation.md):
Every machine carries a hidden, continuous "wear" state in [0, ~1.2] that:
  - increases with operating load, elapsed time, and machine age
  - drives sensor drift (vibration/temperature/acoustic rise, pressure/speed
    fall — direction and magnitude are machine-type specific, see domain.py)
  - drives failure hazard through a logistic function: failure probability
    rises sharply once wear crosses a machine-type threshold
  - is partially reset by maintenance (fully by an EMERGENCY overhaul-grade
    repair, partially by PREVENTIVE service, not at all by a pure
    inspection that finds nothing wrong)

This creates the correlated, temporally coherent behaviour real predictive
maintenance data has: vibration/temperature climbing for days before a
bearing failure, defect rates climbing with wear, emergency repairs costing
more than preventive ones, etc. Nothing here is literal random noise.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import SIM  # noqa: E402
from src.data_generation import domain as D  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("data_generation.simulate")


@dataclass
class MachineState:
    machine_id: str
    machine_type: str
    plant_id: str
    criticality: str
    install_date: pd.Timestamp
    wear: float
    down_until: pd.Timestamp | None = None
    last_maintenance: pd.Timestamp | None = None
    next_preventive_due: pd.Timestamp | None = None
    frailty: float = 1.0          # per-machine heterogeneity multiplier on hazard
    load_bias: float = 1.0        # per-machine heterogeneity on typical load


def _rng(seed_offset: int = 0) -> np.random.Generator:
    return np.random.default_rng(SIM.random_seed + seed_offset)


def build_dim_plant() -> pd.DataFrame:
    return pd.DataFrame(D.PLANTS)


def build_dim_machine_type() -> pd.DataFrame:
    rows = []
    for name, cfg in D.MACHINE_TYPES.items():
        rows.append({
            "machine_type_id": name,
            "machine_type_name": name.replace("_", " "),
            "category": cfg["category"],
            "capacity_units_per_hour": cfg["capacity_units_per_hour"],
            "maintenance_interval_days": cfg["maintenance_interval_days"],
        })
    return pd.DataFrame(rows)


def build_dim_product() -> pd.DataFrame:
    return pd.DataFrame(D.PRODUCTS)


def build_dim_failure_type() -> pd.DataFrame:
    seen = {}
    for cfg in D.MACHINE_TYPES.values():
        for name, _ in cfg["failure_modes"]:
            seen.setdefault(name, name.replace("_", " "))
    return pd.DataFrame([{"failure_type_id": k, "failure_type_name": v} for k, v in seen.items()])


def build_dim_maintenance_type() -> pd.DataFrame:
    return pd.DataFrame([{"maintenance_type_id": t, "maintenance_type_name": t.replace("_", " ").title()}
                          for t in D.MAINTENANCE_TYPES])


def build_dim_date(start: str, end: str) -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D")
    df = pd.DataFrame({"date": dates})
    df["date_id"] = df["date"].dt.strftime("%Y%m%d").astype(int)
    df["year"] = df["date"].dt.year
    df["quarter"] = df["date"].dt.quarter
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.month_name()
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_name"] = df["date"].dt.day_name()
    df["is_weekend"] = df["day_of_week"].isin([5, 6])
    return df[["date_id", "date", "year", "quarter", "month", "month_name",
               "week", "day_of_week", "day_name", "is_weekend"]]


def build_dim_machine() -> pd.DataFrame:
    rng = _rng(1)
    n = SIM.n_machines
    plant_ids = [p["plant_id"] for p in D.PLANTS]
    type_names = list(D.MACHINE_TYPES.keys())

    sim_start = pd.Timestamp(SIM.start_date)
    rows = []
    for i in range(n):
        machine_id = f"M-{i+1:04d}"
        mtype = rng.choice(type_names)
        plant = rng.choice(plant_ids)
        criticality = rng.choice(D.CRITICALITY_LEVELS, p=D.CRITICALITY_WEIGHTS)
        # Install dates: some machines are veterans (up to ~9y old), some brand new,
        # skewed so the fleet has a realistic age distribution (not uniform).
        age_days = int(rng.gamma(shape=2.2, scale=520))  # median ~ 3 years, long tail
        age_days = min(age_days, 3650)
        install_date = sim_start - pd.Timedelta(days=age_days)
        manufacturer = rng.choice(D.MANUFACTURERS)
        model = f"{mtype[:3].upper()}-{rng.integers(100, 999)}"
        rows.append({
            "machine_id": machine_id,
            "machine_type_id": mtype,
            "plant_id": plant,
            "manufacturer": manufacturer,
            "model": model,
            "installation_date": install_date.date(),
            "criticality": criticality,
        })
    return pd.DataFrame(rows)


def build_dim_environmental_daily(dim_date: pd.DataFrame) -> pd.DataFrame:
    rng = _rng(2)
    rows = []
    n_days = len(dim_date)
    day_of_year = dim_date["date"].dt.dayofyear.values
    for plant in D.PLANTS:
        params = D.CLIMATE_PARAMS[plant["climate"]]
        seasonal = params["seasonal_amp"] * np.sin(2 * np.pi * (day_of_year - 60) / 365.25)
        temp = params["temp_mean"] + seasonal + rng.normal(0, params["temp_std"], n_days)
        hum = np.clip(params["hum_mean"] + rng.normal(0, params["hum_std"], n_days)
                       - 0.4 * seasonal, 15, 98)
        conditions = np.where(hum > (params["hum_mean"] + 15), "Humid",
                       np.where(temp > (params["temp_mean"] + params["seasonal_amp"]), "Hot", "Normal"))
        for j in range(n_days):
            rows.append({
                "plant_id": plant["plant_id"],
                "date_id": int(dim_date["date_id"].iloc[j]),
                "ambient_temperature_c": round(float(temp[j]), 2),
                "humidity_pct": round(float(hum[j]), 2),
                "external_conditions": conditions[j],
            })
    return pd.DataFrame(rows)
