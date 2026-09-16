"""
Feature engineering: raw facts -> a single daily (machine_id, date) feature
table ready for EDA, anomaly detection, and ML.

LEAKAGE DISCIPLINE (see docs/ml_methodology.md for the full writeup):
  - Every rolling/aggregate feature at row (machine, day=t) uses ONLY sensor,
    operations, production and maintenance data with timestamp <= end of day t.
  - The label `failure_within_7d` looks FORWARD from day t to (t, t+7] — this
    is the prediction target, never a feature.
  - `days_since_last_maintenance` / `n_failures_to_date` are cumulative as-of
    day t (computed via merge_asof / expanding, not full-history joins).

Usage:
    python -m src.feature_engineering.build_features
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import FAILURE_HORIZON_DAYS, PATHS  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("feature_engineering.build_features")

SENSOR_COLS = ["vibration_mm_s", "temperature_c", "pressure_bar",
               "rotational_speed_rpm", "acoustic_db", "power_kw"]


def _load(name: str) -> pd.DataFrame:
    return pd.read_parquet(PATHS.data_synthetic / f"{name}.parquet")


def _daily_sensor_agg(sensors: pd.DataFrame) -> pd.DataFrame:
    sensors = sensors.copy()
    sensors["date"] = sensors["timestamp"].dt.date
    agg_funcs = {c: ["mean", "std", "max"] for c in SENSOR_COLS if c in sensors.columns}
    daily = sensors.groupby(["machine_id", "date"]).agg(agg_funcs)
    daily.columns = ["_".join(c) for c in daily.columns]
    daily = daily.reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    return daily


def _add_rolling_features(daily: pd.DataFrame) -> pd.DataFrame:
    daily = daily.sort_values(["machine_id", "date"]).reset_index(drop=True)
    out_parts = []
    mean_cols = [c for c in daily.columns if c.endswith("_mean")]
    for mid, g in daily.groupby("machine_id", sort=False):
        g = g.set_index("date")
        for col in mean_cols:
            g[f"{col}_roll3d"] = g[col].rolling("3D", min_periods=1).mean()
            g[f"{col}_roll7d"] = g[col].rolling("7D", min_periods=1).mean()
            g[f"{col}_roll21d"] = g[col].rolling("21D", min_periods=2).mean()
            # drift signal: short-term trend minus long-term baseline (the
            # single strongest engineered predictor of wear-driven failure)
            g[f"{col}_drift_3v21"] = g[f"{col}_roll3d"] - g[f"{col}_roll21d"]
        g = g.reset_index()
        g["machine_id"] = mid
        out_parts.append(g)
    return pd.concat(out_parts, ignore_index=True)


def _maintenance_features(dates_grid: pd.DataFrame, maint: pd.DataFrame, fail: pd.DataFrame) -> pd.DataFrame:
    maint = maint.copy()
    maint["date"] = pd.to_datetime(maint["timestamp"]).dt.normalize()
    fail = fail.copy()
    fail["date"] = pd.to_datetime(fail["timestamp"]).dt.normalize()

    results = []
    for mid, g in dates_grid.groupby("machine_id", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        m_events = maint[maint.machine_id == mid].sort_values("date")
        f_events = fail[fail.machine_id == mid].sort_values("date")

        # days since last maintenance (any type) / last preventive, as-of each date
        last_maint_date = pd.Series(pd.NaT, index=g.index, dtype="datetime64[ns]")
        last_prev_date = pd.Series(pd.NaT, index=g.index, dtype="datetime64[ns]")
        n_maint_30d = np.zeros(len(g))
        n_maint_90d = np.zeros(len(g))
        n_failures_to_date = np.zeros(len(g))

        m_dates = m_events["date"].values
        m_is_prev = (m_events["maintenance_type_id"] == "PREVENTIVE").values
        f_dates = f_events["date"].values

        for i, d in enumerate(g["date"].values):
            past_m = m_dates[m_dates <= d]
            if len(past_m):
                last_maint_date.iloc[i] = past_m.max()
            past_prev = m_dates[(m_dates <= d) & m_is_prev[: len(m_dates)]] if m_is_prev.any() else np.array([])
            prev_mask = (m_dates <= d) & m_is_prev
            if prev_mask.any():
                last_prev_date.iloc[i] = m_dates[prev_mask].max()
            n_maint_30d[i] = ((m_dates <= d) & (m_dates > d - np.timedelta64(30, "D"))).sum()
            n_maint_90d[i] = ((m_dates <= d) & (m_dates > d - np.timedelta64(90, "D"))).sum()
            n_failures_to_date[i] = (f_dates <= d).sum()

        g["days_since_last_maintenance"] = (g["date"] - last_maint_date).dt.days
        g["days_since_last_preventive"] = (g["date"] - last_prev_date).dt.days
        g["n_maintenance_last_30d"] = n_maint_30d
        g["n_maintenance_last_90d"] = n_maint_90d
        g["n_failures_to_date"] = n_failures_to_date
        results.append(g)

    out = pd.concat(results, ignore_index=True)
    # Machines with no maintenance yet: use a large placeholder (censored, not missing-at-random)
    out["days_since_last_maintenance"] = out["days_since_last_maintenance"].fillna(9999)
    out["days_since_last_preventive"] = out["days_since_last_preventive"].fillna(9999)
    return out


def _add_label(daily: pd.DataFrame, fail: pd.DataFrame) -> pd.DataFrame:
    """failure_within_7d = 1 if this machine has a failure with
    date in (t, t + FAILURE_HORIZON_DAYS] — strictly AFTER day t, so the
    label never includes same-day information that could leak into features
    computed as-of end of day t."""
    fail = fail.copy()
    fail["fail_date"] = pd.to_datetime(fail["timestamp"]).dt.normalize()
    daily = daily.sort_values(["machine_id", "date"]).reset_index(drop=True)

    labels = np.zeros(len(daily), dtype=int)
    days_to_next_failure = np.full(len(daily), np.nan)

    for mid, g in daily.groupby("machine_id", sort=False):
        f_dates = np.sort(fail.loc[fail.machine_id == mid, "fail_date"].values)
        idx = g.index.values
        dates = g["date"].values
        for pos, d in zip(idx, dates):
            future = f_dates[f_dates > d]
            if len(future):
                gap_days = (future[0] - d) / np.timedelta64(1, "D")
                days_to_next_failure[pos] = gap_days
                if gap_days <= FAILURE_HORIZON_DAYS:
                    labels[pos] = 1

    daily["failure_within_7d"] = labels
    daily["days_to_next_failure"] = days_to_next_failure
    return daily


def build() -> pd.DataFrame:
    log.info("Loading raw fact/dim tables for feature engineering...")
    sensors = _load("fact_sensor_readings")
    ops = _load("fact_operations")
    maint = _load("fact_maintenance")
    fail = _load("fact_failures")
    prod = _load("fact_production")
    machines = _load("dim_machine")

    log.info("Aggregating sensors to daily grain...")
    daily_sensor = _daily_sensor_agg(sensors)

    ops = ops.copy()
    ops["date"] = pd.to_datetime(ops["date_id"].astype(str), format="%Y%m%d")

    log.info("Building the daily (machine, date) grid from fact_operations...")
    grid = ops[["machine_id", "date", "hours_run", "avg_load_percent", "uptime_flag"]].copy()

    log.info("Joining daily sensor aggregates...")
    grid = grid.merge(daily_sensor, on=["machine_id", "date"], how="left")

    log.info("Computing rolling sensor-drift features (this is the slowest step)...")
    grid = _add_rolling_features(grid)

    log.info("Joining daily production aggregates (defect rate, utilization)...")
    prod_daily = prod.copy()
    prod_daily["date"] = pd.to_datetime(prod_daily["date_id"].astype(str), format="%Y%m%d")
    prod_agg = prod_daily.groupby(["machine_id", "date"]).agg(
        units_produced=("units_produced", "sum"),
        defect_rate=("defect_rate", "mean"),
    ).reset_index()
    grid = grid.merge(prod_agg, on=["machine_id", "date"], how="left")

    log.info("Computing maintenance recency / frequency features (as-of each day)...")
    grid = _maintenance_features(grid[["machine_id", "date"]], maint, fail).merge(
        grid, on=["machine_id", "date"], how="left"
    )

    log.info("Joining machine metadata (type, plant, criticality, age)...")
    machines = machines.copy()
    machines["installation_date"] = pd.to_datetime(machines["installation_date"])
    grid = grid.merge(machines, on="machine_id", how="left")
    grid["machine_age_days"] = (grid["date"] - grid["installation_date"]).dt.days

    log.info("Computing forward-looking labels (failure_within_7d, days_to_next_failure)...")
    grid = _add_label(grid, fail)

    grid = grid.sort_values(["machine_id", "date"]).reset_index(drop=True)
    log.info("Feature table built: %s rows x %s columns", *grid.shape)
    return grid


def main() -> None:
    PATHS.ensure()
    df = build()
    out_path = PATHS.data_processed / "features_daily.parquet"
    df.to_parquet(out_path, index=False)
    print(f"\nFeature table: {df.shape[0]:,} rows x {df.shape[1]} columns -> {out_path}")
    print(f"Positive label rate (failure_within_7d): {df['failure_within_7d'].mean():.4f}")
    print(df.dtypes)


if __name__ == "__main__":
    main()
