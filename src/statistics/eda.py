"""
EDA & Statistical Analysis.

Produces a JSON findings file where every number is computed directly from
the generated dataset — nothing here is invented. Each finding follows
Finding -> Evidence -> Business Meaning (used verbatim in docs/eda_findings.md).

Usage:
    python -m src.statistics.eda
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("statistics.eda")


def _load(name: str) -> pd.DataFrame:
    return pd.read_parquet(PATHS.data_synthetic / f"{name}.parquet")


def sensor_correlation_matrix(sensors: pd.DataFrame) -> dict:
    cols = ["vibration_mm_s", "temperature_c", "pressure_bar", "rotational_speed_rpm",
            "acoustic_db", "power_kw", "load_percent"]
    cols = [c for c in cols if c in sensors.columns]
    corr = sensors[cols].corr(method="pearson").round(3)
    return corr.to_dict()


def failure_rate_by_machine_type(machines: pd.DataFrame, failures: pd.DataFrame) -> pd.DataFrame:
    f = failures.merge(machines[["machine_id", "machine_type_id"]], on="machine_id", how="left")
    counts = f.groupby("machine_type_id").size().rename("n_failures")
    machine_counts = machines.groupby("machine_type_id").size().rename("n_machines")
    out = pd.concat([counts, machine_counts], axis=1).fillna(0)
    out["failures_per_machine"] = out["n_failures"] / out["n_machines"]
    return out.sort_values("failures_per_machine", ascending=False)


def chi_square_plant_failure_independence(machines: pd.DataFrame, failures: pd.DataFrame) -> dict:
    """Are failures independent of plant, or does plant matter? Chi-square test
    of independence on a (plant x has-high-failure-count) contingency table."""
    f = failures.merge(machines[["machine_id", "plant_id"]], on="machine_id", how="left")
    counts_per_machine = f.groupby("machine_id").size()
    machines2 = machines.copy()
    machines2["n_failures"] = machines2["machine_id"].map(counts_per_machine).fillna(0)
    median_failures = machines2["n_failures"].median()
    machines2["high_failure"] = machines2["n_failures"] > median_failures
    table = pd.crosstab(machines2["plant_id"], machines2["high_failure"])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    return {"chi2": round(float(chi2), 3), "p_value": round(float(p), 5), "dof": int(dof),
            "significant_at_0.05": bool(p < 0.05)}


def ttest_critical_vs_other_downtime(machines: pd.DataFrame, failures: pd.DataFrame) -> dict:
    f = failures.merge(machines[["machine_id", "criticality"]], on="machine_id", how="left")
    crit = f.loc[f.criticality == "CRITICAL", "downtime_hours"]
    other = f.loc[f.criticality != "CRITICAL", "downtime_hours"]
    t, p = stats.ttest_ind(crit, other, equal_var=False)
    return {
        "critical_mean_downtime_hours": round(float(crit.mean()), 2),
        "other_mean_downtime_hours": round(float(other.mean()), 2),
        "t_statistic": round(float(t), 3), "p_value": round(float(p), 5),
        "significant_at_0.05": bool(p < 0.05),
    }


def confidence_interval_mttr(failures: pd.DataFrame, confidence: float = 0.95) -> dict:
    x = failures["downtime_hours"].dropna()
    mean = x.mean()
    sem = stats.sem(x)
    ci = stats.t.interval(confidence, len(x) - 1, loc=mean, scale=sem)
    return {"mean_downtime_hours": round(float(mean), 2),
            "ci_lower": round(float(ci[0]), 2), "ci_upper": round(float(ci[1]), 2),
            "confidence": confidence, "n": int(len(x))}


def spc_control_limits(sensors: pd.DataFrame, sensor_col: str = "vibration_mm_s") -> dict:
    """Classic Statistical Process Control: center line +/- 3 sigma on a
    per-machine-type basis, then count how many readings fall outside control
    limits fleet-wide (a proxy for 'how often is a machine running outside
    its normal operating envelope')."""
    out = {}
    total_oob = 0
    total_n = 0
    for mtype, g in sensors.groupby("machine_type_id"):
        s = g[sensor_col].dropna()
        if s.empty:
            continue
        mu, sd = s.mean(), s.std()
        ucl, lcl = mu + 3 * sd, mu - 3 * sd
        oob = ((s > ucl) | (s < lcl)).sum()
        out[mtype] = {"center": round(float(mu), 3), "ucl": round(float(ucl), 3),
                       "lcl": round(float(lcl), 3), "out_of_control_pct": round(100 * oob / len(s), 4)}
        total_oob += oob
        total_n += len(s)
    out["_fleet_overall_out_of_control_pct"] = round(100 * total_oob / total_n, 4) if total_n else 0.0
    return out


def machine_age_vs_failures_correlation(machines: pd.DataFrame, failures: pd.DataFrame) -> dict:
    counts = failures.groupby("machine_id").size().rename("n_failures")
    m = machines.copy()
    m["installation_date"] = pd.to_datetime(m["installation_date"])
    m["age_days"] = (pd.Timestamp("2025-12-31") - m["installation_date"]).dt.days
    m = m.merge(counts, on="machine_id", how="left")
    m["n_failures"] = m["n_failures"].fillna(0)
    r, p = stats.pearsonr(m["age_days"], m["n_failures"])
    return {"pearson_r": round(float(r), 4), "p_value": round(float(p), 5),
            "significant_at_0.05": bool(p < 0.05)}


def preventive_vs_emergency_cost_ttest(maint: pd.DataFrame) -> dict:
    maint = maint.copy()
    maint["total_cost"] = maint["parts_cost"] + maint["labor_cost"]
    prev = maint.loc[maint.maintenance_type_id == "PREVENTIVE", "total_cost"]
    emer = maint.loc[maint.maintenance_type_id == "EMERGENCY", "total_cost"]
    t, p = stats.ttest_ind(emer, prev, equal_var=False)
    return {
        "preventive_mean_cost": round(float(prev.mean()), 0),
        "emergency_mean_cost": round(float(emer.mean()), 0),
        "cost_ratio_emergency_to_preventive": round(float(emer.mean() / prev.mean()), 2),
        "t_statistic": round(float(t), 3), "p_value": round(float(p), 6),
        "significant_at_0.05": bool(p < 0.05),
    }


def main() -> None:
    log.info("Loading data for EDA...")
    sensors = _load("fact_sensor_readings")
    machines = _load("dim_machine")
    failures = _load("fact_failures")
    maint = _load("fact_maintenance")

    sensors_with_type = sensors.merge(machines[["machine_id", "machine_type_id"]], on="machine_id", how="left")

    log.info("Computing findings...")
    findings = {
        "sensor_correlation_matrix": sensor_correlation_matrix(sensors),
        "failure_rate_by_machine_type": failure_rate_by_machine_type(machines, failures).round(3).to_dict(orient="index"),
        "chi_square_plant_vs_failure_rate": chi_square_plant_failure_independence(machines, failures),
        "ttest_critical_vs_other_downtime": ttest_critical_vs_other_downtime(machines, failures),
        "confidence_interval_mttr_95pct": confidence_interval_mttr(failures),
        "spc_control_limits_vibration": spc_control_limits(sensors_with_type, "vibration_mm_s"),
        "machine_age_vs_failures_correlation": machine_age_vs_failures_correlation(machines, failures),
        "preventive_vs_emergency_cost_ttest": preventive_vs_emergency_cost_ttest(maint),
    }

    PATHS.reports.mkdir(parents=True, exist_ok=True)
    out_path = PATHS.reports / "eda_findings.json"
    with open(out_path, "w") as fh:
        json.dump(findings, fh, indent=2, default=str)

    print(f"\nEDA findings written to {out_path}\n")
    print(json.dumps(findings, indent=2, default=str))


if __name__ == "__main__":
    main()
