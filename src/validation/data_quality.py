"""
Data Quality Engine.

Runs a fixed battery of validation rules against the generated (or ingested)
tables and produces a structured quality report — the kind of artifact a
data engineering team would review before trusting a dataset for analytics
or ML. Each rule reports: records checked, records failed, failure %,
severity, and a recommendation.

Usage:
    python -m src.validation.data_quality
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("validation.data_quality")


@dataclass
class RuleResult:
    rule: str
    table: str
    records_checked: int
    records_failed: int
    failure_pct: float
    severity: str
    recommendation: str
    passed: bool


def _result(rule, table, checked, failed, severity, recommendation) -> RuleResult:
    pct = round(100.0 * failed / checked, 4) if checked else 0.0
    return RuleResult(rule, table, checked, failed, pct, severity, recommendation, passed=(failed == 0))


def load_tables() -> dict[str, pd.DataFrame]:
    tables = {}
    for path in sorted(PATHS.data_synthetic.glob("*.parquet")):
        tables[path.stem] = pd.read_parquet(path)
    return tables


def run_all_checks(t: dict[str, pd.DataFrame]) -> list[RuleResult]:
    results: list[RuleResult] = []

    # 1. Duplicate sensor records (same machine + exact timestamp)
    sr = t["fact_sensor_readings"]
    dup = sr.duplicated(subset=["machine_id", "timestamp"]).sum()
    results.append(_result("no_duplicate_sensor_readings", "fact_sensor_readings", len(sr), int(dup),
                            "HIGH", "Deduplicate on (machine_id, timestamp) before loading into the warehouse."))

    # 2. Duplicate machine IDs in dim_machine
    dm = t["dim_machine"]
    dup_m = dm.duplicated(subset=["machine_id"]).sum()
    results.append(_result("unique_machine_ids", "dim_machine", len(dm), int(dup_m),
                            "CRITICAL", "Machine dimension must have a unique grain; investigate ID generation."))

    # 3. Missing timestamps in sensor readings
    missing_ts = sr["timestamp"].isna().sum()
    results.append(_result("no_missing_sensor_timestamps", "fact_sensor_readings", len(sr), int(missing_ts),
                            "CRITICAL", "Drop or re-ingest rows with null timestamps; they cannot be time-ordered."))

    # 4. Impossible sensor values (negative vibration/pressure/temperature<-50 or >250)
    impossible = (
        (sr.get("vibration_mm_s", pd.Series(dtype=float)) < 0).sum()
        + (sr.get("temperature_c", pd.Series(dtype=float)) < -50).sum()
        + (sr.get("temperature_c", pd.Series(dtype=float)) > 250).sum()
        + (sr.get("pressure_bar", pd.Series(dtype=float)) < -1).sum()
    )
    results.append(_result("sensor_values_within_physical_bounds", "fact_sensor_readings", len(sr), int(impossible),
                            "HIGH", "Flag and quarantine physically impossible sensor readings for sensor-fault review."))

    # 5. Broken machine relationships (foreign key orphans) across every fact table
    machine_ids = set(dm["machine_id"])
    for fact_name in ["fact_sensor_readings", "fact_operations", "fact_maintenance", "fact_failures", "fact_production"]:
        f = t[fact_name]
        orphans = (~f["machine_id"].isin(machine_ids)).sum()
        results.append(_result(f"valid_machine_fk_{fact_name}", fact_name, len(f), int(orphans),
                                "CRITICAL", "Every fact row must reference a machine present in dim_machine."))

    # 6. Negative costs in maintenance
    mt = t["fact_maintenance"]
    neg_cost = ((mt["parts_cost"] < 0) | (mt["labor_cost"] < 0)).sum()
    results.append(_result("no_negative_maintenance_costs", "fact_maintenance", len(mt), int(neg_cost),
                            "HIGH", "Costs should never be negative; check upstream cost-capture system."))

    # 7. Negative production
    pr = t["fact_production"]
    neg_prod = (pr["units_produced"] < 0).sum()
    results.append(_result("no_negative_production_units", "fact_production", len(pr), int(neg_prod),
                            "HIGH", "Negative output is not physically meaningful; investigate ETL logic."))

    # 8. Sensor gaps: for each machine, check for days with zero sensor readings while marked uptime
    ops = t["fact_operations"]
    sr_days = sr.assign(date_id=sr["timestamp"].dt.strftime("%Y%m%d").astype(int))
    sr_day_counts = sr_days.groupby(["machine_id", "date_id"]).size().reset_index(name="n_readings")
    merged = ops.merge(sr_day_counts, on=["machine_id", "date_id"], how="left")
    merged["n_readings"] = merged["n_readings"].fillna(0)
    gap_rows = ((merged["uptime_flag"]) & (merged["n_readings"] == 0)).sum()
    results.append(_result("no_sensor_gaps_on_uptime_days", "fact_operations x fact_sensor_readings",
                            len(merged), int(gap_rows), "MEDIUM",
                            "Investigate ingestion outages on days marked as running with zero sensor rows."))

    # 9. Abnormal sensor values via 3-sigma global outlier scan (informational — not auto-failed as CRITICAL)
    abnormal = 0
    checked = 0
    for col in ["vibration_mm_s", "temperature_c", "acoustic_db", "power_kw"]:
        if col in sr.columns:
            s = sr[col].dropna()
            mu, sd = s.mean(), s.std()
            abnormal += ((s - mu).abs() > 5 * sd).sum()
            checked += len(s)
    results.append(_result("sensor_values_within_5sigma", "fact_sensor_readings", checked, int(abnormal),
                            "LOW", "Review extreme outliers (>5 sigma) for sensor malfunction vs genuine anomaly."))

    # 10. Inconsistent maintenance events (corrective/emergency without a linked failure_id where expected)
    linked_types = mt[mt["maintenance_type_id"].isin(["CORRECTIVE", "EMERGENCY"])]
    missing_link = linked_types["linked_failure_id"].isna().sum()
    results.append(_result("corrective_maintenance_linked_to_failure", "fact_maintenance",
                            len(linked_types), int(missing_link), "MEDIUM",
                            "Corrective/emergency maintenance should trace back to a failure_id for root-cause analysis."))

    # 11. Failure events without machine IDs
    fl = t["fact_failures"]
    missing_machine = fl["machine_id"].isna().sum()
    results.append(_result("failures_have_machine_id", "fact_failures", len(fl), int(missing_machine),
                            "CRITICAL", "A failure without a machine reference cannot be actioned."))

    # 12. Installation dates in the future relative to simulation window (sanity)
    future_install = (pd.to_datetime(dm["installation_date"]) > pd.Timestamp.today()).sum()
    results.append(_result("no_future_installation_dates", "dim_machine", len(dm), int(future_install),
                            "LOW", "Verify machine master data source for typos in installation date."))

    # 13. Duplicate maintenance_id / failure_id / work_order_id primary keys
    wo = t["fact_work_orders"]
    dup_maint_id = mt.duplicated(subset=["maintenance_id"]).sum()
    dup_fail_id = fl.duplicated(subset=["failure_id"]).sum()
    dup_wo_id = wo.duplicated(subset=["work_order_id"]).sum()
    results.append(_result("unique_maintenance_ids", "fact_maintenance", len(mt), int(dup_maint_id),
                            "CRITICAL", "Primary key violation — investigate ID generation logic."))
    results.append(_result("unique_failure_ids", "fact_failures", len(fl), int(dup_fail_id),
                            "CRITICAL", "Primary key violation — investigate ID generation logic."))
    results.append(_result("unique_work_order_ids", "fact_work_orders", len(wo), int(dup_wo_id),
                            "CRITICAL", "Primary key violation — investigate ID generation logic."))

    # 14. Defect rate out of [0,1]
    bad_defect = ((pr["defect_rate"] < 0) | (pr["defect_rate"] > 1)).sum()
    results.append(_result("defect_rate_within_0_1", "fact_production", len(pr), int(bad_defect),
                            "MEDIUM", "Defect rate is a proportion; values outside [0,1] indicate a unit error."))

    # 15. Downtime hours sanity (0 < downtime <= 200h)
    bad_downtime = ((fl["downtime_hours"] <= 0) | (fl["downtime_hours"] > 200)).sum()
    results.append(_result("downtime_hours_reasonable", "fact_failures", len(fl), int(bad_downtime),
                            "MEDIUM", "Downtime outside (0, 200] hours is implausible for a single failure event; review."))

    return results


def to_dataframe(results: list[RuleResult]) -> pd.DataFrame:
    return pd.DataFrame([asdict(r) for r in results])


def main() -> None:
    tables = load_tables()
    if not tables:
        log.error("No synthetic tables found in %s — run data generation first.", PATHS.data_synthetic)
        sys.exit(1)
    results = run_all_checks(tables)
    df = to_dataframe(results)

    out_path = PATHS.reports / "data_quality_report.csv"
    PATHS.reports.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    n_fail_rules = int((~df["passed"]).sum())
    n_critical_fail = int(((~df["passed"]) & (df["severity"] == "CRITICAL")).sum())
    print("\n=== MaintainIQ Data Quality Report ===")
    print(df.to_string(index=False))
    print(f"\n{len(df)} rules checked | {n_fail_rules} rules with failures | "
          f"{n_critical_fail} CRITICAL rule failures")
    print(f"Report written to {out_path}")

    if n_critical_fail > 0:
        log.warning("CRITICAL data quality failures detected — see report before proceeding to ETL.")
        sys.exit(2)


if __name__ == "__main__":
    main()
