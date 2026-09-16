"""
Day-stepped simulation engine. For every machine we walk day by day across
the simulation window, maintaining a hidden `wear` state that:
  - accumulates from operating load + machine age
  - is partially reset by maintenance
  - drives a logistic failure hazard

and emit, from that state: sensor readings (sub-daily), a daily operating
log row, production rows (for production-capable machine types), and
maintenance / failure / work-order events as they occur.

Calibration constants below were tuned (see docs/data_generation.md,
section "Calibration") by running the simulator and checking that fleet-wide
failure counts, maintenance volume and sensor-reading volume land in the
realistic bands documented in the project brief.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import SIM  # noqa: E402
from src.data_generation import domain as D  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("data_generation.engine")

# ---- Calibration constants --------------------------------------------
# Tuned by Monte-Carlo sweep (see docs/data_generation.md, "Calibration") so that,
# across the 300-machine / 2-year fleet, fleet-wide failures land ~1,000-1,500,
# total maintenance events ~20,000+, and work orders ~10,000+, matching the
# project's target data volumes while keeping wear a genuine predictive signal
# (most failures are preceded by elevated wear / sensor drift, not pure chance).
WEAR_FAILURE_THRESHOLD = 0.62         # wear level around which hazard ramps up sharply
HAZARD_STEEPNESS = 9.0                # logistic steepness
HAZARD_SCALE_DAILY = 0.09             # wear-driven daily hazard multiplier near/above threshold
BASE_HAZARD_DAILY = 0.0006            # small wear-independent hazard (unavoidable random failures)
WEAR_RATE_BASE_MULTIPLIER = 9.0       # scales domain.py wear_rate_base up to a realistic regime
AGING_DAILY_INCREMENT = 0.00030       # baseline wear/day even when idle (calendar aging)
PREVENTIVE_INTERVAL_SCALE = 0.70      # shrink domain intervals -> realistic maintenance cadence
INSPECTION_INTERVAL_DAYS = (14, 22)   # random per-machine inspection cadence
PREVENTIVE_WEAR_RESET = (0.25, 0.45)  # wear multiplied by U(this range) after preventive service (imperfect PM)
CORRECTIVE_WEAR_RESET_OK = (0.03, 0.09)
CORRECTIVE_WEAR_RESET_INCOMPLETE = (0.20, 0.32)
INCOMPLETE_REPAIR_PROB = 0.10
DOWNTIME_HOURS_BY_SEVERITY = {
    "MINOR": (2, 6), "MODERATE": (6, 16), "MAJOR": (16, 40), "CRITICAL": (36, 96),
}
BASE_LABOR_RATE_PER_HOUR = 850
PARTS_COST_BY_SEVERITY = {"MINOR": (1500, 5000), "MODERATE": (5000, 18000),
                           "MAJOR": (18000, 60000), "CRITICAL": (60000, 180000)}
PREVENTIVE_PARTS_COST = (2000, 9000)
PREVENTIVE_DURATION_HOURS = (2, 6)
INSPECTION_COST = (300, 1800)
WORK_ORDER_LINK_PROB_PREVENTIVE = 0.85
WORK_ORDER_LINK_PROB_INSPECTION = 0.30
BACKLOG_WORK_ORDERS_PER_MACHINE = 3.0


def _severity_for_wear(wear: float, rng: np.random.Generator) -> str:
    """Higher wear at time of failure -> higher chance of severe outcome."""
    w = min(max(wear, 0), 1.3)
    p_minor = max(0.05, 0.55 - 0.5 * w)
    p_moderate = 0.32
    p_major = 0.10 + 0.35 * w
    p_critical = 0.03 + 0.15 * max(0, w - WEAR_FAILURE_THRESHOLD)
    probs = np.array([p_minor, p_moderate, p_major, p_critical])
    probs = probs / probs.sum()
    return str(rng.choice(D.SEVERITY_LEVELS, p=probs))


def simulate_fleet(dim_machine: pd.DataFrame, dim_date: pd.DataFrame,
                    env_daily: pd.DataFrame) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(SIM.random_seed + 100)
    interval_h = SIM.sensor_interval_hours
    steps_per_day = max(1, 24 // interval_h)
    sim_start = pd.Timestamp(SIM.start_date)

    dates = dim_date["date"].tolist()
    env_lookup = {(r.plant_id, r.date_id): r for r in env_daily.itertuples(index=False)}

    sensor_rows: list[dict] = []
    ops_rows: list[dict] = []
    prod_rows: list[dict] = []
    maint_rows: list[dict] = []
    fail_rows: list[dict] = []
    wo_rows: list[dict] = []

    maint_counter = 0
    fail_counter = 0
    wo_counter = 0
    batch_counter = 0

    machine_types = D.MACHINE_TYPES

    for machine_idx, m in enumerate(dim_machine.itertuples(index=False)):
        mtype = machine_types[m.machine_type_id]
        sensors_cfg = mtype["sensors"]
        capacity = mtype["capacity_units_per_hour"]
        preventive_interval = max(10, int(mtype["maintenance_interval_days"] * PREVENTIVE_INTERVAL_SCALE))
        failure_modes, failure_probs = zip(*mtype["failure_modes"])
        failure_probs = np.array(failure_probs) / np.sum(failure_probs)

        # NOTE: seeded from (global seed + machine_idx), NOT Python's built-in
        # hash() on machine_id — str hash() is randomized per-process (PEP 456)
        # unless PYTHONHASHSEED is fixed, which would silently break
        # reproducibility of the "same seed -> same dataset" guarantee.
        m_rng = np.random.default_rng(SIM.random_seed * 10_000 + machine_idx)
        frailty = float(m_rng.lognormal(mean=0.0, sigma=0.30))       # machine-to-machine heterogeneity
        load_bias = float(np.clip(m_rng.normal(1.0, 0.12), 0.65, 1.3))
        base_load_weekday = float(m_rng.uniform(55, 85))
        base_load_weekend = base_load_weekday * float(m_rng.uniform(0.35, 0.65))

        install_date = pd.Timestamp(m.installation_date)
        age_at_start_days = max(0, (sim_start - install_date).days)
        wear = float(np.clip(0.05 + age_at_start_days / 4500 + m_rng.normal(0, 0.03), 0.02, 0.55))

        next_preventive_due = sim_start + pd.Timedelta(days=int(m_rng.integers(3, preventive_interval)))
        next_inspection_due = sim_start + pd.Timedelta(days=int(m_rng.integers(2, INSPECTION_INTERVAL_DAYS[1])))
        down_until: pd.Timestamp | None = None
        current_batch_id = None
        current_product_id = None
        batch_days_left = 0

        for day in dates:
            day_ts = pd.Timestamp(day)
            age_years = max(0.0, (day_ts - install_date).days / 365.25)
            date_id = int(day_ts.strftime("%Y%m%d"))
            env = env_lookup.get((m.plant_id, date_id))
            ambient_temp = env.ambient_temperature_c if env else 27.0
            humidity = env.humidity_pct if env else 55.0

            is_down = down_until is not None and day_ts < down_until
            is_weekend = day_ts.dayofweek >= 5

            if is_down:
                ops_rows.append({
                    "machine_id": m.machine_id, "date_id": date_id,
                    "hours_run": 0.0, "avg_load_percent": 0.0, "uptime_flag": False,
                })
                # baseline calendar aging still applies while idle/under repair
                wear += AGING_DAILY_INCREMENT * 0.4
                continue

            # ---- daily load -----------------------------------------------------
            base_load = base_load_weekend if is_weekend else base_load_weekday
            day_load = float(np.clip(base_load * load_bias + m_rng.normal(0, 6), 5, 100))

            # ---- wear accumulation ------------------------------------------------
            age_multiplier = 1.0 + age_years * 0.025
            effective_wear_rate = mtype["wear_rate_base"] * WEAR_RATE_BASE_MULTIPLIER
            wear += (effective_wear_rate * (day_load / 100.0) * 24.0 * age_multiplier
                      + AGING_DAILY_INCREMENT + m_rng.normal(0, 0.0012))
            wear = max(0.0, wear)

            # ---- sensor readings (sub-daily) --------------------------------------
            for step in range(steps_per_day):
                ts = day_ts + pd.Timedelta(hours=step * interval_h)
                step_load = float(np.clip(day_load + m_rng.normal(0, 4), 0, 100))
                reading = {"machine_id": m.machine_id, "timestamp": ts, "load_percent": round(step_load, 2)}
                for sensor_name, sp in sensors_cfg.items():
                    if sp["base"] == 0 and sp["noise"] == 0:
                        continue  # sensor not applicable to this machine type
                    val = (sp["base"]
                           + sp["load_effect"] * (step_load / 100.0)
                           + sp["wear_effect"] * wear
                           + m_rng.normal(0, sp["noise"]))
                    if sensor_name == "temperature_c":
                        val += (ambient_temp - 27.0) * 0.25
                    reading[sensor_name] = round(float(val), 3)
                reading["humidity_pct"] = round(float(humidity), 2)
                sensor_rows.append(reading)

            ops_rows.append({
                "machine_id": m.machine_id, "date_id": date_id,
                "hours_run": 24.0, "avg_load_percent": round(day_load, 2), "uptime_flag": True,
            })

            # ---- production (production-capable machine types only) ---------------
            if capacity > 0:
                if batch_days_left <= 0:
                    batch_counter += 1
                    current_batch_id = f"BATCH-{batch_counter:07d}"
                    current_product_id = D.PRODUCTS[int(m_rng.integers(0, len(D.PRODUCTS)))]["product_id"]
                    batch_days_left = int(m_rng.integers(2, 7))
                batch_days_left -= 1
                defect_base = 0.008 + 0.05 * max(0, wear - 0.3)
                defect_rate = float(np.clip(defect_base + m_rng.normal(0, 0.004), 0.001, 0.35))
                efficiency = float(np.clip(1.0 - 0.30 * max(0, wear - 0.5), 0.55, 1.0))
                units = max(0, capacity * 24 * (day_load / 100.0) * efficiency)
                units = int(round(units * (1 - defect_rate)))
                prod_rows.append({
                    "machine_id": m.machine_id, "date_id": date_id,
                    "product_id": current_product_id,
                    "batch_id": current_batch_id,
                    "units_produced": units,
                    "defect_rate": round(defect_rate, 4),
                    "utilization_percent": round(day_load, 2),
                })

            # ---- preventive maintenance --------------------------------------------
            if day_ts >= next_preventive_due:
                maint_counter += 1
                maint_id = f"MNT-{maint_counter:07d}"
                duration = float(m_rng.uniform(*PREVENTIVE_DURATION_HOURS))
                parts_cost = float(m_rng.uniform(*PREVENTIVE_PARTS_COST))
                labor_cost = round(duration * BASE_LABOR_RATE_PER_HOUR, 2)
                maint_rows.append({
                    "maintenance_id": maint_id, "machine_id": m.machine_id,
                    "maintenance_type_id": "PREVENTIVE", "timestamp": day_ts,
                    "technician": D.TECHNICIANS[int(m_rng.integers(0, len(D.TECHNICIANS)))],
                    "parts_cost": round(parts_cost, 2), "labor_cost": labor_cost,
                    "duration_hours": round(duration, 2),
                    "reason": "Scheduled preventive service", "outcome": "COMPLETED",
                    "linked_failure_id": None,
                })
                if m_rng.random() < WORK_ORDER_LINK_PROB_PREVENTIVE:
                    wo_counter += 1
                    wo_rows.append(_work_order(wo_counter, m.machine_id, day_ts, "ROUTINE", "CLOSED", maint_id, m_rng))
                wear *= float(m_rng.uniform(*PREVENTIVE_WEAR_RESET))
                next_preventive_due = day_ts + pd.Timedelta(days=int(preventive_interval * m_rng.uniform(0.85, 1.15)))

            # ---- predictive inspection ---------------------------------------------
            elif day_ts >= next_inspection_due:
                maint_counter += 1
                maint_id = f"MNT-{maint_counter:07d}"
                finds_issue = wear > 0.55 and m_rng.random() < 0.35
                outcome = "MINOR_ADJUSTMENT" if finds_issue else "NO_ACTION"
                cost = float(m_rng.uniform(*INSPECTION_COST)) * (2.2 if finds_issue else 1.0)
                maint_rows.append({
                    "maintenance_id": maint_id, "machine_id": m.machine_id,
                    "maintenance_type_id": "PREDICTIVE_INSPECTION", "timestamp": day_ts,
                    "technician": D.TECHNICIANS[int(m_rng.integers(0, len(D.TECHNICIANS)))],
                    "parts_cost": round(cost * 0.4, 2), "labor_cost": round(cost * 0.6, 2),
                    "duration_hours": round(float(m_rng.uniform(0.5, 2.0)), 2),
                    "reason": "Routine condition inspection", "outcome": outcome,
                    "linked_failure_id": None,
                })
                if finds_issue:
                    wear *= float(m_rng.uniform(0.55, 0.8))
                if m_rng.random() < WORK_ORDER_LINK_PROB_INSPECTION:
                    wo_counter += 1
                    wo_rows.append(_work_order(wo_counter, m.machine_id, day_ts,
                                                "ROUTINE" if not finds_issue else "HIGH",
                                                "CLOSED", maint_id, m_rng))
                next_inspection_due = day_ts + pd.Timedelta(days=int(m_rng.integers(*INSPECTION_INTERVAL_DAYS)))

            # ---- failure hazard ------------------------------------------------------
            # Two components: (1) a small wear-independent hazard representing genuinely
            # unpredictable failures (operator error, part defects, external shocks) that
            # even a perfect maintenance program cannot eliminate, and (2) a wear-driven
            # logistic hazard that ramps up sharply as the machine approaches its failure
            # threshold — this is the component a predictive model can actually learn.
            hazard = (BASE_HAZARD_DAILY * frailty
                      + HAZARD_SCALE_DAILY * frailty / (1 + np.exp(-HAZARD_STEEPNESS * (wear - WEAR_FAILURE_THRESHOLD))))
            if m_rng.random() < hazard:
                fail_counter += 1
                failure_id = f"FAIL-{fail_counter:07d}"
                failure_type = str(m_rng.choice(failure_modes, p=failure_probs))
                severity = _severity_for_wear(wear, m_rng)
                downtime_lo, downtime_hi = DOWNTIME_HOURS_BY_SEVERITY[severity]
                downtime_hours = float(m_rng.uniform(downtime_lo, downtime_hi))
                if m.criticality == "CRITICAL":
                    downtime_hours *= 0.75  # faster emergency response for critical assets
                production_loss = int(max(0, capacity * downtime_hours * (day_load / 100.0))) if capacity > 0 else 0

                maint_counter += 1
                maint_id = f"MNT-{maint_counter:07d}"
                incomplete = m_rng.random() < INCOMPLETE_REPAIR_PROB
                outcome = "INCOMPLETE_REPAIR" if incomplete else "COMPLETED"
                mtype_label = "EMERGENCY" if severity in ("MAJOR", "CRITICAL") else "CORRECTIVE"
                parts_lo, parts_hi = PARTS_COST_BY_SEVERITY[severity]
                parts_cost = float(m_rng.uniform(parts_lo, parts_hi))
                repair_duration = downtime_hours * float(m_rng.uniform(0.5, 0.9))
                labor_cost = round(repair_duration * BASE_LABOR_RATE_PER_HOUR
                                    * (1.5 if mtype_label == "EMERGENCY" else 1.0), 2)

                fail_rows.append({
                    "failure_id": failure_id, "machine_id": m.machine_id,
                    "failure_type_id": failure_type, "timestamp": day_ts,
                    "severity": severity, "downtime_hours": round(downtime_hours, 2),
                    "production_loss_units": production_loss, "maintenance_id": maint_id,
                    "wear_at_failure": round(wear, 4),
                })
                maint_rows.append({
                    "maintenance_id": maint_id, "machine_id": m.machine_id,
                    "maintenance_type_id": mtype_label, "timestamp": day_ts,
                    "technician": D.TECHNICIANS[int(m_rng.integers(0, len(D.TECHNICIANS)))],
                    "parts_cost": round(parts_cost, 2), "labor_cost": labor_cost,
                    "duration_hours": round(repair_duration, 2),
                    "reason": f"{mtype_label.title()} repair: {failure_type.replace('_', ' ')}",
                    "outcome": outcome, "linked_failure_id": failure_id,
                })
                wo_counter += 1
                wo_rows.append(_work_order(wo_counter, m.machine_id, day_ts,
                                            "CRITICAL" if severity in ("MAJOR", "CRITICAL") else "HIGH",
                                            "CLOSED", maint_id, m_rng))

                if incomplete:
                    wear = float(m_rng.uniform(*CORRECTIVE_WEAR_RESET_INCOMPLETE))
                else:
                    wear = float(m_rng.uniform(*CORRECTIVE_WEAR_RESET_OK))
                down_until = day_ts + pd.Timedelta(hours=downtime_hours)
                next_preventive_due = max(next_preventive_due, down_until + pd.Timedelta(days=2))

        log.debug("Simulated %s (%s) -> wear_final=%.3f", m.machine_id, m.machine_type_id, wear)

    # a small backlog of still-open, unlinked work orders near the end of the window
    backlog_rng = np.random.default_rng(SIM.random_seed + 999)
    tail_dates = dates[-25:]
    for _ in range(max(1, int(len(dim_machine) * BACKLOG_WORK_ORDERS_PER_MACHINE))):
        wo_counter += 1
        mid = dim_machine.sample(1, random_state=int(backlog_rng.integers(0, 1_000_000))).iloc[0]["machine_id"]
        wo_rows.append(_work_order(wo_counter, mid, pd.Timestamp(backlog_rng.choice(tail_dates)),
                                    str(backlog_rng.choice(["ROUTINE", "HIGH"])), "OPEN", None, backlog_rng))

    log.info("Simulation complete: %s sensor rows, %s ops rows, %s production rows, "
             "%s maintenance events, %s failures, %s work orders",
             len(sensor_rows), len(ops_rows), len(prod_rows), len(maint_rows), len(fail_rows), len(wo_rows))

    return {
        "fact_sensor_readings": pd.DataFrame(sensor_rows),
        "fact_operations": pd.DataFrame(ops_rows),
        "fact_production": pd.DataFrame(prod_rows),
        "fact_maintenance": pd.DataFrame(maint_rows),
        "fact_failures": pd.DataFrame(fail_rows),
        "fact_work_orders": pd.DataFrame(wo_rows),
    }


def _work_order(idx: int, machine_id: str, created_at: pd.Timestamp, priority: str,
                 status: str, maintenance_id: str | None, rng: np.random.Generator) -> dict:
    return {
        "work_order_id": f"WO-{idx:07d}",
        "machine_id": machine_id,
        "created_at": created_at,
        "priority": priority,
        "status": status,
        "assigned_technician": D.TECHNICIANS[int(rng.integers(0, len(D.TECHNICIANS)))],
        "maintenance_id": maintenance_id,
        "description": "Auto-generated from maintenance event" if maintenance_id else "Planned work order (backlog)",
    }
