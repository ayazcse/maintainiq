"""
Structured context builder for the AI Maintenance Analyst.

Every function here reads from ALREADY-COMPUTED artifacts (the reports/ CSVs
and parquet tables produced by the rest of the pipeline) and returns a plain
dict of real numbers. Nothing in this file calls an LLM — it is the
"retrieval" half of a retrieval-then-generate architecture. The analyst
(analyst.py) is only allowed to talk about numbers that came from here.

Usage: import and call the relevant `context_*` function, or use
`route_and_build(question)` to pick one automatically.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS  # noqa: E402


def _reports_csv(name: str) -> pd.DataFrame:
    path = PATHS.reports / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def context_high_risk_machines(top_n: int = 5) -> dict:
    df = _reports_csv("maintenance_recommendations.csv")
    if df.empty:
        return {"available": False}
    top = df.sort_values("composite_urgency_score", ascending=False).head(top_n)
    return {
        "available": True,
        "machines": top[["machine_id", "machine_type_id", "plant_id", "criticality",
                          "failure_probability", "priority", "expected_failure_impact_inr"]].to_dict("records"),
    }


def context_machine_root_cause(machine_id: str) -> dict:
    from src.risk_engine.root_cause import build_root_cause
    try:
        return {"available": True, **build_root_cause(machine_id)}
    except ValueError:
        return {"available": False, "reason": f"No machine with id {machine_id} in the dataset."}


def context_plant_summary(plant_id: str | None = None, days: int = 7) -> dict:
    fail = pd.read_parquet(PATHS.data_synthetic / "fact_failures.parquet")
    machines = pd.read_parquet(PATHS.data_synthetic / "dim_machine.parquet")
    f = fail.merge(machines[["machine_id", "plant_id"]], on="machine_id", how="left")
    max_date = f["timestamp"].max()
    recent = f[f["timestamp"] > max_date - pd.Timedelta(days=days)]
    prior = f[(f["timestamp"] <= max_date - pd.Timedelta(days=days))
              & (f["timestamp"] > max_date - pd.Timedelta(days=2 * days))]
    if plant_id:
        recent = recent[recent.plant_id == plant_id]
        prior = prior[prior.plant_id == plant_id]
    return {
        "available": True, "plant_id": plant_id, "window_days": days,
        "recent_failures": int(len(recent)), "prior_period_failures": int(len(prior)),
        "recent_downtime_hours": round(float(recent["downtime_hours"].sum()), 1),
        "trend": "increasing" if len(recent) > len(prior) else ("decreasing" if len(recent) < len(prior) else "flat"),
    }


def context_failure_type_trend() -> dict:
    fail = pd.read_parquet(PATHS.data_synthetic / "fact_failures.parquet")
    fail["month"] = fail["timestamp"].dt.to_period("M")
    months = sorted(fail["month"].unique())
    if len(months) < 6:
        return {"available": False}
    recent3, prior3 = months[-3:], months[-6:-3]
    recent_counts = fail[fail.month.isin(recent3)].groupby("failure_type_id").size()
    prior_counts = fail[fail.month.isin(prior3)].groupby("failure_type_id").size()
    delta = (recent_counts.reindex(prior_counts.index.union(recent_counts.index), fill_value=0)
             - prior_counts.reindex(prior_counts.index.union(recent_counts.index), fill_value=0)).sort_values(ascending=False)
    return {"available": True, "most_increasing": delta.head(3).to_dict(), "most_decreasing": delta.tail(3).to_dict()}


def context_downtime_sources() -> dict:
    fail = pd.read_parquet(PATHS.data_synthetic / "fact_failures.parquet")
    machines = pd.read_parquet(PATHS.data_synthetic / "dim_machine.parquet")
    plants = pd.read_parquet(PATHS.data_synthetic / "dim_plant.parquet")
    f = fail.merge(machines[["machine_id", "plant_id", "machine_type_id"]], on="machine_id", how="left")
    f = f.merge(plants[["plant_id", "plant_name"]], on="plant_id", how="left")
    by_plant = f.groupby("plant_name")["downtime_hours"].sum().sort_values(ascending=False)
    by_type = f.groupby("machine_type_id")["downtime_hours"].sum().sort_values(ascending=False)
    return {"available": True, "downtime_by_plant": by_plant.round(1).to_dict(),
            "downtime_by_machine_type": by_type.round(1).to_dict()}


def context_maintenance_priorities(top_n: int = 10) -> dict:
    df = _reports_csv("maintenance_recommendations.csv")
    if df.empty:
        return {"available": False}
    top = df.sort_values("intervention_priority_rank").head(top_n)
    return {"available": True, "priority_queue": top[
        ["intervention_priority_rank", "machine_id", "priority", "action"]].to_dict("records")}


def context_production_at_risk() -> dict:
    df = _reports_csv("business_impact.csv")
    if df.empty:
        return {"available": False}
    return {"available": True,
            "total_expected_production_loss_units": round(float(df["expected_production_loss_units"].sum()), 0),
            "total_expected_financial_impact_inr": round(float(df["expected_failure_impact_inr"].sum()), 0)}


def context_expensive_failure_modes(top_n: int = 5) -> dict:
    fail = pd.read_parquet(PATHS.data_synthetic / "fact_failures.parquet")
    maint = pd.read_parquet(PATHS.data_synthetic / "fact_maintenance.parquet")
    f = fail.merge(maint[["maintenance_id", "parts_cost", "labor_cost"]], on="maintenance_id", how="left")
    f["total_cost"] = f["parts_cost"] + f["labor_cost"]
    by_type = f.groupby("failure_type_id")["total_cost"].agg(["sum", "mean", "count"]).sort_values("sum", ascending=False)
    return {"available": True, "top_failure_modes_by_total_cost": by_type.head(top_n).round(0).to_dict("index")}


def context_daily_risk_summary() -> dict:
    df = _reports_csv("maintenance_recommendations.csv")
    if df.empty:
        return {"available": False}
    return {"available": True, "priority_counts": df["priority"].value_counts().to_dict(),
            "total_machines": int(len(df)),
            "total_expected_impact_inr": round(float(df["expected_failure_impact_inr"].sum()), 0)}


_ROUTES = [
    (re.compile(r"\b(m-?\d{3,4})\b", re.I), "root_cause"),
    (re.compile(r"most likely to fail|highest risk|high[- ]risk machines", re.I), "high_risk"),
    (re.compile(r"why is|why did|root cause|evidence", re.I), "root_cause"),
    (re.compile(r"changed in plant|plant .* this week|plant summary", re.I), "plant_summary"),
    (re.compile(r"failure type.*increasing|increasing.*failure", re.I), "failure_trend"),
    (re.compile(r"downtime|biggest source", re.I), "downtime_sources"),
    (re.compile(r"maintained first|priorit", re.I), "priorities"),
    (re.compile(r"production.*risk|at risk.*production", re.I), "production_risk"),
    (re.compile(r"expensive|cost.*failure|failure.*cost", re.I), "expensive_modes"),
    (re.compile(r"summarize|today's risk|daily", re.I), "daily_summary"),
]


def route_and_build(question: str) -> tuple[str, dict]:
    for pattern, route in _ROUTES:
        m = pattern.search(question)
        if m:
            if route == "root_cause":
                mid_match = re.search(r"\b(m-?\d{3,4})\b", question, re.I)
                if mid_match:
                    mid = mid_match.group(1).upper().replace("M", "M-").replace("M--", "M-")
                    mid = re.sub(r"M-(\d+)", lambda g: f"M-{int(g.group(1)):04d}", mid)
                    return "root_cause", context_machine_root_cause(mid)
                return "high_risk", context_high_risk_machines()
            if route == "plant_summary":
                plant_match = re.search(r"plant\s+([a-d])\b", question, re.I)
                plant_id = f"P0{['a','b','c','d'].index(plant_match.group(1).lower())+1}" if plant_match else None
                return "plant_summary", context_plant_summary(plant_id)
            if route == "high_risk":
                return "high_risk", context_high_risk_machines()
            if route == "failure_trend":
                return "failure_trend", context_failure_type_trend()
            if route == "downtime_sources":
                return "downtime_sources", context_downtime_sources()
            if route == "priorities":
                return "priorities", context_maintenance_priorities()
            if route == "production_risk":
                return "production_risk", context_production_at_risk()
            if route == "expensive_modes":
                return "expensive_modes", context_expensive_failure_modes()
            if route == "daily_summary":
                return "daily_summary", context_daily_risk_summary()
    return "unknown", {"available": False}
