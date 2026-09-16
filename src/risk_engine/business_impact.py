"""
Business Impact Engine — translates technical risk signals into financial
terms a plant manager can act on.

All cost assumptions live in config/settings.py (COST_ASSUMPTIONS) and are
clearly documented planning assumptions, not observed real-world costs (see
docs/business_logic.md). Formulas:

  expected_failure_impact = downtime_cost_per_hour[criticality] * expected_downtime_hours
                             + avg_production_loss_value * expected_production_loss_units
  expected_downtime_hours  = failure_probability * typical_downtime_hours[machine_type]  (expected value)
  preventive_intervention_cost = fixed planning assumption (inspection/service cost)
  potential_avoided_loss  = expected_failure_impact - preventive_intervention_cost

Usage:
    python -m src.risk_engine.business_impact
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import COST_ASSUMPTIONS, PATHS  # noqa: E402
from src.risk_engine.health_score import compute_health_scores  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("risk_engine.business_impact")

# Typical downtime hours by machine type — derived from the actual generated
# fact_failures table (mean downtime_hours per machine type), not invented.
def _typical_downtime_by_type() -> dict:
    fail = pd.read_parquet(PATHS.data_synthetic / "fact_failures.parquet")
    machines = pd.read_parquet(PATHS.data_synthetic / "dim_machine.parquet")
    f = fail.merge(machines[["machine_id", "machine_type_id"]], on="machine_id", how="left")
    return f.groupby("machine_type_id")["downtime_hours"].mean().to_dict()


def _capacity_by_type() -> dict:
    from src.data_generation.domain import MACHINE_TYPES
    return {k: v["capacity_units_per_hour"] for k, v in MACHINE_TYPES.items()}


def compute_business_impact() -> pd.DataFrame:
    scores = compute_health_scores()
    typical_downtime = _typical_downtime_by_type()
    capacity = _capacity_by_type()

    downtime_cost_map = COST_ASSUMPTIONS["downtime_cost_per_hour_by_criticality"]
    prod_loss_value = COST_ASSUMPTIONS["avg_production_loss_value_per_unit"]
    preventive_cost = COST_ASSUMPTIONS["preventive_inspection_cost"]
    emergency_mult = COST_ASSUMPTIONS["emergency_maintenance_multiplier"]

    scores = scores.copy()
    scores["typical_downtime_hours"] = scores["machine_type_id"].map(typical_downtime).fillna(12.0)
    scores["expected_downtime_hours"] = scores["failure_probability"] * scores["typical_downtime_hours"]
    scores["downtime_cost_per_hour"] = scores["criticality"].map(downtime_cost_map)

    scores["capacity_units_per_hour"] = scores["machine_type_id"].map(capacity).fillna(0)
    scores["expected_production_loss_units"] = (
        scores["expected_downtime_hours"] * scores["capacity_units_per_hour"] * 0.6  # avg load assumption
    )

    scores["expected_failure_impact_inr"] = (
        scores["expected_downtime_hours"] * scores["downtime_cost_per_hour"]
        + scores["expected_production_loss_units"] * prod_loss_value
    ).round(0)

    scores["preventive_intervention_cost_inr"] = preventive_cost
    # emergency repair cost estimate if the failure DOES happen, for comparison
    scores["estimated_emergency_repair_cost_inr"] = round(preventive_cost * emergency_mult, 0)

    scores["potential_avoided_loss_inr"] = (
        scores["expected_failure_impact_inr"] - scores["preventive_intervention_cost_inr"]
    ).clip(lower=0).round(0)

    return scores[[
        "machine_id", "machine_type_id", "plant_id", "criticality", "health_score", "health_band",
        "failure_probability", "expected_downtime_hours", "expected_production_loss_units",
        "expected_failure_impact_inr", "preventive_intervention_cost_inr", "potential_avoided_loss_inr",
    ]]


def fleet_summary(df: pd.DataFrame) -> dict:
    return {
        "total_expected_failure_impact_inr": round(float(df["expected_failure_impact_inr"].sum()), 0),
        "total_preventive_intervention_cost_inr": round(float(df["preventive_intervention_cost_inr"].sum()), 0),
        "total_potential_avoided_loss_inr": round(float(df["potential_avoided_loss_inr"].sum()), 0),
        "machines_with_material_exposure": int((df["expected_failure_impact_inr"] > 50_000).sum()),
    }


def main() -> None:
    df = compute_business_impact()
    out_path = PATHS.reports / "business_impact.csv"
    PATHS.reports.mkdir(parents=True, exist_ok=True)
    df.sort_values("expected_failure_impact_inr", ascending=False).to_csv(out_path, index=False)

    summary = fleet_summary(df)
    print("\n=== Fleet Business Impact Summary (illustrative planning estimates) ===")
    for k, v in summary.items():
        print(f"  {k}: {v:,.0f}" if isinstance(v, (int, float)) else f"  {k}: {v}")

    print("\nTop 10 machines by expected financial exposure:")
    top = df.sort_values("expected_failure_impact_inr", ascending=False).head(10)
    print(top[["machine_id", "machine_type_id", "plant_id", "criticality",
               "expected_failure_impact_inr", "potential_avoided_loss_inr"]].to_string(index=False))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
