"""
Maintenance Decision Engine + Priority Optimizer.

Two layers:
  1. Rule-based decision engine: transparent IF/THEN business rules mapping
     (risk, criticality, sensor evidence) -> (priority, recommended action,
     urgency). This is intentionally rule-based, not another ML model — the
     business wants an auditable, explainable policy layer sitting on top of
     the ML risk scores, which is standard practice in decision-support
     systems (the model informs the decision; the decision logic itself
     should be inspectable by a non-data-scientist).
  2. Priority optimizer: ranks all machines needing attention by a composite
     urgency score (risk x criticality x financial exposure), and simulates
     a simple greedy allocation against a configurable daily technician
     capacity constraint — "given we can service N machines today, which N?"

Usage:
    python -m src.recommendations.decision_engine
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS  # noqa: E402
from src.risk_engine.business_impact import compute_business_impact  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("recommendations.decision_engine")

CRITICALITY_RANK = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}

DAILY_TECHNICIAN_CAPACITY = 15   # machines that can realistically be serviced in a day fleet-wide


def apply_decision_rules(row: pd.Series, thresholds: dict) -> dict:
    """The rule table — every branch documented so it can be defended line by
    line (see docs/business_logic.md for the full rationale).

    Risk tiers are defined RELATIVE to the current fleet's failure_probability
    distribution (p90/p75/p50), not fixed absolute cutoffs. This is a
    deliberate design choice: with a ~3.5% true base rate, a well-calibrated
    model's probabilities cluster in a low range even for the riskiest
    machines (see docs/ml_methodology.md, 'Why percentile-based risk tiers').
    Fixed cutoffs tuned for one data snapshot silently stop firing as the
    fleet's overall risk level drifts; percentile-based tiers keep the
    priority queue populated and rank-ordered regardless of the base rate.
    health_band (a separate, wider-spread composite signal — see
    src/risk_engine/health_score.py) can independently escalate priority.
    """
    risk = row["failure_probability"]
    crit = row["criticality"]
    health_band = row["health_band"]

    p90, p75, p50 = thresholds["p90"], thresholds["p75"], thresholds["p50"]

    if health_band == "Critical" or (risk >= p90 and crit in ("HIGH", "CRITICAL")):
        return {"priority": "CRITICAL", "action": "Inspect within 24 hours; prepare spare parts for likely failure mode.",
                "urgency_hours": 24}
    if risk >= p90 or (health_band == "At Risk" and crit in ("HIGH", "CRITICAL")):
        return {"priority": "HIGH", "action": "Schedule inspection within 72 hours.", "urgency_hours": 72}
    if risk >= p75 and crit in ("HIGH", "CRITICAL"):
        return {"priority": "HIGH", "action": "Schedule inspection within 72 hours given asset criticality.",
                "urgency_hours": 72}
    if risk >= p75 or health_band == "At Risk":
        return {"priority": "MEDIUM", "action": "Add to next routine maintenance window (within 2 weeks).",
                "urgency_hours": 336}
    if risk >= p50:
        return {"priority": "MEDIUM", "action": "Monitor closely; add to routine window if trend continues.",
                "urgency_hours": 336}
    if health_band == "Healthy" and risk < p50:
        return {"priority": "LOW", "action": "No action needed — continue scheduled preventive maintenance.",
                "urgency_hours": None}
    return {"priority": "LOW", "action": "Continue monitoring; no immediate action required.", "urgency_hours": None}


def build_recommendations() -> pd.DataFrame:
    impact = compute_business_impact()
    thresholds = {
        "p90": impact["failure_probability"].quantile(0.90),
        "p75": impact["failure_probability"].quantile(0.75),
        "p50": impact["failure_probability"].quantile(0.50),
    }
    log.info("Fleet-relative risk thresholds this snapshot: p90=%.4f p75=%.4f p50=%.4f",
              thresholds["p90"], thresholds["p75"], thresholds["p50"])
    rules = impact.apply(lambda row: apply_decision_rules(row, thresholds), axis=1, result_type="expand")
    out = pd.concat([impact, rules], axis=1)

    out["criticality_rank"] = out["criticality"].map(CRITICALITY_RANK)
    out["composite_urgency_score"] = (
        out["failure_probability"] * 0.5
        + (out["criticality_rank"] / 4) * 0.25
        + (out["expected_failure_impact_inr"] / out["expected_failure_impact_inr"].max().clip(1)) * 0.25
    )
    out = out.sort_values("composite_urgency_score", ascending=False).reset_index(drop=True)
    out["intervention_priority_rank"] = out.index + 1
    return out


def greedy_capacity_allocation(recs: pd.DataFrame, capacity: int = DAILY_TECHNICIAN_CAPACITY) -> pd.DataFrame:
    """Given today's technician capacity, which machines get serviced today
    vs deferred? Simple greedy allocation by urgency rank — documented as a
    baseline; a production system might use a proper assignment/knapsack
    formulation incorporating technician skill match and travel time (see
    docs/ml_methodology.md, 'What I would change in production')."""
    recs = recs.copy()
    recs["scheduled_today"] = False
    needs_action = recs["priority"].isin(["CRITICAL", "HIGH", "MEDIUM"])
    idx_to_schedule = recs[needs_action].sort_values("composite_urgency_score", ascending=False).head(capacity).index
    recs.loc[idx_to_schedule, "scheduled_today"] = True
    return recs


def main() -> None:
    recs = build_recommendations()
    recs = greedy_capacity_allocation(recs)

    out_path = PATHS.reports / "maintenance_recommendations.csv"
    PATHS.reports.mkdir(parents=True, exist_ok=True)
    recs.to_csv(out_path, index=False)

    print("\n=== Maintenance Priority Queue (top 15) ===")
    cols = ["intervention_priority_rank", "machine_id", "machine_type_id", "plant_id", "criticality",
            "failure_probability", "priority", "action", "expected_failure_impact_inr", "scheduled_today"]
    print(recs[cols].head(15).to_string(index=False))

    print(f"\nPriority distribution:\n{recs['priority'].value_counts()}")
    print(f"\nScheduled today (capacity={DAILY_TECHNICIAN_CAPACITY}): {recs['scheduled_today'].sum()} machines")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
