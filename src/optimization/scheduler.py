"""
Maintenance Scheduling Optimizer.

Distinct from the rule-based decision engine (src/recommendations/decision_engine.py),
this module answers a different question: given a fixed daily technician
capacity, which subset of at-risk machines should be serviced TODAY to
maximize total avoided financial loss? This is a 0/1 knapsack problem
(capacity = number of machines serviceable per day, "value" = potential
avoided loss per machine, "weight" = 1 slot each since jobs are roughly
comparable in duration for this simplified model).

A real production version would weight by estimated job duration (not a
flat 1 slot), technician skill match, and travel time between plants — noted
explicitly as a simplification here and in docs/ml_methodology.md.

Usage:
    python -m src.optimization.scheduler
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS  # noqa: E402
from src.recommendations.decision_engine import build_recommendations, DAILY_TECHNICIAN_CAPACITY  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("optimization.scheduler")


def knapsack_schedule(recs: pd.DataFrame, capacity: int = DAILY_TECHNICIAN_CAPACITY) -> pd.DataFrame:
    """0/1 knapsack via DP over integer capacity (slots), maximizing sum of
    potential_avoided_loss_inr among machines flagged for action."""
    candidates = recs[recs["priority"].isin(["CRITICAL", "HIGH", "MEDIUM"])].reset_index(drop=True)
    values = candidates["potential_avoided_loss_inr"].fillna(0).astype(int).tolist()
    n = len(candidates)

    # DP table: dp[i][c] = best value using first i items with capacity c
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for c in range(capacity + 1):
            without = dp[i - 1][c]
            with_item = values[i - 1] + dp[i - 1][c - 1] if c >= 1 else -1
            dp[i][c] = max(without, with_item)

    # backtrack to find selected items
    selected = [False] * n
    c = capacity
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]:
            selected[i - 1] = True
            c -= 1

    candidates["optimized_schedule_today"] = selected
    total_value = sum(v for v, s in zip(values, selected) if s)
    log.info("Knapsack optimizer: %s/%s candidates scheduled, total avoided-loss value = INR %s",
              sum(selected), n, f"{total_value:,}")
    return candidates, total_value


def compare_to_greedy(recs: pd.DataFrame, capacity: int) -> dict:
    greedy_value = recs.sort_values("composite_urgency_score", ascending=False).head(capacity)[
        "potential_avoided_loss_inr"].sum()
    _, optimized_value = knapsack_schedule(recs, capacity)
    return {
        "capacity": capacity,
        "greedy_by_urgency_rank_value_inr": round(float(greedy_value), 0),
        "knapsack_optimized_value_inr": round(float(optimized_value), 0),
        "improvement_inr": round(float(optimized_value - greedy_value), 0),
        "improvement_pct": round(100 * (optimized_value - greedy_value) / max(greedy_value, 1), 2),
    }


def main() -> None:
    recs = build_recommendations()
    scheduled, total_value = knapsack_schedule(recs)

    out_path = PATHS.reports / "optimized_schedule.csv"
    PATHS.reports.mkdir(parents=True, exist_ok=True)
    scheduled.sort_values("optimized_schedule_today", ascending=False).to_csv(out_path, index=False)

    comparison = compare_to_greedy(recs, DAILY_TECHNICIAN_CAPACITY)
    print("\n=== Optimizer vs. Naive Greedy-by-Urgency-Rank ===")
    for k, v in comparison.items():
        print(f"  {k}: {v}")

    print("\nMachines selected by the optimizer for today's schedule:")
    print(scheduled[scheduled["optimized_schedule_today"]][
        ["machine_id", "machine_type_id", "priority", "potential_avoided_loss_inr"]
    ].to_string(index=False))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
