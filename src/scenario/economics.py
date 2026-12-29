"""Illustrative intervention-effectiveness sensitivity over expected exposure.

This compares planning assumptions only. It does not estimate realized savings
or prove that a maintenance action prevents a stated fraction of failures.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS  # noqa: E402

DEFAULT_EFFECTIVENESS = (0.25, 0.50, 0.75)


def compute_intervention_sensitivity(
    impact: pd.DataFrame,
    *,
    effectiveness_levels: Iterable[float] = DEFAULT_EFFECTIVENESS,
) -> pd.DataFrame:
    # The business-impact engine calls this field "criticality". Older
    # standalone callers may still supply "priority"; normalize both schemas.
    priority_column = "priority" if "priority" in impact.columns else "criticality"
    required = {
        "machine_id", priority_column, "expected_failure_impact_inr",
        "preventive_intervention_cost_inr",
    }
    missing = required - set(impact.columns)
    if missing:
        raise ValueError(
            f"Missing required business-impact columns: {', '.join(sorted(missing))}."
        )

    levels = tuple(float(value) for value in effectiveness_levels)
    if not levels or any(not np.isfinite(value) or not 0 < value < 1 for value in levels):
        raise ValueError("Effectiveness levels must be finite values strictly between 0 and 1.")
    if len(set(levels)) != len(levels):
        raise ValueError("Effectiveness levels must be unique.")
    suffixes = [int(round(level * 100)) for level in levels]
    if len(set(suffixes)) != len(suffixes):
        raise ValueError("Effectiveness levels must map to unique whole-percent labels.")

    result = impact[[
        "machine_id", priority_column, "expected_failure_impact_inr",
        "preventive_intervention_cost_inr",
    ]].copy()
    if priority_column != "priority":
        result = result.rename(columns={priority_column: "priority"})

    exposure = pd.to_numeric(result["expected_failure_impact_inr"], errors="coerce")
    cost = pd.to_numeric(result["preventive_intervention_cost_inr"], errors="coerce")
    if (
        exposure.isna().any() or cost.isna().any()
        or not np.isfinite(exposure.to_numpy(dtype=float)).all()
        or not np.isfinite(cost.to_numpy(dtype=float)).all()
        or (exposure < 0).any() or (cost < 0).any()
    ):
        raise ValueError("Expected exposure and intervention cost must be finite non-negative values.")
    result["expected_exposure_without_action_inr"] = exposure
    result["preventive_intervention_cost_inr"] = cost
    result["break_even_effectiveness"] = np.where(
        exposure > 0, cost / exposure, np.nan
    )

    for level in sorted(levels):
        suffix = f"{int(round(level * 100))}pct"
        residual_exposure = exposure * (1.0 - level)
        total_expected_cost = cost + residual_exposure
        result[f"residual_exposure_{suffix}_inr"] = residual_exposure.round(0)
        result[f"net_expected_value_{suffix}_inr"] = (exposure - total_expected_cost).round(0)

    result["assumption_notice"] = (
        "Scenario estimate only; intervention effectiveness is hypothetical, not measured."
    )
    return result


def summarize_sensitivity(report: pd.DataFrame) -> dict:
    if report.empty:
        return {"machines": 0, "expected_exposure_without_action_inr": 0}
    summary = {
        "machines": int(len(report)),
        "expected_exposure_without_action_inr": round(
            float(report["expected_exposure_without_action_inr"].sum()), 0
        ),
        "preventive_intervention_cost_inr": round(
            float(report["preventive_intervention_cost_inr"].sum()), 0
        ),
        "notice": "Illustrative expected-value sensitivity, not realized savings.",
    }
    for column in report.columns:
        if column.startswith("net_expected_value_"):
            summary[column] = round(float(report[column].sum()), 0)
    return summary


def main() -> None:
    source = PATHS.reports / "business_impact.csv"
    if not source.is_file():
        raise SystemExit("business_impact.csv not found; run business impact stage first.")
    impact = pd.read_csv(source)
    report = compute_intervention_sensitivity(impact)
    PATHS.reports.mkdir(parents=True, exist_ok=True)
    output = PATHS.reports / "scenario_economics.csv"
    report.to_csv(output, index=False)
    summary_path = PATHS.reports / "scenario_economics_summary.json"
    summary_path.write_text(json.dumps(summarize_sensitivity(report), indent=2), encoding="utf-8")
    print(f"Saved illustrative intervention sensitivity -> {output}")
    print(json.dumps(summarize_sensitivity(report), indent=2))


if __name__ == "__main__":
    main()
