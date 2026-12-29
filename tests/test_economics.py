import pandas as pd
import pytest

from src.scenario.economics import (
    compute_intervention_sensitivity,
    summarize_sensitivity,
)


def test_intervention_sensitivity_reports_break_even_and_scenarios():
    impact = pd.DataFrame({
        "machine_id": ["M-1", "M-2"],
        "priority": ["HIGH", "LOW"],
        "expected_failure_impact_inr": [100000.0, 0.0],
        "preventive_intervention_cost_inr": [10000.0, 5000.0],
    })
    report = compute_intervention_sensitivity(impact)

    assert report.loc[0, "break_even_effectiveness"] == 0.1
    assert report.loc[0, "net_expected_value_50pct_inr"] == 40000.0
    assert pd.isna(report.loc[1, "break_even_effectiveness"])
    assert report.loc[0, "assumption_notice"].startswith("Scenario estimate only")
    summary = summarize_sensitivity(report)
    assert summary["machines"] == 2
    assert "not realized savings" in summary["notice"]


def test_intervention_sensitivity_rejects_invalid_inputs():
    impact = pd.DataFrame({
        "machine_id": ["M-1"],
        "priority": ["HIGH"],
        "expected_failure_impact_inr": [-1.0],
        "preventive_intervention_cost_inr": [100.0],
    })
    with pytest.raises(ValueError):
        compute_intervention_sensitivity(impact)
    impact.loc[0, "expected_failure_impact_inr"] = 1000.0
    with pytest.raises(ValueError):
        compute_intervention_sensitivity(impact, effectiveness_levels=(1.0,))



def test_intervention_sensitivity_accepts_business_impact_criticality_schema():
    # This mirrors the columns emitted by src.risk_engine.business_impact.
    impact = pd.DataFrame({
        "machine_id": ["M-101"],
        "criticality": ["CRITICAL"],
        "expected_failure_impact_inr": [50000.0],
        "preventive_intervention_cost_inr": [6500.0],
    })

    report = compute_intervention_sensitivity(impact)

    assert report.loc[0, "priority"] == "CRITICAL"
    assert report.loc[0, "break_even_effectiveness"] == 0.13
    assert report.loc[0, "net_expected_value_50pct_inr"] == 18500.0
