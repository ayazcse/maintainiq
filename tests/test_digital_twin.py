import pandas as pd
import pytest

from src.scenario.digital_twin import apply_scenario_deltas


def sample_history():
    return pd.DataFrame({
        "machine_id": ["M-1", "M-1", "M-1"],
        "date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"]),
        "vibration_mm_s_mean": [2.0, 2.2, 2.4],
        "vibration_mm_s_max": [3.0, 3.2, 3.4],
        "temperature_c_mean": [60.0, 61.0, 62.0],
        "temperature_c_max": [70.0, 71.0, 72.0],
        "avg_load_percent": [50.0, 55.0, 60.0],
        "hours_run": [8.0, 9.0, 10.0],
    })


def test_scenario_changes_only_latest_row_and_rebuilds_rolling_features():
    original = sample_history()
    scenario = apply_scenario_deltas(original, {
        "delta_vibration_mm_s": 2.0,
        "delta_temperature_c": 5.0,
        "delta_load_percent": 10.0,
        "delta_hours_run": 2.0,
    })

    assert len(scenario) == 1
    assert scenario.iloc[0]["vibration_mm_s_mean"] == 4.4
    assert scenario.iloc[0]["temperature_c_mean"] == 67.0
    assert scenario.iloc[0]["avg_load_percent"] == 70.0
    assert scenario.iloc[0]["hours_run"] == 12.0
    assert scenario.iloc[0]["vibration_mm_s_mean_roll3d"] > original.iloc[-1]["vibration_mm_s_mean"]
    assert original.iloc[-1]["vibration_mm_s_mean"] == 2.4


def test_scenario_rejects_out_of_range_and_unknown_inputs():
    with pytest.raises(ValueError):
        apply_scenario_deltas(sample_history(), {"delta_vibration_mm_s": 100.0})
    with pytest.raises(ValueError):
        apply_scenario_deltas(sample_history(), {"invented_delta": 1.0})


def test_scenario_rejects_empty_machine_history():
    with pytest.raises(ValueError):
        apply_scenario_deltas(sample_history().iloc[0:0], {})
