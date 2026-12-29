import numpy as np
import pandas as pd
import pytest

from src.monitoring.drift import (
    build_historical_drift_report,
    compare_feature_distributions,
    population_stability_index,
)


def test_psi_is_near_zero_for_identical_distributions():
    values = np.linspace(0, 1, 500)
    assert population_stability_index(values, values) < 1e-8


def test_psi_detects_a_material_distribution_shift():
    rng = np.random.default_rng(42)
    reference = rng.normal(0, 1, 1000)
    current = rng.normal(2.5, 1, 1000)
    assert population_stability_index(reference, current) >= 0.25


def test_feature_comparison_reports_missingness_and_insufficient_samples():
    reference = pd.DataFrame({
        "sensor": np.arange(100, dtype=float),
        "small": np.r_[np.arange(10, dtype=float), [np.nan] * 90],
    })
    current = pd.DataFrame({
        "sensor": np.r_[np.arange(90, dtype=float), [np.nan] * 10],
        "small": np.r_[np.arange(10, dtype=float), [np.nan] * 90],
    })
    report = compare_feature_distributions(reference, current, min_samples=30)

    by_name = {row["feature"]: row for row in report["features"]}
    assert by_name["sensor"]["current_missing_rate"] == 0.1
    assert by_name["sensor"]["status"] in {"warning", "high_shift"}
    assert by_name["small"]["status"] == "insufficient_sample"
    assert report["interpretation"].startswith("Distribution shift is not proof")


def test_historical_report_uses_early_and_late_time_windows_only():
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    frame = pd.DataFrame({
        "date": dates,
        "sensor": np.r_[np.zeros(70), np.ones(15), np.full(15, 4.0)],
        "failure_within_7d": np.zeros(100, dtype=int),
    })
    report = build_historical_drift_report(frame, min_samples=10)

    assert report["reference_rows"] == 70
    assert report["current_rows"] == 15
    assert report["reference_date_end"] == "2024-03-10"
    assert report["current_date_start"] == "2024-03-26"
    assert report["features"][0]["feature"] == "sensor"


def test_psi_rejects_too_few_samples_and_invalid_bins():
    with pytest.raises(ValueError):
        population_stability_index([1], [1])
    with pytest.raises(ValueError):
        population_stability_index([1, 2], [1, 2], bins=1)
