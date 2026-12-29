import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.evaluation.temporal_diagnostics import (
    _rolling_date_windows,
    classification_subgroup_metrics,
    rolling_origin_classification,
    rul_subgroup_metrics,
)


def test_rolling_windows_expand_training_period_and_move_forward():
    dates = pd.date_range("2025-01-01", periods=120, freq="D")
    windows = _rolling_date_windows(pd.Series(dates), n_splits=3, min_train_fraction=0.5)

    assert len(windows) == 3
    assert windows[0][0] < windows[1][0] < windows[2][0]
    assert windows[0][1] < windows[1][1] < windows[2][1]
    assert windows[0][0] < windows[0][1]


def test_rolling_origin_classifier_refits_each_expanding_fold():
    dates = pd.date_range("2025-01-01", periods=120, freq="D")
    frame = pd.DataFrame({
        "date": dates,
        "machine_id": [f"M-{i % 4}" for i in range(len(dates))],
        "sensor_signal": np.sin(np.arange(len(dates)) / 5),
        "failure_within_7d": (np.arange(len(dates)) % 4 < 2).astype(int),
    })

    results = rolling_origin_classification(
        frame, LogisticRegression(max_iter=500), "failure_within_7d",
        n_splits=3, min_train_fraction=0.5,
    )

    evaluated = [row for row in results if row["status"] == "evaluated"]
    assert len(evaluated) == 3
    assert all(row["pr_auc"] is not None for row in evaluated)
    assert evaluated[0]["train_rows"] < evaluated[1]["train_rows"] < evaluated[2]["train_rows"]


def test_classification_subgroups_handle_non_contiguous_indices_and_single_class():
    frame = pd.DataFrame({
        "plant_id": ["P1", "P1", "P2", "P2"],
        "machine_type_id": ["CNC", "CNC", "Pump", "Pump"],
    }, index=[10, 20, 30, 40])
    result = classification_subgroup_metrics(
        frame, np.array([0, 1, 0, 0]), np.array([0.1, 0.8, 0.2, 0.3]),
        group_columns=("plant_id",), min_group_size=2,
    )

    assert result["plant_id"][0]["group"] == "P1"
    assert result["plant_id"][0]["roc_auc"] == 1.0
    assert result["plant_id"][1]["roc_auc"] is None
    assert result["plant_id"][1]["status"] == "single_class_auc_unavailable"


def test_rul_subgroups_report_event_only_error_and_censoring():
    frame = pd.DataFrame({
        "plant_id": ["P1", "P1", "P2", "P2"],
    }, index=[2, 4, 6, 8])
    result = rul_subgroup_metrics(
        frame,
        actual_days=np.array([10.0, 20.0, 30.0, 40.0]),
        predicted_days=np.array([12.0, 18.0, 50.0, 60.0]),
        event_observed=np.array([True, True, True, False]),
        group_columns=("plant_id",),
        min_event_rows=1,
    )

    assert result["plant_id"][0]["event_only_mae_days"] == 2.0
    assert result["plant_id"][1]["censored_rows"] == 1
    assert result["plant_id"][1]["event_rate"] == 0.5
