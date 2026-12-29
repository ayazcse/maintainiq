import pandas as pd
import pytest

from src.models.failure_prediction import build_feature_matrix, temporal_three_way_split


def test_temporal_three_way_split_keeps_dates_disjoint_and_ordered():
    dates = pd.date_range("2025-01-01", periods=100, freq="D")
    frame = pd.DataFrame({
        "date": dates.repeat(3),
        "machine_id": [f"M-{i % 3}" for i in range(len(dates) * 3)],
        "failure_within_7d": [i % 2 for i in range(len(dates) * 3)],
    })

    train, calibration, test, train_end, calibration_end = temporal_three_way_split(frame)

    assert not train.empty and not calibration.empty and not test.empty
    assert pd.to_datetime(train["date"]).max() == train_end
    assert pd.to_datetime(calibration["date"]).min() > train_end
    assert pd.to_datetime(calibration["date"]).max() == calibration_end
    assert pd.to_datetime(test["date"]).min() > calibration_end
    assert len(train) + len(calibration) + len(test) == len(frame)


def test_temporal_three_way_split_rejects_invalid_fractions():
    frame = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=10)})
    with pytest.raises(ValueError):
        temporal_three_way_split(frame, train_fraction=0.8, calibration_fraction=0.2)


def test_feature_imputation_is_fitted_on_training_partition_only():
    train = pd.DataFrame({
        "machine_id": ["A", "B", "C"],
        "date": pd.date_range("2025-01-01", periods=3),
        "sensor_value": [10.0, 20.0, None],
    })
    test = pd.DataFrame({
        "machine_id": ["D"],
        "date": [pd.Timestamp("2025-01-04")],
        "sensor_value": [None],
    })

    x_train, categories, medians = build_feature_matrix(train, return_imputation=True)
    x_test, _ = build_feature_matrix(
        test, encoder_categories=categories, imputation_values=medians
    )

    assert medians["sensor_value"] == 15.0
    assert x_test.iloc[0]["sensor_value"] == 15.0
