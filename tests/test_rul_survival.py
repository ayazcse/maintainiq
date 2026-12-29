import numpy as np
import pandas as pd
import pytest

from src.forecasting.rul_estimation import (
    RUL_CAP_DAYS,
    build_survival_targets,
    harrell_concordance_index,
    temporal_split_three_way,
)


def test_survival_targets_keep_events_and_right_censor_non_events():
    end = pd.Timestamp("2025-04-30")
    frame = pd.DataFrame({
        "date": pd.to_datetime(["2025-04-01", "2025-01-01", "2025-04-20", "2025-04-30", "2025-04-01"]),
        "days_to_next_failure": [12.0, 90.0, np.nan, np.nan, 45.0],
        "machine_id": ["A", "B", "C", "D", "E"],
    })

    result = build_survival_targets(frame, end).set_index("machine_id")

    assert result.loc["A", "rul_event_observed"]
    assert result.loc["A", "rul_lower_bound"] == 12.0
    assert result.loc["A", "rul_upper_bound"] == 12.0

    # An event beyond the cap is right-censored at the cap, not treated as
    # an exact 60-day event.
    assert not result.loc["B", "rul_event_observed"]
    assert result.loc["B", "rul_lower_bound"] == RUL_CAP_DAYS
    assert np.isinf(result.loc["B", "rul_upper_bound"])

    # A future failure timestamp beyond the available observation window
    # is not an observed event, even when it falls inside the 60-day horizon.
    assert not result.loc["B", "rul_event_observed"]

    # Failure is forecast within 60 days but occurs after this row's
    # actual observation window; it must be censored at 29 days.
    assert not result.loc["E", "rul_event_observed"]
    assert result.loc["E", "rul_lower_bound"] == 29.0
    assert np.isinf(result.loc["E", "rul_upper_bound"])

    # No future event: censor at the end of the available observation window.
    assert not result.loc["C", "rul_event_observed"]
    assert result.loc["C", "rul_lower_bound"] == 10.0
    assert np.isinf(result.loc["C", "rul_upper_bound"])

    # No follow-up contributes no survival exposure and is excluded.
    assert "D" not in result.index


def test_survival_targets_reject_non_positive_cap():
    frame = pd.DataFrame({
        "date": [pd.Timestamp("2025-01-01")],
        "days_to_next_failure": [3.0],
    })
    with pytest.raises(ValueError):
        build_survival_targets(frame, pd.Timestamp("2025-01-10"), cap_days=0)


def test_temporal_rul_split_is_strictly_chronological():
    dates = pd.date_range("2025-01-01", periods=100, freq="D")
    frame = pd.DataFrame({"date": dates, "rul_lower_bound": np.arange(1, 101)})

    train, validation, test, train_end, validation_end = temporal_split_three_way(frame)

    assert train["date"].max() == train_end
    assert validation["date"].min() > train_end
    assert validation["date"].max() == validation_end
    assert test["date"].min() > validation_end
    assert len(train) + len(validation) + len(test) == len(frame)


def test_harrell_c_index_rewards_correct_event_ranking():
    observed_time = np.array([2.0, 5.0, 8.0])
    event_observed = np.array([True, True, False])
    correctly_ranked = np.array([2.0, 5.0, 9.0])
    reversed_ranked = np.array([9.0, 5.0, 2.0])

    assert harrell_concordance_index(observed_time, event_observed, correctly_ranked) == 1.0
    assert harrell_concordance_index(observed_time, event_observed, reversed_ranked) == 0.0
