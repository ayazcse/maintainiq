from datetime import datetime, timezone

from src.ingestion.telemetry_simulator import generate_events


def test_simulator_is_reproducible_for_same_seed():
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    first = generate_events(["M-1", "M-2"], count=10, seed=7, start_at=start)
    second = generate_events(["M-1", "M-2"], count=10, seed=7, start_at=start)

    assert first == second
    assert len(first) == 10
    assert all(event["machine_id"] in {"M-1", "M-2"} for event in first)


def test_simulator_injects_known_demo_anomalies():
    events = generate_events(
        ["M-1"], count=51, seed=42,
        start_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
    )

    assert events[0]["readings"]["vibration_mm_s"] > 7.1
    assert events[0]["readings"]["temperature_c"] > 85.0
    assert events[25]["readings"]["vibration_mm_s"] > 7.1


def test_simulator_rejects_invalid_inputs():
    import pytest

    with pytest.raises(ValueError):
        generate_events([], count=1)
    with pytest.raises(ValueError):
        generate_events(["M-1"], count=0)
