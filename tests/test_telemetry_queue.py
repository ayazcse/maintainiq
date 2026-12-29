from datetime import datetime, timezone

import pytest

from src.ingestion.telemetry import (
    IdempotencyConflictError,
    QueueFullError,
    enqueue_event,
    list_alerts,
    process_pending_events,
    queue_status,
)


def event(event_id="evt-1", readings=None):
    return {
        "event_id": event_id,
        "machine_id": "M-0001",
        "timestamp": datetime(2025, 1, 1, tzinfo=timezone.utc),
        "readings": readings or {"vibration_mm_s": 3.2},
    }


def test_enqueue_is_idempotent_for_same_payload(tmp_path):
    db = tmp_path / "queue.sqlite3"
    first = enqueue_event(event(), db_path=db)
    replay = enqueue_event(event(), db_path=db)

    assert first == {"event_id": "evt-1", "duplicate": False, "status": "queued"}
    assert replay == {"event_id": "evt-1", "duplicate": True, "status": "already_received"}
    assert queue_status(db_path=db)["pending"] == 1


def test_reusing_event_id_with_different_payload_is_conflict(tmp_path):
    db = tmp_path / "queue.sqlite3"
    enqueue_event(event(), db_path=db)

    with pytest.raises(IdempotencyConflictError):
        enqueue_event(event(readings={"vibration_mm_s": 8.0}), db_path=db)


def test_queue_is_bounded(tmp_path):
    db = tmp_path / "queue.sqlite3"
    enqueue_event(event("evt-1"), db_path=db, max_pending=1)

    with pytest.raises(QueueFullError):
        enqueue_event(event("evt-2"), db_path=db, max_pending=1)


def test_consumer_marks_events_and_creates_rule_based_alerts(tmp_path):
    db = tmp_path / "queue.sqlite3"
    enqueue_event(event("normal", {"vibration_mm_s": 3.0}), db_path=db)
    enqueue_event(
        event("warning", {"vibration_mm_s": 8.0}),
        db_path=db,
    )
    enqueue_event(
        event("critical", {"vibration_mm_s": 8.0, "temperature_c": 95.0}),
        db_path=db,
    )

    result = process_pending_events(db_path=db, batch_size=2)
    assert result == {"processed": 2, "alerts_created": 1}
    assert queue_status(db_path=db)["pending"] == 1

    result = process_pending_events(db_path=db, batch_size=10)
    assert result == {"processed": 1, "alerts_created": 1}
    status = queue_status(db_path=db)
    assert status["pending"] == 0
    assert status["processed"] == 3
    assert status["alerts"] == 2

    alerts = list_alerts(db_path=db)
    assert alerts[0]["severity"] == "critical"
    assert alerts[0]["classification"] == "rule_based_demo_alert"
    assert len(alerts[0]["signals"]) == 2


def test_invalid_sensor_name_and_non_finite_values_are_rejected(tmp_path):
    db = tmp_path / "queue.sqlite3"
    with pytest.raises(ValueError, match="Unsupported sensor"):
        enqueue_event(event(readings={"secret_sensor": 2.0}), db_path=db)
    with pytest.raises(ValueError, match="finite number"):
        enqueue_event(event(readings={"vibration_mm_s": float("nan")}), db_path=db)


def test_naive_timestamps_are_explicitly_normalized_to_utc(tmp_path):
    db = tmp_path / "queue.sqlite3"
    payload = event()
    payload["timestamp"] = datetime(2025, 1, 1)
    enqueue_event(payload, db_path=db)

    assert queue_status(db_path=db)["pending"] == 1


def test_invalid_batch_and_alert_limits_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        process_pending_events(db_path=tmp_path / "queue.sqlite3", batch_size=0)
    with pytest.raises(ValueError):
        list_alerts(db_path=tmp_path / "queue.sqlite3", limit=1001)
