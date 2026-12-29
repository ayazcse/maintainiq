"""Small, bounded SQLite queue for simulated or adapter-provided telemetry.

This is a single-process portfolio/demo queue, not a distributed broker. It
provides durable idempotency within the local filesystem, bounded pending
work, and deterministic rule-based alert generation. On ephemeral hosts the
queue is ephemeral unless a persistent disk is mounted.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.settings import PATHS

ALLOWED_SENSORS = {
    "vibration_mm_s",
    "temperature_c",
    "pressure_bar",
    "rotational_speed_rpm",
    "acoustic_db",
    "power_kw",
}

# Illustrative guardrails for the synthetic demo only; replace with asset-
# specific limits from approved OEM manuals before any real-world use.
DEFAULT_RULE_LIMITS = {
    "vibration_mm_s": {"max": 7.1},
    "temperature_c": {"max": 85.0},
    "pressure_bar": {"min": 0.5, "max": 20.0},
    "rotational_speed_rpm": {"min": 100.0, "max": 10000.0},
    "acoustic_db": {"max": 100.0},
    "power_kw": {"max": 500.0},
}


class QueueFullError(RuntimeError):
    """Raised when the bounded pending queue has reached capacity."""


class IdempotencyConflictError(RuntimeError):
    """Raised when an event ID is reused for a different payload."""


def _database_path(db_path: str | Path | None = None) -> Path:
    path = Path(db_path) if db_path else PATHS.data_processed / "telemetry_queue.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(_database_path(db_path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS telemetry_events (
            event_id TEXT PRIMARY KEY,
            machine_id TEXT NOT NULL,
            event_timestamp TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            payload_hash TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'processed')),
            received_at TEXT NOT NULL,
            processed_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_telemetry_status_received
            ON telemetry_events(status, received_at);
        CREATE TABLE IF NOT EXISTS telemetry_alerts (
            alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT NOT NULL UNIQUE REFERENCES telemetry_events(event_id),
            machine_id TEXT NOT NULL,
            event_timestamp TEXT NOT NULL,
            severity TEXT NOT NULL,
            signals_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    return conn


def _canonical_payload(event: dict[str, Any]) -> tuple[str, str]:
    payload = json.dumps(event, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False)
    return payload, hashlib.sha256(payload.encode("utf-8")).hexdigest()


def enqueue_event(
    event: dict[str, Any],
    *,
    db_path: str | Path | None = None,
    max_pending: int | None = None,
) -> dict[str, Any]:
    """Insert an event once. Replays with the same ID and payload are harmless."""
    event_id = str(event["event_id"]).strip()
    machine_id = str(event["machine_id"]).strip()
    readings = event["readings"]
    if not event_id or not machine_id:
        raise ValueError("event_id and machine_id must be non-empty.")
    if not isinstance(readings, dict) or not readings:
        raise ValueError("readings must be a non-empty object.")
    unknown = set(readings) - ALLOWED_SENSORS
    if unknown:
        raise ValueError(f"Unsupported sensor fields: {', '.join(sorted(unknown))}.")
    for name, value in readings.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"Sensor value for {name} must be a finite number.")

    timestamp = event["timestamp"]
    if not isinstance(timestamp, datetime):
        timestamp = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    else:
        timestamp = timestamp.astimezone(timezone.utc)
    timestamp = timestamp.isoformat()

    normalized = {
        "event_id": event_id,
        "machine_id": machine_id,
        "timestamp": timestamp,
        "readings": {key: float(value) for key, value in sorted(readings.items())},
    }
    payload_json, payload_hash = _canonical_payload(normalized)
    limit = int(os.getenv("TELEMETRY_QUEUE_MAX_PENDING", "5000")) if max_pending is None else int(max_pending)
    if limit < 1:
        raise ValueError("max_pending must be at least 1.")

    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            "SELECT payload_hash FROM telemetry_events WHERE event_id = ?", (event_id,)
        ).fetchone()
        if existing:
            if existing["payload_hash"] != payload_hash:
                raise IdempotencyConflictError(
                    "event_id already exists with a different payload."
                )
            conn.commit()
            return {"event_id": event_id, "duplicate": True, "status": "already_received"}

        pending = conn.execute(
            "SELECT COUNT(*) AS n FROM telemetry_events WHERE status = 'pending'"
        ).fetchone()["n"]
        if pending >= limit:
            raise QueueFullError(f"Telemetry queue is full ({limit} pending events).")

        conn.execute(
            """INSERT INTO telemetry_events
               (event_id, machine_id, event_timestamp, payload_json, payload_hash, received_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                event_id, machine_id, timestamp, payload_json, payload_hash,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()
        return {"event_id": event_id, "duplicate": False, "status": "queued"}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def process_pending_events(
    *,
    db_path: str | Path | None = None,
    batch_size: int = 100,
    rule_limits: dict[str, dict[str, float]] | None = None,
) -> dict[str, int]:
    """Consume one bounded batch and persist deterministic threshold alerts."""
    if batch_size < 1 or batch_size > 1000:
        raise ValueError("batch_size must be between 1 and 1000.")
    limits = rule_limits or DEFAULT_RULE_LIMITS
    conn = _connect(db_path)
    processed = 0
    alerts_created = 0
    try:
        conn.execute("BEGIN IMMEDIATE")
        rows = conn.execute(
            """SELECT event_id, machine_id, event_timestamp, payload_json
               FROM telemetry_events WHERE status = 'pending'
               ORDER BY received_at, event_id LIMIT ?""",
            (batch_size,),
        ).fetchall()
        now = datetime.now(timezone.utc).isoformat()
        for row in rows:
            payload = json.loads(row["payload_json"])
            signals = []
            for sensor, value in payload["readings"].items():
                rule = limits.get(sensor, {})
                if ("min" in rule and value < rule["min"]) or ("max" in rule and value > rule["max"]):
                    signals.append({
                        "sensor": sensor,
                        "value": value,
                        "min": rule.get("min"),
                        "max": rule.get("max"),
                    })
            conn.execute(
                "UPDATE telemetry_events SET status='processed', processed_at=? WHERE event_id=?",
                (now, row["event_id"]),
            )
            processed += 1
            if signals:
                severity = "critical" if len(signals) >= 2 else "warning"
                conn.execute(
                    """INSERT OR IGNORE INTO telemetry_alerts
                       (event_id, machine_id, event_timestamp, severity, signals_json, created_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        row["event_id"], row["machine_id"], row["event_timestamp"],
                        severity, json.dumps(signals, sort_keys=True), now,
                    ),
                )
                alerts_created += 1
        conn.commit()
        return {"processed": processed, "alerts_created": alerts_created}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def queue_status(db_path: str | Path | None = None) -> dict[str, Any]:
    conn = _connect(db_path)
    try:
        counts = {
            row["status"]: int(row["n"])
            for row in conn.execute(
                "SELECT status, COUNT(*) AS n FROM telemetry_events GROUP BY status"
            ).fetchall()
        }
        latest = conn.execute(
            "SELECT MAX(received_at) AS last_received_at FROM telemetry_events"
        ).fetchone()["last_received_at"]
        alert_count = conn.execute("SELECT COUNT(*) AS n FROM telemetry_alerts").fetchone()["n"]
        return {
            "pending": counts.get("pending", 0),
            "processed": counts.get("processed", 0),
            "alerts": int(alert_count),
            "last_received_at": latest,
        }
    finally:
        conn.close()


def list_alerts(
    *,
    db_path: str | Path | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    if limit < 1 or limit > 1000:
        raise ValueError("limit must be between 1 and 1000.")
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            """SELECT alert_id, event_id, machine_id, event_timestamp,
                      severity, signals_json, created_at
               FROM telemetry_alerts ORDER BY alert_id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [
            {
                "alert_id": row["alert_id"],
                "event_id": row["event_id"],
                "machine_id": row["machine_id"],
                "event_timestamp": row["event_timestamp"],
                "severity": row["severity"],
                "signals": json.loads(row["signals_json"]),
                "created_at": row["created_at"],
                "classification": "rule_based_demo_alert",
            }
            for row in rows
        ]
    finally:
        conn.close()
