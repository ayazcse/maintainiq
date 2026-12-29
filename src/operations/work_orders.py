"""SQLite work-order state machine with immutable transition audit records.

This module stores simulated portfolio work orders. It is not connected to a
real CMMS, technician roster, inventory system, or maintenance execution feed.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.settings import PATHS

VALID_STATUSES = {
    "proposed", "approved", "assigned", "in_progress", "completed", "cancelled",
}
TRANSITIONS = {
    "proposed": {"approved", "cancelled"},
    "approved": {"assigned", "cancelled"},
    "assigned": {"in_progress", "cancelled"},
    "in_progress": {"completed", "cancelled"},
    "completed": set(),
    "cancelled": set(),
}


class WorkOrderNotFoundError(LookupError):
    pass


class InvalidWorkOrderTransitionError(ValueError):
    pass


class ActiveWorkOrderExistsError(ValueError):
    pass


def _database_path(db_path: str | Path | None = None) -> Path:
    path = Path(db_path) if db_path else PATHS.data_processed / "work_orders.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(_database_path(db_path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS work_orders (
            work_order_id INTEGER PRIMARY KEY AUTOINCREMENT,
            machine_id TEXT NOT NULL,
            title TEXT NOT NULL,
            action TEXT NOT NULL,
            priority TEXT NOT NULL CHECK(priority IN ('CRITICAL','HIGH','MEDIUM','LOW')),
            status TEXT NOT NULL DEFAULT 'proposed'
                CHECK(status IN ('proposed','approved','assigned','in_progress','completed','cancelled')),
            assigned_to TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_one_active_work_order_per_machine
            ON work_orders(machine_id)
            WHERE status NOT IN ('completed', 'cancelled');
        CREATE TABLE IF NOT EXISTS work_order_audit (
            audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
            work_order_id INTEGER NOT NULL,
            from_status TEXT,
            to_status TEXT NOT NULL,
            actor TEXT NOT NULL,
            reason TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(work_order_id) REFERENCES work_orders(work_order_id)
        );
        CREATE INDEX IF NOT EXISTS idx_work_order_audit_id
            ON work_order_audit(work_order_id, audit_id);
        """
    )
    return conn


def _record(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def create_work_order(
    *,
    machine_id: str,
    title: str,
    action: str,
    priority: str,
    actor: str,
    reason: str,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    machine_id, title, action = machine_id.strip(), title.strip(), action.strip()
    actor, reason = actor.strip(), reason.strip()
    priority = priority.upper().strip()
    if not all((machine_id, title, action, actor, reason)):
        raise ValueError("machine_id, title, action, actor, and reason are required.")
    if priority not in {"CRITICAL", "HIGH", "MEDIUM", "LOW"}:
        raise ValueError("priority must be CRITICAL, HIGH, MEDIUM, or LOW.")

    now = datetime.now(timezone.utc).isoformat()
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        cursor = conn.execute(
            """INSERT INTO work_orders
               (machine_id, title, action, priority, status, created_at, updated_at)
               VALUES (?, ?, ?, ?, 'proposed', ?, ?)""",
            (machine_id, title, action, priority, now, now),
        )
        work_order_id = cursor.lastrowid
        conn.execute(
            """INSERT INTO work_order_audit
               (work_order_id, from_status, to_status, actor, reason, created_at)
               VALUES (?, NULL, 'proposed', ?, ?, ?)""",
            (work_order_id, actor, reason, now),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM work_orders WHERE work_order_id = ?", (work_order_id,)
        ).fetchone()
        return _record(row) or {}
    except sqlite3.IntegrityError as exc:
        conn.rollback()
        if "idx_one_active_work_order_per_machine" in str(exc) or "UNIQUE constraint failed" in str(exc):
            raise ActiveWorkOrderExistsError(
                f"Machine {machine_id} already has an active work order."
            ) from exc
        raise
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def transition_work_order(
    work_order_id: int,
    *,
    to_status: str,
    actor: str,
    reason: str,
    assigned_to: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    target = to_status.strip().lower()
    actor, reason = actor.strip(), reason.strip()
    if target not in VALID_STATUSES:
        raise InvalidWorkOrderTransitionError(f"Unknown target status: {target}.")
    if not actor or not reason:
        raise ValueError("actor and reason are required for every transition.")
    if target == "assigned" and not (assigned_to and assigned_to.strip()):
        raise ValueError("assigned_to is required when moving a work order to assigned.")

    now = datetime.now(timezone.utc).isoformat()
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT * FROM work_orders WHERE work_order_id = ?", (work_order_id,)
        ).fetchone()
        if row is None:
            raise WorkOrderNotFoundError(f"Work order {work_order_id} not found.")
        current = row["status"]
        if target not in TRANSITIONS[current]:
            raise InvalidWorkOrderTransitionError(
                f"Transition from {current} to {target} is not allowed."
            )
        new_assignee = assigned_to.strip() if target == "assigned" and assigned_to else row["assigned_to"]
        conn.execute(
            "UPDATE work_orders SET status=?, assigned_to=?, updated_at=? WHERE work_order_id=?",
            (target, new_assignee, now, work_order_id),
        )
        conn.execute(
            """INSERT INTO work_order_audit
               (work_order_id, from_status, to_status, actor, reason, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (work_order_id, current, target, actor, reason, now),
        )
        conn.commit()
        updated = conn.execute(
            "SELECT * FROM work_orders WHERE work_order_id = ?", (work_order_id,)
        ).fetchone()
        return _record(updated) or {}
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_work_orders(
    *,
    status: str | None = None,
    limit: int = 100,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    if not 1 <= limit <= 1000:
        raise ValueError("limit must be between 1 and 1000.")
    conn = _connect(db_path)
    try:
        if status:
            status = status.strip().lower()
            if status not in VALID_STATUSES:
                raise ValueError(f"Unknown work-order status: {status}.")
            rows = conn.execute(
                "SELECT * FROM work_orders WHERE status=? ORDER BY updated_at DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM work_orders ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [_record(row) or {} for row in rows]
    finally:
        conn.close()


def work_order_audit(
    work_order_id: int,
    *,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    conn = _connect(db_path)
    try:
        exists = conn.execute(
            "SELECT 1 FROM work_orders WHERE work_order_id=?", (work_order_id,)
        ).fetchone()
        if exists is None:
            raise WorkOrderNotFoundError(f"Work order {work_order_id} not found.")
        rows = conn.execute(
            "SELECT * FROM work_order_audit WHERE work_order_id=? ORDER BY audit_id",
            (work_order_id,),
        ).fetchall()
        return [_record(row) or {} for row in rows]
    finally:
        conn.close()
