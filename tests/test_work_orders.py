import pytest

from src.operations.work_orders import (
    ActiveWorkOrderExistsError,
    InvalidWorkOrderTransitionError,
    WorkOrderNotFoundError,
    create_work_order,
    list_work_orders,
    transition_work_order,
    work_order_audit,
)


def create(db):
    return create_work_order(
        machine_id="M-0001",
        title="Inspect vibration anomaly",
        action="Inspect bearing and verify vibration sensor.",
        priority="HIGH",
        actor="planner",
        reason="Synthetic demo recommendation",
        db_path=db,
    )


def test_work_order_lifecycle_and_audit_trail(tmp_path):
    db = tmp_path / "orders.sqlite3"
    order = create(db)
    order_id = order["work_order_id"]
    assert order["status"] == "proposed"

    approved = transition_work_order(
        order_id, to_status="approved", actor="supervisor",
        reason="Approved for simulated execution.", db_path=db,
    )
    assert approved["status"] == "approved"

    assigned = transition_work_order(
        order_id, to_status="assigned", actor="supervisor",
        reason="Assign to demo technician.", assigned_to="tech-01", db_path=db,
    )
    assert assigned["assigned_to"] == "tech-01"

    transition_work_order(
        order_id, to_status="in_progress", actor="tech-01",
        reason="Work started in simulation.", db_path=db,
    )
    completed = transition_work_order(
        order_id, to_status="completed", actor="tech-01",
        reason="Simulated inspection completed.", db_path=db,
    )
    assert completed["status"] == "completed"

    audit = work_order_audit(order_id, db_path=db)
    assert [row["to_status"] for row in audit] == [
        "proposed", "approved", "assigned", "in_progress", "completed"
    ]
    assert len(list_work_orders(status="completed", db_path=db)) == 1


def test_work_order_rejects_invalid_transitions_and_missing_assignee(tmp_path):
    db = tmp_path / "orders.sqlite3"
    order = create(db)
    with pytest.raises(InvalidWorkOrderTransitionError):
        transition_work_order(
            order["work_order_id"], to_status="completed",
            actor="planner", reason="Skip required steps.", db_path=db,
        )
    with pytest.raises(ValueError, match="assigned_to"):
        transition_work_order(
            order["work_order_id"], to_status="assigned",
            actor="planner", reason="Assign work.", db_path=db,
        )


def test_only_one_active_work_order_per_machine(tmp_path):
    db = tmp_path / "orders.sqlite3"
    create(db)
    with pytest.raises(ActiveWorkOrderExistsError):
        create(db)


def test_completed_work_order_allows_new_order_for_same_machine(tmp_path):
    db = tmp_path / "orders.sqlite3"
    order = create(db)
    order_id = order["work_order_id"]
    transition_work_order(
        order_id, to_status="cancelled", actor="planner",
        reason="Superseded by a newer plan.", db_path=db,
    )
    second = create(db)
    assert second["work_order_id"] != order_id


def test_unknown_order_and_invalid_filters_raise(tmp_path):
    db = tmp_path / "orders.sqlite3"
    with pytest.raises(WorkOrderNotFoundError):
        work_order_audit(999, db_path=db)
    with pytest.raises(ValueError):
        list_work_orders(status="started", db_path=db)
    with pytest.raises(ValueError):
        list_work_orders(limit=0, db_path=db)
