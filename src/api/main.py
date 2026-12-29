"""
MaintainIQ REST API.

Run locally:
    uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload

All endpoints read from the pre-computed reports/ artifacts and the
warehouse DB (not by retraining models on every request) — the same
production pattern used by the Streamlit app. Run the pipeline
(scripts/run_pipeline.py) before starting the API.
"""
from __future__ import annotations

import json
import math
import os
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, Header, HTTPException, Query, UploadFile
from pydantic import BaseModel, ConfigDict, Field, field_validator

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS  # noqa: E402
from src.llm.analyst import ask as llm_ask  # noqa: E402
from src.scenario.digital_twin import evaluate_machine_scenario  # noqa: E402
from src.llm.manual_library import (  # noqa: E402
    MAX_DOCUMENT_BYTES, ingest_document, list_documents, search_manuals,
)
from src.operations.work_orders import (  # noqa: E402
    ActiveWorkOrderExistsError, InvalidWorkOrderTransitionError,
    WorkOrderNotFoundError, create_work_order, list_work_orders,
    transition_work_order, work_order_audit,
)
from src.ingestion.telemetry import (  # noqa: E402
    ALLOWED_SENSORS, IdempotencyConflictError, QueueFullError,
    enqueue_event, list_alerts, process_pending_events, queue_status,
)
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("api.main")
app = FastAPI(
    title="MaintainIQ API",
    description="AI-Powered Predictive Maintenance & Industrial Operations Intelligence Platform — Nova Manufacturing Group",
    version="1.0.0",
)


def _csv(name: str) -> pd.DataFrame:
    path = PATHS.reports / name
    if not path.exists():
        raise HTTPException(status_code=503, detail=f"{name} not found — run the pipeline first (scripts/run_pipeline.py).")
    return pd.read_csv(path)


class TelemetryIngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1, max_length=128)
    machine_id: str = Field(min_length=1, max_length=64)
    timestamp: datetime
    readings: dict[str, float] = Field(min_length=1, max_length=6)

    @field_validator("timestamp")
    @classmethod
    def timestamp_is_utc_aware(cls, value: datetime) -> datetime:
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)

    @field_validator("readings")
    @classmethod
    def validate_readings(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("at least one sensor reading is required")
        unknown = set(value) - ALLOWED_SENSORS
        if unknown:
            raise ValueError(f"unsupported sensor fields: {', '.join(sorted(unknown))}")
        if any(not math.isfinite(number) for number in value.values()):
            raise ValueError("sensor values must be finite numbers")
        return value


class ManualQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def manual_question_must_contain_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must contain non-whitespace text")
        return value


class WorkOrderCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    machine_id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=3, max_length=160)
    action: str = Field(min_length=3, max_length=1000)
    priority: str = Field(pattern="^(CRITICAL|HIGH|MEDIUM|LOW)$")
    actor: str = Field(min_length=1, max_length=80)
    reason: str = Field(min_length=3, max_length=500)


class WorkOrderFromRecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor: str = Field(min_length=1, max_length=80)
    reason: str = Field(min_length=3, max_length=500)


class WorkOrderTransitionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    to_status: str = Field(min_length=3, max_length=20)
    actor: str = Field(min_length=1, max_length=80)
    reason: str = Field(min_length=3, max_length=500)
    assigned_to: str | None = Field(default=None, max_length=80)


class ScenarioRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    machine_id: str = Field(min_length=1, max_length=64)
    delta_vibration_mm_s: float = Field(default=0.0, ge=-5.0, le=10.0)
    delta_temperature_c: float = Field(default=0.0, ge=-30.0, le=60.0)
    delta_load_percent: float = Field(default=0.0, ge=-50.0, le=50.0)
    delta_hours_run: float = Field(default=0.0, ge=-24.0, le=24.0)


    @field_validator(
        "delta_vibration_mm_s", "delta_temperature_c",
        "delta_load_percent", "delta_hours_run",
    )
    @classmethod
    def scenario_values_must_be_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("scenario adjustments must be finite numbers")
        return value


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3, max_length=1000)

    @field_validator("question")
    @classmethod
    def question_must_contain_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must contain non-whitespace text")
        return value


def _parquet(name: str, directory: Path | None = None) -> pd.DataFrame:
    root = directory or PATHS.data_synthetic
    path = root / f"{name}.parquet"
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"{path.name} not found — run the pipeline first (scripts/run_pipeline.py).",
        )
    return pd.read_parquet(path)


def _require_action_token(expected_env: str, supplied: str | None) -> None:
    expected = os.getenv(expected_env, "")
    production = os.getenv("ENVIRONMENT", "development").strip().lower() == "production"
    if not expected and production:
        raise HTTPException(
            status_code=503,
            detail=f"{expected_env} must be configured before enabling this protected action.",
        )
    if expected and (not supplied or not secrets.compare_digest(expected, supplied)):
        raise HTTPException(status_code=401, detail="Invalid or missing telemetry token.")


def _required_artifacts() -> list[Path]:
    return [
        PATHS.reports / "business_impact.csv",
        PATHS.reports / "maintenance_recommendations.csv",
        PATHS.data_synthetic / "dim_machine.parquet",
        PATHS.data_synthetic / "fact_failures.parquet",
        PATHS.data_synthetic / "fact_maintenance.parquet",
        PATHS.data_processed / "anomalies_daily.parquet",
        PATHS.reports / "drift_report.json",
        PATHS.reports / "scenario_economics.csv",
        PATHS.models / "failure_model.pkl",
        PATHS.models / "rul_model.pkl",
    ]


@app.get("/health")
def health():
    """Liveness probe: the API process is running."""
    return {"status": "ok", "service": "MaintainIQ API"}


@app.get("/ready")
def readiness():
    """Readiness probe: all artifacts required by the read API are present."""
    missing = [path.name for path in _required_artifacts() if not path.is_file()]
    if missing:
        raise HTTPException(
            status_code=503,
            detail={"status": "not_ready", "missing_artifacts": missing},
        )
    return {"status": "ready", "service": "MaintainIQ API"}


@app.get("/kpis")
def kpis():
    impact = _csv("business_impact.csv")
    recs = _csv("maintenance_recommendations.csv")
    fail = _parquet("fact_failures")
    maint = _parquet("fact_maintenance")
    return {
        "total_machines": int(len(impact)),
        "avg_health_score": round(float(impact["health_score"].mean()), 1),
        "machines_at_risk": int((recs["priority"].isin(["HIGH", "CRITICAL"])).sum()),
        "total_failures_ytd": int(len(fail)),
        "total_downtime_hours": round(float(fail["downtime_hours"].sum()), 1),
        "total_maintenance_cost_inr": round(float((maint["parts_cost"] + maint["labor_cost"]).sum()), 0),
        "total_expected_financial_exposure_inr": round(float(impact["expected_failure_impact_inr"].sum()), 0),
    }


@app.get("/machines")
def list_machines(plant_id: Optional[str] = None, machine_type_id: Optional[str] = None,
                   criticality: Optional[str] = None, limit: int = Query(50, ge=1, le=300)):
    df = _parquet("dim_machine")
    if plant_id:
        df = df[df.plant_id == plant_id]
    if machine_type_id:
        df = df[df.machine_type_id == machine_type_id]
    if criticality:
        df = df[df.criticality == criticality.upper()]
    return df.head(limit).to_dict("records")


@app.get("/machines/high-risk")
def high_risk_machines(limit: int = Query(20, ge=1, le=300)):
    df = _csv("maintenance_recommendations.csv")
    top = df.sort_values("composite_urgency_score", ascending=False).head(limit)
    return top.to_dict("records")


@app.get("/machines/{machine_id}")
def machine_detail(machine_id: str):
    machines = _parquet("dim_machine")
    row = machines[machines.machine_id == machine_id]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"Machine {machine_id} not found.")
    detail = row.to_dict("records")[0]

    recs = _csv("maintenance_recommendations.csv")
    rec_row = recs[recs.machine_id == machine_id]
    if not rec_row.empty:
        detail.update({
            "health_score": float(rec_row.iloc[0]["health_score"]),
            "health_band": rec_row.iloc[0]["health_band"],
            "failure_probability": float(rec_row.iloc[0]["failure_probability"]),
            "priority": rec_row.iloc[0]["priority"],
            "recommended_action": rec_row.iloc[0]["action"],
            "expected_failure_impact_inr": float(rec_row.iloc[0]["expected_failure_impact_inr"]),
        })
    return detail


@app.get("/predictions")
def predictions(limit: int = Query(100, ge=1, le=300)):
    df = _csv("maintenance_recommendations.csv")
    return df[["machine_id", "failure_probability", "health_score", "health_band", "priority"]].head(limit).to_dict("records")


@app.get("/anomalies")
def anomalies(limit: int = Query(50, ge=1, le=1000)):
    path = PATHS.data_processed / "anomalies_daily.parquet"
    if not path.is_file():
        raise HTTPException(status_code=503, detail="anomalies_daily.parquet not found — run the pipeline first.")
    df = pd.read_parquet(path)
    top = df.sort_values("multivariate_anomaly_score", ascending=False).head(limit)
    top = top.copy()
    top["date"] = top["date"].astype(str)
    return top[["machine_id", "date", "univariate_anomaly_score", "multivariate_anomaly_score",
                "severity", "contributing_signals"]].to_dict("records")


@app.get("/maintenance/priorities")
def maintenance_priorities(limit: int = Query(20, ge=1, le=300)):
    df = _csv("maintenance_recommendations.csv")
    top = df.sort_values("intervention_priority_rank").head(limit)
    return top[["intervention_priority_rank", "machine_id", "priority", "action",
                "expected_failure_impact_inr", "scheduled_today"]].to_dict("records")


@app.get("/failures")
def failures(machine_id: Optional[str] = None, limit: int = Query(50, ge=1, le=2000)):
    df = _parquet("fact_failures")
    if machine_id:
        df = df[df.machine_id == machine_id]
    df = df.sort_values("timestamp", ascending=False).head(limit).copy()
    df["timestamp"] = df["timestamp"].astype(str)
    return df.to_dict("records")


@app.get("/monitoring/drift")
def historical_drift_report():
    """Return retrospective feature-distribution diagnostics, not performance drift."""
    path = PATHS.reports / "drift_report.json"
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail="drift_report.json not found — run scripts/run_pipeline.py first.",
        )
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/telemetry/ingest", status_code=202)
def ingest_telemetry(
    req: TelemetryIngestRequest,
    x_telemetry_ingest_token: str | None = Header(default=None),
):
    """Accept one idempotent sensor event into the bounded local demo queue."""
    _require_action_token("TELEMETRY_INGEST_TOKEN", x_telemetry_ingest_token)
    machines = _parquet("dim_machine")
    if not (machines["machine_id"].astype(str) == req.machine_id).any():
        raise HTTPException(status_code=404, detail=f"Machine {req.machine_id} not found.")
    event = req.model_dump()
    try:
        result = enqueue_event(event)
    except QueueFullError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except IdempotencyConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return result


@app.post("/telemetry/process")
def process_telemetry(
    batch_size: int = Query(100, ge=1, le=1000),
    x_telemetry_admin_token: str | None = Header(default=None),
):
    """Consume a bounded batch and create illustrative rule-based alerts."""
    _require_action_token("TELEMETRY_ADMIN_TOKEN", x_telemetry_admin_token)
    return process_pending_events(batch_size=batch_size)


@app.get("/telemetry/status")
def telemetry_status():
    return queue_status()


@app.get("/telemetry/alerts")
def telemetry_alerts(limit: int = Query(100, ge=1, le=1000)):
    return list_alerts(limit=limit)


@app.get("/documents")
def get_manual_documents():
    return list_documents()


@app.post("/documents", status_code=201)
async def upload_manual_document(
    file: UploadFile = File(...),
    x_maintainiq_admin_token: str | None = Header(default=None),
):
    _require_action_token("MAINTAINIQ_ADMIN_TOKEN", x_maintainiq_admin_token)
    filename = file.filename or ""
    content = await file.read(MAX_DOCUMENT_BYTES + 1)
    await file.close()
    try:
        return ingest_document(filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ask/manual")
def ask_manual(req: ManualQueryRequest):
    try:
        return search_manuals(req.question, top_k=req.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/work-orders")
def get_work_orders(
    status: str | None = None,
    limit: int = Query(100, ge=1, le=1000),
):
    try:
        return list_work_orders(status=status, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/work-orders")
def post_work_order(
    req: WorkOrderCreateRequest,
    x_maintainiq_admin_token: str | None = Header(default=None),
):
    _require_action_token("MAINTAINIQ_ADMIN_TOKEN", x_maintainiq_admin_token)
    machines = _parquet("dim_machine")
    if not (machines["machine_id"].astype(str) == req.machine_id).any():
        raise HTTPException(status_code=404, detail=f"Machine {req.machine_id} not found.")
    try:
        return create_work_order(
            machine_id=req.machine_id,
            title=req.title,
            action=req.action,
            priority=req.priority,
            actor=req.actor,
            reason=req.reason,
        )
    except ActiveWorkOrderExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/work-orders/from-recommendation/{machine_id}")
def create_recommended_work_order(
    machine_id: str,
    req: WorkOrderFromRecommendationRequest,
    x_maintainiq_admin_token: str | None = Header(default=None),
):
    _require_action_token("MAINTAINIQ_ADMIN_TOKEN", x_maintainiq_admin_token)
    recommendations = _csv("maintenance_recommendations.csv")
    row = recommendations[recommendations["machine_id"].astype(str) == machine_id]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"No recommendation exists for machine {machine_id}.")
    recommendation = row.iloc[0]
    try:
        return create_work_order(
            machine_id=machine_id,
            title=f"Maintenance intervention for {machine_id}",
            action=str(recommendation["action"]),
            priority=str(recommendation["priority"]),
            actor=req.actor,
            reason=req.reason,
        )
    except ActiveWorkOrderExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.patch("/work-orders/{work_order_id}/transition")
def patch_work_order_transition(
    work_order_id: int,
    req: WorkOrderTransitionRequest,
    x_maintainiq_admin_token: str | None = Header(default=None),
):
    _require_action_token("MAINTAINIQ_ADMIN_TOKEN", x_maintainiq_admin_token)
    try:
        return transition_work_order(
            work_order_id,
            to_status=req.to_status,
            actor=req.actor,
            reason=req.reason,
            assigned_to=req.assigned_to,
        )
    except WorkOrderNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (InvalidWorkOrderTransitionError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/work-orders/{work_order_id}/audit")
def get_work_order_audit(work_order_id: int):
    try:
        return work_order_audit(work_order_id)
    except WorkOrderNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/scenarios/economics")
def scenario_economics(limit: int = Query(100, ge=1, le=1000)):
    """Return illustrative intervention-effectiveness sensitivity by machine."""
    report = _csv("scenario_economics.csv")
    return report.head(limit).to_dict("records")


@app.post("/scenarios/evaluate")
def evaluate_scenario(
    req: ScenarioRequest,
    x_maintainiq_analyst_token: str | None = Header(default=None),
):
    _require_action_token("MAINTAINIQ_ANALYST_TOKEN", x_maintainiq_analyst_token)
    deltas = {
        "delta_vibration_mm_s": req.delta_vibration_mm_s,
        "delta_temperature_c": req.delta_temperature_c,
        "delta_load_percent": req.delta_load_percent,
        "delta_hours_run": req.delta_hours_run,
    }
    try:
        return evaluate_machine_scenario(req.machine_id, deltas)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/ask")
def ask_analyst(
    req: AskRequest,
    x_maintainiq_analyst_token: str | None = Header(default=None),
):
    _require_action_token("MAINTAINIQ_ANALYST_TOKEN", x_maintainiq_analyst_token)
    result = llm_ask(req.question)
    return {"question": result["question"], "mode": result["mode"], "route": result["route"], "answer": result["answer"]}


if __name__ == "__main__":
    import uvicorn
    from config.settings import API
    uvicorn.run("src.api.main:app", host=API.host, port=API.port, reload=False)
