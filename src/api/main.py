"""MaintainIQ REST API over pre-computed analytics artifacts."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import create_engine, text

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import DB, PATHS  # noqa: E402
from src.llm.analyst import ask as llm_ask  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402
from src.api.dashboard import router as dashboard_router  # noqa: E402

log = get_logger("api.main")
app = FastAPI(
    title="MaintainIQ API",
    description="Predictive maintenance and industrial operations analytics API. Dataset is synthetic.",
    version="1.1.0",
)
app.include_router(dashboard_router)

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)


def _csv(name: str) -> pd.DataFrame:
    path = PATHS.reports / name
    if not path.is_file():
        raise HTTPException(status_code=503, detail=f"{name} not found — run the pipeline first.")
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=503, detail=f"{name} is unreadable — rerun the pipeline.") from exc


def _json_records(frame: pd.DataFrame) -> list[dict]:
    """Return records safe for strict JSON serialization (NaN/Infinity -> null)."""
    clean = frame.replace([float("inf"), float("-inf")], float("nan")).astype(object)
    clean = clean.where(pd.notna(clean), None)
    records = clean.to_dict(orient="records")
    for row in records:
        for key, value in row.items():
            if hasattr(value, "item"):
                row[key] = value.item()
    return records


def _parquet(name: str, directory: Path | None = None) -> pd.DataFrame:
    path = (directory or PATHS.data_synthetic) / name
    if not path.is_file():
        raise HTTPException(status_code=503, detail=f"{name} not found — run the pipeline first.")
    try:
        return pd.read_parquet(path)
    except (OSError, ValueError, ImportError) as exc:
        raise HTTPException(status_code=503, detail=f"{name} is unreadable — rerun the pipeline.") from exc


def _database_ready() -> bool:
    engine = None
    try:
        engine = create_engine(DB.sqlalchemy_url, pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        log.warning("Database health check failed: %s", exc)
        return False
    finally:
        if engine is not None:
            engine.dispose()


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must contain non-whitespace text")
        return value


@app.get("/health")
def health():
    db_ok = _database_ready()
    reports_ok = (PATHS.reports / "maintenance_recommendations.csv").is_file()
    data_ok = (PATHS.data_synthetic / "dim_machine.parquet").is_file()
    return {
        "status": "ok" if (db_ok and reports_ok and data_ok) else "degraded",
        "database_connected": db_ok,
        "reports_present": reports_ok,
        "synthetic_data_present": data_ok,
    }


@app.get("/kpis")
def kpis():
    impact = _csv("business_impact.csv")
    recs = _csv("maintenance_recommendations.csv")
    fail = _parquet("fact_failures.parquet")
    maint = _parquet("fact_maintenance.parquet")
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
def list_machines(
    plant_id: Optional[str] = Query(None, max_length=64),
    machine_type_id: Optional[str] = Query(None, max_length=64),
    criticality: Optional[str] = Query(None, max_length=16),
    limit: int = Query(50, ge=1, le=300),
):
    df = _parquet("dim_machine.parquet")
    if plant_id:
        df = df[df.plant_id == plant_id.strip()]
    if machine_type_id:
        df = df[df.machine_type_id == machine_type_id.strip()]
    if criticality:
        df = df[df.criticality == criticality.strip().upper()]
    return _json_records(df.head(limit))


@app.get("/machines/high-risk")
def high_risk_machines(limit: int = Query(20, ge=1, le=300)):
    df = _csv("maintenance_recommendations.csv")
    top = df.sort_values("composite_urgency_score", ascending=False).head(limit)
    return _json_records(top)


@app.get("/machines/{machine_id}")
def machine_detail(machine_id: str):
    machine_id = machine_id.strip()
    if not machine_id or len(machine_id) > 64:
        raise HTTPException(status_code=422, detail="machine_id must contain 1–64 characters")
    machines = _parquet("dim_machine.parquet")
    row = machines[machines.machine_id == machine_id]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"Machine {machine_id} not found.")
    detail = _json_records(row)[0]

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
    return _json_records(df[["machine_id", "failure_probability", "health_score", "health_band", "priority"]].head(limit))


@app.get("/anomalies")
def anomalies(limit: int = Query(50, ge=1, le=1000)):
    df = _parquet("anomalies_daily.parquet", PATHS.data_processed)
    top = df.sort_values("multivariate_anomaly_score", ascending=False).head(limit).copy()
    top["date"] = top["date"].astype(str)
    return _json_records(top[["machine_id", "date", "univariate_anomaly_score", "multivariate_anomaly_score",
                              "severity", "contributing_signals"]])


@app.get("/maintenance/priorities")
def maintenance_priorities(limit: int = Query(20, ge=1, le=300)):
    df = _csv("maintenance_recommendations.csv")
    top = df.sort_values("intervention_priority_rank").head(limit)
    return _json_records(top[["intervention_priority_rank", "machine_id", "priority", "action",
                              "expected_failure_impact_inr", "scheduled_today"]])


@app.get("/failures")
def failures(machine_id: Optional[str] = Query(None, max_length=64), limit: int = Query(50, ge=1, le=2000)):
    df = _parquet("fact_failures.parquet")
    if machine_id:
        df = df[df.machine_id == machine_id.strip()]
    df = df.sort_values("timestamp", ascending=False).head(limit).copy()
    df["timestamp"] = df["timestamp"].astype(str)
    return _json_records(df)


@app.post("/ask")
def ask_analyst(req: AskRequest):
    result = llm_ask(req.question)
    return {"question": result["question"], "mode": result["mode"], "route": result["route"], "answer": result["answer"]}


if __name__ == "__main__":
    import uvicorn
    from config.settings import API

    uvicorn.run("src.api.main:app", host=API.host, port=API.port, reload=False)
