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

import sys
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS  # noqa: E402
from src.llm.analyst import ask as llm_ask  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402
from src.api.dashboard import router as dashboard_router  # noqa: E402

log = get_logger("api.main")
app = FastAPI(
    title="MaintainIQ API",
    description="AI-Powered Predictive Maintenance & Industrial Operations Intelligence Platform — Nova Manufacturing Group",
    version="1.0.0",
)
app.include_router(dashboard_router)


def _csv(name: str) -> pd.DataFrame:
    path = PATHS.reports / name
    if not path.exists():
        raise HTTPException(status_code=503, detail=f"{name} not found — run the pipeline first (scripts/run_pipeline.py).")
    return pd.read_csv(path)


def _json_records(frame: pd.DataFrame) -> list[dict]:
    """Convert tabular data to strict-JSON-safe records; non-finite values become null."""
    clean = frame.replace([float("inf"), float("-inf")], float("nan")).astype(object)
    clean = clean.where(pd.notna(clean), None)
    records = clean.to_dict(orient="records")
    for row in records:
        for key, value in row.items():
            if hasattr(value, "item"):
                row[key] = value.item()
    return records


class AskRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok", "service": "MaintainIQ API"}


@app.get("/kpis")
def kpis():
    impact = _csv("business_impact.csv")
    recs = _csv("maintenance_recommendations.csv")
    fail = pd.read_parquet(PATHS.data_synthetic / "fact_failures.parquet")
    maint = pd.read_parquet(PATHS.data_synthetic / "fact_maintenance.parquet")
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
                   criticality: Optional[str] = None, limit: int = Query(50, le=300)):
    df = pd.read_parquet(PATHS.data_synthetic / "dim_machine.parquet")
    if plant_id:
        df = df[df.plant_id == plant_id]
    if machine_type_id:
        df = df[df.machine_type_id == machine_type_id]
    if criticality:
        df = df[df.criticality == criticality.upper()]
    return _json_records(df.head(limit))


@app.get("/machines/high-risk")
def high_risk_machines(limit: int = Query(20, le=300)):
    df = _csv("maintenance_recommendations.csv")
    top = df.sort_values("composite_urgency_score", ascending=False).head(limit)
    return _json_records(top)


@app.get("/machines/{machine_id}")
def machine_detail(machine_id: str):
    machines = pd.read_parquet(PATHS.data_synthetic / "dim_machine.parquet")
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
def predictions(limit: int = Query(100, le=300)):
    df = _csv("maintenance_recommendations.csv")
    return _json_records(df[["machine_id", "failure_probability", "health_score", "health_band", "priority"]].head(limit))


@app.get("/anomalies")
def anomalies(limit: int = Query(50, le=1000)):
    path = PATHS.data_processed / "anomalies_daily.parquet"
    if not path.exists():
        raise HTTPException(status_code=503, detail="anomalies_daily.parquet not found — run the pipeline first.")
    df = pd.read_parquet(path)
    top = df.sort_values("multivariate_anomaly_score", ascending=False).head(limit)
    top = top.copy()
    top["date"] = top["date"].astype(str)
    return _json_records(top[["machine_id", "date", "univariate_anomaly_score", "multivariate_anomaly_score",
                              "severity", "contributing_signals"]])


@app.get("/maintenance/priorities")
def maintenance_priorities(limit: int = Query(20, le=300)):
    df = _csv("maintenance_recommendations.csv")
    top = df.sort_values("intervention_priority_rank").head(limit)
    return _json_records(top[["intervention_priority_rank", "machine_id", "priority", "action",
                              "expected_failure_impact_inr", "scheduled_today"]])


@app.get("/failures")
def failures(machine_id: Optional[str] = None, limit: int = Query(50, le=2000)):
    df = pd.read_parquet(PATHS.data_synthetic / "fact_failures.parquet")
    if machine_id:
        df = df[df.machine_id == machine_id]
    df = df.sort_values("timestamp", ascending=False).head(limit).copy()
    df["timestamp"] = df["timestamp"].astype(str)
    return _json_records(df)



@app.post("/ai/diagnostics")
def ai_diagnostics():
    """Run an end-to-end AI analyst diagnostic against current fleet analytics."""
    from src.llm.analyst import run_diagnostics
    return run_diagnostics()


@app.post("/ask")
def ask_analyst(req: AskRequest):
    result = llm_ask(req.question)
    return {"question": result["question"], "mode": result["mode"], "route": result["route"], "answer": result["answer"]}


if __name__ == "__main__":
    import uvicorn
    from config.settings import API
    uvicorn.run("src.api.main:app", host=API.host, port=API.port, reload=False)
