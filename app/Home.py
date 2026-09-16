"""
MaintainIQ — AI-Powered Predictive Maintenance & Industrial Operations
Intelligence Platform. Streamlit entrypoint (Executive Overview page).

Run:
    streamlit run app/Home.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1]))
from data_access import load_csv, load_parquet, pipeline_ready  # noqa: E402

st.set_page_config(page_title="MaintainIQ — Executive Overview", page_icon="🏭", layout="wide")

st.title("🏭 MaintainIQ")
st.caption("AI-Powered Predictive Maintenance & Industrial Operations Intelligence — Nova Manufacturing Group")

if not pipeline_ready():
    st.error(
        "Pipeline outputs not found. Run `python scripts/run_pipeline.py` "
        "(or the individual stages under `src/`) before launching the app."
    )
    st.stop()

impact = load_csv("business_impact.csv")
recs = load_csv("maintenance_recommendations.csv")
fail = load_parquet("fact_failures")
maint = load_parquet("fact_maintenance")
machines = load_parquet("dim_machine")
plants = load_parquet("dim_plant")

# ---------------------------------------------------------------- KPI row
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Fleet Avg Health Score", f"{impact['health_score'].mean():.1f} / 100")
c2.metric("Machines At Risk (HIGH/CRITICAL)", int(recs["priority"].isin(["HIGH", "CRITICAL"]).sum()))
c3.metric("Total Failures (2y)", f"{len(fail):,}")
c4.metric("Total Downtime (hrs)", f"{fail['downtime_hours'].sum():,.0f}")
c5.metric("Total Maintenance Cost", f"₹{(maint['parts_cost']+maint['labor_cost']).sum():,.0f}")
c6.metric("Est. Financial Exposure", f"₹{impact['expected_failure_impact_inr'].sum():,.0f}")

st.divider()

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Failure Trend (monthly, fleet-wide)")
    f = fail.copy()
    f["month"] = f["timestamp"].dt.to_period("M").astype(str)
    trend = f.groupby("month").size().reset_index(name="failures")
    fig = px.line(trend, x="month", y="failures", markers=True)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width='stretch')

with col2:
    st.subheader("Machine Health Distribution")
    dist = recs["health_band"].value_counts().reindex(["Healthy", "Watch", "At Risk", "Critical"]).fillna(0)
    fig = px.pie(values=dist.values, names=dist.index, hole=0.5,
                 color=dist.index,
                 color_discrete_map={"Healthy": "#2ca02c", "Watch": "#ffbf00", "At Risk": "#ff7f0e", "Critical": "#d62728"})
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width='stretch')

col3, col4 = st.columns(2)
with col3:
    st.subheader("Plant Comparison — Downtime Hours")
    f2 = fail.merge(machines[["machine_id", "plant_id"]], on="machine_id", how="left")
    f2 = f2.merge(plants[["plant_id", "plant_name"]], on="plant_id", how="left")
    by_plant = f2.groupby("plant_name")["downtime_hours"].sum().sort_values(ascending=False).reset_index()
    fig = px.bar(by_plant, x="plant_name", y="downtime_hours", color="plant_name")
    fig.update_layout(height=320, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width='stretch')

with col4:
    st.subheader("Maintenance Cost by Type")
    m = maint.copy()
    m["total_cost"] = m["parts_cost"] + m["labor_cost"]
    by_type = m.groupby("maintenance_type_id")["total_cost"].sum().sort_values(ascending=False).reset_index()
    fig = px.bar(by_type, x="maintenance_type_id", y="total_cost", color="maintenance_type_id")
    fig.update_layout(height=320, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width='stretch')

st.subheader("Top Critical Machines")
top = recs.sort_values("composite_urgency_score", ascending=False).head(10)
st.dataframe(
    top[["machine_id", "machine_type_id", "plant_id", "criticality", "health_score", "health_band",
         "failure_probability", "priority", "expected_failure_impact_inr"]],
    width='stretch', hide_index=True,
)

st.info("Use the sidebar to navigate to Machine Monitoring, Predictive Maintenance, Failure Analysis, "
        "Maintenance Planning, and the AI Analyst.")
