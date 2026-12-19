from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2]))
from data_access import load_csv, load_parquet, pipeline_ready  # noqa: E402

st.set_page_config(page_title="MaintainIQ — Maintenance Planning", page_icon="🗓️", layout="wide")

from app.ui import render_chrome, render_footer
render_chrome("Maintenance planning")

st.title("🗓️ Maintenance Planning")

if not pipeline_ready():
    st.error("Pipeline outputs not found. Run the pipeline first.")
    st.stop()

recs = load_csv("maintenance_recommendations.csv")
schedule = load_csv("optimized_schedule.csv")
maint = load_parquet("fact_maintenance")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Preventive vs Corrective/Emergency Split")
    m = maint.copy()
    m["bucket"] = m["maintenance_type_id"].map(
        lambda t: "Preventive" if t == "PREVENTIVE" else ("Inspection" if t == "PREDICTIVE_INSPECTION" else "Corrective/Emergency")
    )
    counts = m["bucket"].value_counts()
    fig = px.pie(values=counts.values, names=counts.index, hole=0.5)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width='stretch')

with col2:
    st.subheader("Maintenance Backlog (Priority Queue)")
    dist = recs["priority"].value_counts().reindex(["CRITICAL", "HIGH", "MEDIUM", "LOW"]).fillna(0)
    fig = px.bar(x=dist.index, y=dist.values, color=dist.index,
                 color_discrete_map={"CRITICAL": "#d62728", "HIGH": "#ff7f0e", "MEDIUM": "#ffbf00", "LOW": "#2ca02c"})
    fig.update_layout(height=320, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width='stretch')

st.divider()
st.subheader("Today's Optimized Schedule (capacity-constrained)")
st.caption("Knapsack optimizer maximizing total potential avoided loss under a fixed daily technician capacity — "
           "see docs/ml_methodology.md for the comparison against naive urgency-rank scheduling.")
if not schedule.empty:
    scheduled_today = schedule[schedule["optimized_schedule_today"] == True]  # noqa: E712
    st.dataframe(
        scheduled_today[["machine_id", "machine_type_id", "plant_id", "priority", "potential_avoided_loss_inr"]],
        width='stretch', hide_index=True,
    )
    st.metric("Total Potential Avoided Loss (today's schedule)",
              f"₹{scheduled_today['potential_avoided_loss_inr'].sum():,.0f}")
else:
    st.info("Run `python -m src.optimization.scheduler` to generate the optimized schedule.")

st.subheader("Full Maintenance Priority Queue")
st.dataframe(
    recs.sort_values("intervention_priority_rank")[
        ["intervention_priority_rank", "machine_id", "machine_type_id", "plant_id", "priority",
         "action", "expected_failure_impact_inr", "scheduled_today"]
    ], width='stretch', hide_index=True, height=420,
)

render_footer()
