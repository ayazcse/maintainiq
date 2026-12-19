from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2]))
from data_access import load_parquet, pipeline_ready  # noqa: E402

st.set_page_config(page_title="MaintainIQ — Failure Analysis", page_icon="⚠️", layout="wide")

from app.ui import render_chrome, render_footer
render_chrome("Failure analysis")

st.title("⚠️ Failure Analysis")

if not pipeline_ready():
    st.error("Pipeline outputs not found. Run the pipeline first.")
    st.stop()

fail = load_parquet("fact_failures")
machines = load_parquet("dim_machine")
maint = load_parquet("fact_maintenance")
failure_types = load_parquet("dim_failure_type")

f = fail.merge(machines[["machine_id", "machine_type_id", "plant_id", "criticality"]], on="machine_id", how="left")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Failures", f"{len(f):,}")
c2.metric("Avg Downtime / Failure", f"{f['downtime_hours'].mean():.1f} hrs")
c3.metric("Total Production Loss", f"{f['production_loss_units'].sum():,.0f} units")
c4.metric("Most Common Failure Type", f["failure_type_id"].value_counts().idxmax())

col1, col2 = st.columns(2)
with col1:
    st.subheader("Failure Types (Pareto)")
    counts = f["failure_type_id"].value_counts().reset_index()
    counts.columns = ["failure_type_id", "count"]
    counts["cumulative_pct"] = 100 * counts["count"].cumsum() / counts["count"].sum()
    fig = px.bar(counts, x="failure_type_id", y="count")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), xaxis_tickangle=-40)
    st.plotly_chart(fig, width='stretch')

with col2:
    st.subheader("Severity Distribution")
    sev = f["severity"].value_counts().reindex(["MINOR", "MODERATE", "MAJOR", "CRITICAL"]).fillna(0)
    fig = px.bar(x=sev.index, y=sev.values, color=sev.index,
                 color_discrete_map={"MINOR": "#2ca02c", "MODERATE": "#ffbf00", "MAJOR": "#ff7f0e", "CRITICAL": "#d62728"})
    fig.update_layout(height=380, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width='stretch')

st.subheader("Downtime Impact by Machine Type")
by_type = f.groupby("machine_type_id").agg(
    n_failures=("failure_id", "count"), total_downtime=("downtime_hours", "sum"),
    total_production_loss=("production_loss_units", "sum")
).reset_index().sort_values("total_downtime", ascending=False)
st.dataframe(by_type, width='stretch', hide_index=True)

st.subheader("Failure Trend Over Time")
f["month"] = f["timestamp"].dt.to_period("M").astype(str)
trend = f.groupby(["month", "severity"]).size().reset_index(name="count")
fig = px.bar(trend, x="month", y="count", color="severity",
             color_discrete_map={"MINOR": "#2ca02c", "MODERATE": "#ffbf00", "MAJOR": "#ff7f0e", "CRITICAL": "#d62728"})
fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig, width='stretch')

render_footer()
