from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2]))
from data_access import load_csv, load_parquet, pipeline_ready  # noqa: E402

st.set_page_config(page_title="MaintainIQ — Machine Monitoring", page_icon="🔧", layout="wide")

from app.ui import render_chrome, render_footer
render_chrome("Machine monitoring")

st.title("🔧 Machine Monitoring")

if not pipeline_ready():
    st.error("Pipeline outputs not found. Run the pipeline first.")
    st.stop()

recs = load_csv("maintenance_recommendations.csv")
machines = load_parquet("dim_machine")

# ---- filters -----------------------------------------------------------
col1, col2, col3 = st.columns(3)
plant_filter = col1.multiselect("Plant", sorted(machines["plant_id"].unique()))
type_filter = col2.multiselect("Machine Type", sorted(machines["machine_type_id"].unique()))
search = col3.text_input("Search machine ID")

filtered = recs.copy()
if plant_filter:
    filtered = filtered[filtered["plant_id"].isin(plant_filter)]
if type_filter:
    filtered = filtered[filtered["machine_type_id"].isin(type_filter)]
if search:
    filtered = filtered[filtered["machine_id"].str.contains(search.upper())]

st.dataframe(
    filtered[["machine_id", "machine_type_id", "plant_id", "criticality", "health_score",
              "health_band", "failure_probability", "priority"]].sort_values("health_score"),
    width='stretch', hide_index=True, height=320,
)

st.divider()
st.subheader("Machine Drill-Down")
machine_id = st.selectbox("Select a machine", sorted(machines["machine_id"].unique()))

if machine_id:
    features = load_parquet("features_daily", source="processed")
    anomalies = load_parquet("anomalies_daily", source="processed")
    m_feat = features[features.machine_id == machine_id].sort_values("date").tail(120)
    m_anom = anomalies[anomalies.machine_id == machine_id].sort_values("date").tail(120)
    rec_row = recs[recs.machine_id == machine_id]

    if not rec_row.empty:
        r = rec_row.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Health Score", f"{r['health_score']:.1f}", r["health_band"])
        c2.metric("Failure Probability (7d)", f"{r['failure_probability']:.1%}")
        c3.metric("Priority", r["priority"])
        c4.metric("Expected Impact", f"₹{r['expected_failure_impact_inr']:,.0f}")

    tab1, tab2, tab3 = st.tabs(["Sensor Trends", "Anomaly Score", "Maintenance History"])
    with tab1:
        sensor_cols = [c for c in ["vibration_mm_s_mean", "temperature_c_mean", "power_kw_mean",
                                    "rotational_speed_rpm_mean"] if c in m_feat.columns]
        for col in sensor_cols:
            fig = px.line(m_feat, x="date", y=[col, f"{col}_roll21d"], title=col.replace("_mean", ""))
            fig.update_layout(height=250, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, width='stretch')
    with tab2:
        if not m_anom.empty:
            fig = px.line(m_anom, x="date", y="multivariate_anomaly_score", title="Multivariate Anomaly Score")
            fig.add_hline(y=75, line_dash="dash", line_color="red")
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, width='stretch')
        else:
            st.write("No anomaly data for this machine.")
    with tab3:
        maint = load_parquet("fact_maintenance")
        m_maint = maint[maint.machine_id == machine_id].sort_values("timestamp", ascending=False)
        st.dataframe(m_maint[["timestamp", "maintenance_type_id", "reason", "outcome",
                               "parts_cost", "labor_cost"]], width='stretch', hide_index=True)

render_footer()
