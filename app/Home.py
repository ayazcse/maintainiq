"""MaintainIQ — Executive operations overview."""
import os
import subprocess
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1]))
from data_access import load_csv, load_parquet, pipeline_ready
from config.settings import PATHS
st.set_page_config(page_title="MaintainIQ — Operations Overview", page_icon="🏭", layout="wide")
from app.ui import render_chrome, render_footer
render_chrome("Operations overview")

st.markdown('<div class="miq-kicker">Industrial operations command center</div><div class="miq-hero">Keep critical assets healthy.<br><span style="color:#b494ff">Plan maintenance before failure.</span></div><div class="miq-copy">A fleet-wide view of machine health, failure exposure, downtime and maintenance priorities across Nova Manufacturing Group.</div>',unsafe_allow_html=True)
st.caption("Portfolio demonstration · Nova Manufacturing Group and all operational records are simulated.")
def ensure_pipeline_data() -> bool:
    """Generate ignored analytics artifacts on first cloud launch when absent."""
    required_outputs = [
        PATHS.reports / "maintenance_recommendations.csv",
        PATHS.reports / "business_impact.csv",
        PATHS.reports / "optimized_schedule.csv",
        PATHS.data_synthetic / "fact_failures.parquet",
        PATHS.data_synthetic / "fact_maintenance.parquet",
        PATHS.data_synthetic / "dim_machine.parquet",
        PATHS.data_synthetic / "dim_plant.parquet",
    ]
    if pipeline_ready() and all(path.is_file() for path in required_outputs):
        return True
    if os.getenv("AUTO_RUN_PIPELINE", "true").strip().lower() not in {"1", "true", "yes"}:
        st.error("Pipeline outputs are missing. Enable AUTO_RUN_PIPELINE or run scripts/run_pipeline.py.")
        return False

    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "LOKY_MAX_CPU_COUNT": "1",
    })
    try:
        with st.spinner("Preparing the simulated factory dataset for the first launch. This can take several minutes..."):
            result = subprocess.run(
                [sys.executable, "scripts/run_pipeline.py"],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=1800,
                check=False,
            )
    except subprocess.TimeoutExpired:
        st.error("The first-run data pipeline exceeded its 30-minute limit. Check hosting resources and pipeline logs.")
        return False
    except OSError as exc:
        st.error(f"Could not start the first-run data pipeline: {exc}")
        return False

    if result.returncode != 0:
        st.error("The first-run data pipeline failed. Partial or stale results will not be displayed.")
        details = (result.stderr or result.stdout or "No pipeline output captured.")[-6000:]
        st.code(details)
        return False
    return pipeline_ready() and all(path.is_file() for path in required_outputs)


if not ensure_pipeline_data():
    st.stop()

impact=load_csv("business_impact.csv"); recs=load_csv("maintenance_recommendations.csv")
fail=load_parquet("fact_failures"); maint=load_parquet("fact_maintenance")
machines=load_parquet("dim_machine"); plants=load_parquet("dim_plant")
required={"priority","health_score","health_band","failure_probability","machine_id"}
if recs.empty or not required.issubset(recs.columns):
    st.error("Maintenance recommendation output is incomplete. Re-run the pipeline and inspect the reports folder.")
    st.stop()

def total(s): return float(pd.to_numeric(s,errors="coerce").fillna(0).sum())
def avg(df,col,default=0):
    if df.empty or col not in df: return default
    x=pd.to_numeric(df[col],errors="coerce").dropna()
    return float(x.mean()) if not x.empty else default
def money(v):
    v=float(v)
    return f"₹{v/1e7:.2f} Cr" if abs(v)>=1e7 else (f"₹{v/1e5:.1f} L" if abs(v)>=1e5 else f"₹{v:,.0f}")

high=int(recs.priority.astype(str).str.upper().isin(["HIGH","CRITICAL"]).sum())
health=avg(impact,"health_score",avg(recs,"health_score"))
downtime=total(fail.downtime_hours) if "downtime_hours" in fail else 0
spend=total(maint.parts_cost)+total(maint.labor_cost) if {"parts_cost","labor_cost"}.issubset(maint.columns) else 0
exposure=total(impact.expected_failure_impact_inr) if "expected_failure_impact_inr" in impact else 0

st.subheader("Fleet health at a glance")
a,b,c,d=st.columns(4)
a.metric("Fleet average health",f"{health:.1f} / 100")
b.metric("Machines at high / critical risk",f"{high:,}")
c.metric("Recorded failures",f"{len(fail):,}")
d.metric("Total downtime",f"{downtime:,.0f} hrs")
e,f,g=st.columns(3)
e.metric("Maintenance spend",money(spend))
f.metric("Estimated failure exposure",money(exposure))
g.metric("Machines in fleet",f"{len(machines):,}")

st.divider()
left,right=st.columns([1.65,1],gap="large")
with left:
    st.subheader("Fleet failure trend")
    st.caption("Recorded failures by month across the simulated fleet.")
    if not fail.empty and "timestamp" in fail:
        x=fail.copy(); x["timestamp"]=pd.to_datetime(x.timestamp,errors="coerce"); x=x.dropna(subset=["timestamp"])
        if not x.empty:
            x["month"]=x.timestamp.dt.to_period("M").astype(str)
            by_month=x.groupby("month").size().reset_index(name="failures")
            fig=px.area(by_month,x="month",y="failures",markers=True)
            fig.update_traces(line={"color":"#A78BFA","width":2.5},fillcolor="rgba(139,92,246,.18)")
            fig.update_layout(height=320,margin=dict(l=8,r=8,t=15,b=8),xaxis_title=None,yaxis_title="Failures")
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})
        else: st.info("Failure timestamps are unavailable for this run.")
    else: st.info("Failure history is unavailable.")
with right:
    st.subheader("Machine health distribution")
    st.caption("Current model-assigned health bands.")
    if "health_band" in recs:
        order=["Healthy","Watch","At Risk","Critical"]; dist=recs.health_band.astype(str).value_counts()
        dist=dist.reindex([v for v in order if v in dist.index])
        if not dist.empty:
            fig=px.pie(values=dist.values,names=dist.index,hole=.68,color=dist.index,color_discrete_map={"Healthy":"#8B5CF6","Watch":"#C4B5FD","At Risk":"#F59E0B","Critical":"#EF4444"})
            fig.update_traces(textposition="inside",textinfo="percent")
            fig.update_layout(height=320,margin=dict(l=8,r=8,t=15,b=8),legend_title=None)
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})
        else: st.info("No health-band values are available.")
    else: st.info("Health-band data is unavailable.")

st.divider()
left,right=st.columns(2,gap="large")
with left:
    st.subheader("Downtime by plant")
    st.caption("Where lost production time is concentrated.")
    if not fail.empty and not machines.empty and not plants.empty and "downtime_hours" in fail:
        keys=[c for c in ["machine_id","plant_id"] if c in machines]
        if len(keys)==2 and {"plant_id","plant_name"}.issubset(plants.columns):
            detail=fail.merge(machines[keys],on="machine_id",how="left").merge(plants[["plant_id","plant_name"]],on="plant_id",how="left")
            byplant=detail.groupby("plant_name",dropna=True).downtime_hours.sum().sort_values(ascending=True)
            if not byplant.empty: st.bar_chart(byplant,horizontal=True,color="#8B5CF6")
            else: st.info("No plant downtime totals are available.")
        else: st.info("Plant mapping columns are unavailable.")
    else: st.info("Plant downtime data is unavailable.")
with right:
    st.subheader("Maintenance cost by type")
    st.caption("Parts and labour cost by maintenance activity.")
    need={"parts_cost","labor_cost","maintenance_type_id"}
    if not maint.empty and need.issubset(maint.columns):
        costs=maint.copy()
        costs["total_cost"]=pd.to_numeric(costs.parts_cost,errors="coerce").fillna(0)+pd.to_numeric(costs.labor_cost,errors="coerce").fillna(0)
        bytype=costs.groupby("maintenance_type_id").total_cost.sum().sort_values(ascending=False)
        if not bytype.empty: st.bar_chart(bytype,color="#A78BFA")
        else: st.info("No maintenance cost totals are available.")
    else: st.info("Maintenance cost data is unavailable.")

st.divider()
st.subheader("Machines needing attention")
st.caption("Priority-ranked list from the existing decision engine.")
sortcol="composite_urgency_score" if "composite_urgency_score" in recs else "failure_probability"
top=recs.sort_values(sortcol,ascending=False).head(8)
visible=[c for c in ["machine_id","machine_type_id","plant_id","criticality","health_score","health_band","failure_probability","priority","expected_failure_impact_inr"] if c in top]
if visible: st.dataframe(top[visible],width="stretch",hide_index=True)
else: st.info("No priority machine details are available.")
st.page_link("app/pages/4_Maintenance_Planning.py",label="Open maintenance planning",icon=":material/arrow_forward:")
render_footer()
