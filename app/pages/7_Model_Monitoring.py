from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS  # noqa: E402
from data_access import pipeline_ready  # noqa: E402

st.set_page_config(page_title="MaintainIQ — Model Monitoring", page_icon="📡", layout="wide")

from app.ui import render_chrome, render_footer
render_chrome("Model monitoring · historical drift")

st.title("📡 Feature Distribution Monitoring")
st.caption(
    "Retrospective comparison of the early synthetic training window against the latest "
    "synthetic observation window. This detects feature-distribution shifts, not model "
    "performance degradation."
)

report_path = PATHS.reports / "drift_report.json"
if not pipeline_ready() or not report_path.is_file():
    st.error("Historical drift report is unavailable. Run scripts/run_pipeline.py first.")
    st.stop()

report = json.loads(report_path.read_text(encoding="utf-8"))
summary = report.get("summary", {})
a, b, c, d = st.columns(4)
a.metric("Stable features", summary.get("stable", 0))
b.metric("Warnings", summary.get("warning", 0))
c.metric("High shifts", summary.get("high_shift", 0))
d.metric("Insufficient samples", summary.get("insufficient_sample", 0))

st.caption(
    f"Reference: {report.get('reference_rows', 0):,} rows through {report.get('reference_date_end', '—')} · "
    f"Current: {report.get('current_rows', 0):,} rows from {report.get('current_date_start', '—')}."
)

features = pd.DataFrame(report.get("features", []))
if not features.empty:
    order = {"high_shift": 0, "warning": 1, "stable": 2, "insufficient_sample": 3}
    features["_order"] = features["status"].map(order).fillna(4)
    features = features.sort_values(["_order", "psi"], ascending=[True, False]).drop(columns="_order")
    st.dataframe(features, width="stretch", hide_index=True)
else:
    st.info("No eligible numeric features were found for the comparison.")

st.warning(
    "PSI/KS and missingness differences are descriptive signals. A shifted feature does not "
    "prove that the model is less accurate. Performance drift requires fresh labelled outcomes "
    "and a separate evaluation against the model's reference metrics."
)
with st.expander("Method and thresholds"):
    st.json(report.get("thresholds", {}))
    st.write(report.get("interpretation", ""))

render_footer()
