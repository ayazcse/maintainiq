from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2]))
from src.operations.work_orders import list_work_orders, work_order_audit  # noqa: E402

st.set_page_config(page_title="MaintainIQ — Work Orders", page_icon="🧰", layout="wide")

from app.ui import render_chrome, render_footer
render_chrome("Maintenance execution · simulated work orders")

st.title("🧰 Maintenance Work Orders")
st.caption(
    "Audited work-order lifecycle for portfolio demonstrations. These records do not represent "
    "real technician assignments or completed factory maintenance."
)

try:
    orders = list_work_orders(limit=500)
except Exception as exc:
    st.error(f"Could not load work orders: {exc}")
    st.stop()

frame = pd.DataFrame(orders)
if frame.empty:
    st.info(
        "No work orders exist yet. Create one from a machine recommendation through the "
        "protected API endpoint POST /work-orders/from-recommendation/{machine_id}."
    )
    render_footer()
    st.stop()

counts = frame["status"].value_counts()
columns = st.columns(4)
for index, status in enumerate(["proposed", "approved", "assigned", "in_progress"]):
    columns[index].metric(status.replace("_", " ").title(), int(counts.get(status, 0)))

st.subheader("Work-order register")
visible = [
    col for col in [
        "work_order_id", "machine_id", "title", "priority", "status",
        "assigned_to", "action", "created_at", "updated_at",
    ] if col in frame.columns
]
st.dataframe(frame[visible], width="stretch", hide_index=True)

st.subheader("Transition audit")
order_ids = frame["work_order_id"].astype(int).tolist()
selected_id = st.selectbox("Select work order", order_ids)
try:
    audit = pd.DataFrame(work_order_audit(int(selected_id)))
    if not audit.empty:
        st.dataframe(audit, width="stretch", hide_index=True)
    else:
        st.info("No transition history is available.")
except Exception as exc:
    st.error(f"Could not load audit history: {exc}")

st.warning(
    "The state machine enforces proposed → approved → assigned → in progress → completed, "
    "with cancellation paths and immutable audit entries. It is a local SQLite demo, not a "
    "connected CMMS; the database is ephemeral on hosts without persistent storage."
)

render_footer()
