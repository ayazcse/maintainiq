from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS  # noqa: E402
from data_access import load_parquet, pipeline_ready  # noqa: E402
from src.scenario.digital_twin import evaluate_machine_scenario  # noqa: E402

st.set_page_config(page_title="MaintainIQ — Digital Twin", page_icon="🧪", layout="wide")

from app.ui import render_chrome, render_footer
render_chrome("Digital twin · what-if scenarios")

st.title("🧪 Machine What-if Simulator")
st.caption(
    "Change the latest machine-day sensor and operating conditions, then compare the persisted "
    "classifier's calibrated score. This is model sensitivity analysis, not a causal forecast "
    "or a physics-based digital twin."
)

if not pipeline_ready():
    st.error("Pipeline outputs not found. Run the full pipeline first.")
    st.stop()
if not (PATHS.models / "failure_model.pkl").is_file():
    st.error("The MaintainIQ 2.0 classifier artifact is missing. Run the full pipeline first.")
    st.stop()

machines = load_parquet("dim_machine")
if machines.empty:
    st.error("Machine master data is unavailable.")
    st.stop()

machine_ids = machines["machine_id"].astype(str).tolist()
machine_id = st.selectbox("Select machine", machine_ids)
selected = machines[machines["machine_id"].astype(str) == machine_id].iloc[0]
st.caption(
    f"{selected.get('machine_type_id', 'Unknown type')} · "
    f"{selected.get('plant_id', 'Unknown plant')} · "
    f"Criticality: {selected.get('criticality', 'Unknown')}"
)

st.subheader("Scenario adjustments")
left, right = st.columns(2)
with left:
    vibration = st.slider("Vibration change (mm/s)", -5.0, 10.0, 0.0, 0.1)
    temperature = st.slider("Temperature change (°C)", -30.0, 60.0, 0.0, 0.5)
with right:
    load = st.slider("Average load change (percentage points)", -50.0, 50.0, 0.0, 1.0)
    hours = st.slider("Operating hours change (hours/day)", -24.0, 24.0, 0.0, 0.5)

if st.button("Evaluate scenario", type="primary", width="stretch"):
    deltas = {
        "delta_vibration_mm_s": vibration,
        "delta_temperature_c": temperature,
        "delta_load_percent": load,
        "delta_hours_run": hours,
    }
    try:
        with st.spinner("Rebuilding rolling features and scoring the scenario..."):
            result = evaluate_machine_scenario(machine_id, deltas)
        st.session_state["maintainiq_scenario_result"] = result
    except Exception as exc:
        st.error(f"Scenario could not be evaluated: {exc}")

result = st.session_state.get("maintainiq_scenario_result")
if result and result.get("machine_id") == machine_id:
    st.divider()
    st.subheader("Scenario result")
    a, b, c = st.columns(3)
    a.metric("Baseline 7-day failure probability", f"{result['baseline_failure_probability']:.2%}")
    b.metric("Scenario 7-day failure probability", f"{result['scenario_failure_probability']:.2%}")
    c.metric("Model score change", f"{result['change_percentage_points']:+.2f} pp")
    st.caption(f"Snapshot date: {result['snapshot_date']}")
    if result["out_of_training_range_warnings"]:
        st.warning("Some scenario features fall outside the model's observed training range. Treat the score as extrapolation.")
        st.dataframe(pd.DataFrame(result["out_of_training_range_warnings"]), width="stretch", hide_index=True)
    else:
        st.success("Adjusted features remain within the observed training ranges.")
    with st.expander("Scenario inputs and interpretation"):
        st.json(result["scenario_deltas"])
        st.write(result["interpretation"])
        st.write(result["data_notice"])

economics_path = PATHS.reports / "scenario_economics.csv"
if economics_path.is_file():
    economics = pd.read_csv(economics_path)
    machine_economics = economics[economics["machine_id"].astype(str) == machine_id]
    if not machine_economics.empty:
        row = machine_economics.iloc[0]
        st.divider()
        st.subheader("Intervention economics sensitivity")
        st.caption("Illustrative expected-value sensitivity; effectiveness assumptions are not measured.")
        x1, x2, x3 = st.columns(3)
        x1.metric("Expected exposure without action", f"₹{row['expected_exposure_without_action_inr']:,.0f}")
        x2.metric("Preventive intervention cost", f"₹{row['preventive_intervention_cost_inr']:,.0f}")
        break_even = row["break_even_effectiveness"]
        x3.metric("Break-even effectiveness", f"{break_even:.1%}" if pd.notna(break_even) else "N/A")
        econ_cols = [
            "net_expected_value_25pct_inr",
            "net_expected_value_50pct_inr",
            "net_expected_value_75pct_inr",
        ]
        st.dataframe(
            pd.DataFrame([row[econ_cols].to_dict()]),
            width="stretch", hide_index=True,
        )
        st.caption("Positive or negative values are scenario outputs under assumed intervention effectiveness, not realized savings.")

st.info(
    "Assumptions: only the latest daily sensor/operating values are adjusted; rolling sensor "
    "features are rebuilt from the machine's existing synthetic history. Failure events, "
    "maintenance outcomes, and physical equipment dynamics are not simulated in this what-if."
)

render_footer()
