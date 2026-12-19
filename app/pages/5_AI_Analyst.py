from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2]))
from data_access import load_csv, pipeline_ready  # noqa: E402
from src.llm.analyst import ask  # noqa: E402
from config.settings import LLM  # noqa: E402

st.set_page_config(page_title="MaintainIQ — AI Analyst", page_icon="🤖", layout="wide")

from app.ui import render_chrome, render_footer
render_chrome("AI maintenance analyst")

st.title("🤖 AI Maintenance Analyst — Decision Center")

if not pipeline_ready():
    st.error("Pipeline outputs not found. Run the pipeline first.")
    st.stop()

if LLM.fallback_mode:
    st.info("Running in **local fallback mode** — no LLM_PROVIDER/LLM_API_KEY configured in `.env`. "
            "Answers are built directly from computed analytics with a deterministic template "
            "(same FINDING/EVIDENCE/RISK/BUSINESS IMPACT/RECOMMENDED ACTION/LIMITATIONS format), at zero API cost. "
            "Set LLM_PROVIDER + LLM_API_KEY to route through a real model.")
else:
    st.success(f"Connected to LLM provider: **{LLM.provider}** (model: {LLM.model})")

st.caption("Every answer is grounded in pre-computed pipeline outputs — the model cannot invent machine IDs, "
           "probabilities, or costs. Questions outside the available data return "
           "\"Insufficient evidence in the available data.\"")

example_questions = [
    "Which machines are most likely to fail?",
    "Why is machine M-0204 high risk?",
    "Which failure type is increasing?",
    "What are the biggest sources of downtime?",
    "Which machines should be maintained first?",
    "How much production is at risk?",
    "What are the most expensive failure modes?",
    "Summarize today's maintenance risks.",
]

cols = st.columns(4)
for i, q in enumerate(example_questions):
    if cols[i % 4].button(q, width='stretch'):
        st.session_state["question"] = q

question = st.text_input("Ask the AI Maintenance Analyst", value=st.session_state.get("question", ""),
                          placeholder="e.g. Why is machine M-0204 high risk?")

if st.button("Ask", type="primary") or question:
    if question:
        with st.spinner("Analyzing..."):
            result = ask(question)
        st.caption(f"Mode: `{result['mode']}` | Route: `{result['route']}`")
        st.markdown(result["answer"].replace("\n\n", "\n\n> ").replace(
            "FINDING", "### 🔎 FINDING").replace("EVIDENCE", "### 📊 EVIDENCE").replace(
            "RISK", "### ⚠️ RISK").replace("BUSINESS IMPACT", "### 💰 BUSINESS IMPACT").replace(
            "RECOMMENDED ACTION", "### ✅ RECOMMENDED ACTION").replace("LIMITATIONS", "### ℹ️ LIMITATIONS"))

st.divider()
st.subheader("Critical Machine Snapshot")
recs = load_csv("maintenance_recommendations.csv")
critical = recs[recs["priority"] == "CRITICAL"].sort_values("composite_urgency_score", ascending=False).head(5)
for _, row in critical.iterrows():
    with st.expander(f"🔴 {row['machine_id']} ({row['machine_type_id']}, {row['plant_id']}) — "
                      f"{row['failure_probability']:.1%} risk, ₹{row['expected_failure_impact_inr']:,.0f} exposure"):
        st.write(f"**Recommended action:** {row['action']}")
        st.write(f"**Criticality:** {row['criticality']} | **Health score:** {row['health_score']:.1f} "
                  f"({row['health_band']})")
        if st.button(f"Get root-cause evidence for {row['machine_id']}", key=f"rc_{row['machine_id']}"):
            result = ask(f"Why is machine {row['machine_id']} high risk?")
            st.markdown(result["answer"])

render_footer()
