from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2]))
from data_access import load_csv, load_parquet, pipeline_ready  # noqa: E402
from config.settings import PATHS  # noqa: E402

st.set_page_config(page_title="MaintainIQ — Predictive Maintenance", page_icon="🔮", layout="wide")

from app.ui import render_chrome, render_footer
render_chrome("Predictive maintenance")

st.title("🔮 Predictive Maintenance")

if not pipeline_ready():
    st.error("Pipeline outputs not found. Run the pipeline first.")
    st.stop()

recs = load_csv("maintenance_recommendations.csv")

col1, col2, col3 = st.columns(3)
col1.metric("High-Risk Machines (Fleet-relative top decile)", int((recs["priority"].isin(["CRITICAL", "HIGH"])).sum()))
col2.metric("Avg Failure Probability", f"{recs['failure_probability'].mean():.1%}")
col3.metric("Max Failure Probability", f"{recs['failure_probability'].max():.1%}")

st.subheader("Failure Probability Distribution")
fig = px.histogram(recs, x="failure_probability", nbins=40, color="priority",
                    color_discrete_map={"CRITICAL": "#d62728", "HIGH": "#ff7f0e", "MEDIUM": "#ffbf00", "LOW": "#2ca02c"})
fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig, width='stretch')

st.subheader("Highest-Risk Machines")
st.dataframe(
    recs.sort_values("failure_probability", ascending=False).head(25)[
        ["machine_id", "machine_type_id", "plant_id", "criticality", "failure_probability",
         "priority", "action", "expected_failure_impact_inr"]
    ], width='stretch', hide_index=True,
)

st.divider()
st.subheader("Model Performance (holdout, time-aware split)")
model_card_path = PATHS.reports / "failure_model_card.json"
if model_card_path.exists():
    card = json.loads(model_card_path.read_text())
    results = pd.DataFrame(card["models_compared"])
    st.dataframe(results[["model", "pr_auc", "roc_auc", "precision", "recall", "f1"]],
                 width='stretch', hide_index=True)
    c1, c2 = st.columns(2)
    c1.metric("Best Model", card["best_model"])
    c2.metric("Recommended Decision Threshold", f"{card['recommended_threshold']['recommended_threshold']:.3f}")
    st.caption(f"Trained on {card['train_rows']:,} rows ({card['train_date_range'][0]} to "
               f"{card['train_date_range'][1]}), tested on {card['test_rows']:,} rows "
               f"({card['test_date_range'][0]} to {card['test_date_range'][1]}). "
               f"Test-set positive rate: {card['test_positive_rate']:.2%}.")
else:
    st.warning("Model card not found — run `python -m src.models.failure_prediction`.")

st.subheader("Remaining Useful Life (RUL) — Model Summary")
rul_card_path = PATHS.reports / "rul_model_card.json"
if rul_card_path.exists():
    rul_card = json.loads(rul_card_path.read_text())
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE (days)", f"{rul_card['mae_days']:.1f}")
    c2.metric("Naive Baseline MAE (days)", f"{rul_card['naive_baseline_mae_days']:.1f}")
    c3.metric("RUL Cap (days)", rul_card["rul_cap_days"])
    st.caption(rul_card["ground_truth_caveat"])
    with st.expander("Honest finding — read before using RUL for decisions"):
        st.write(rul_card["honest_finding"])
else:
    st.warning("RUL model card not found — run `python -m src.forecasting.rul_estimation`.")

st.subheader("Global Feature Importance (SHAP)")
shap_path = PATHS.reports / "shap_global_importance.csv"
if shap_path.exists():
    shap_df = pd.read_csv(shap_path).head(15)
    fig = px.bar(shap_df, x="mean_abs_shap", y="feature", orientation="h")
    fig.update_layout(height=450, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width='stretch')
else:
    st.info("Run `python -m src.explainability.explain` to generate global SHAP importance.")

render_footer()
