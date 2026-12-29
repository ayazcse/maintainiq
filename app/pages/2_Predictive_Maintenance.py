from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2]))
from data_access import load_csv, pipeline_ready  # noqa: E402
from config.settings import PATHS  # noqa: E402

st.set_page_config(page_title="MaintainIQ — Predictive Maintenance", page_icon="🔮", layout="wide")

from app.ui import render_chrome, render_footer
render_chrome("Predictive maintenance")

st.title("🔮 Predictive Maintenance")

if not pipeline_ready():
    st.error("Pipeline outputs not found. Run the pipeline first.")
    st.stop()

recs = load_csv("maintenance_recommendations.csv")
if recs.empty:
    st.error("Maintenance recommendation report is missing or empty.")
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("High-Risk Machines (fleet-relative)", int(recs["priority"].isin(["CRITICAL", "HIGH"]).sum()))
col2.metric("Average Failure Probability", f"{recs['failure_probability'].mean():.1%}")
col3.metric("Maximum Failure Probability", f"{recs['failure_probability'].max():.1%}")

st.subheader("Failure Probability Distribution")
fig = px.histogram(
    recs, x="failure_probability", nbins=40, color="priority",
    color_discrete_map={"CRITICAL": "#d62728", "HIGH": "#ff7f0e", "MEDIUM": "#ffbf00", "LOW": "#2ca02c"},
)
fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig, width="stretch")

st.subheader("Highest-Risk Machines")
visible = [c for c in [
    "machine_id", "machine_type_id", "plant_id", "criticality",
    "failure_probability", "priority", "action", "expected_failure_impact_inr",
] if c in recs.columns]
st.dataframe(
    recs.sort_values("failure_probability", ascending=False).head(25)[visible],
    width="stretch", hide_index=True,
)

st.divider()
st.subheader("Classifier — MaintainIQ 2.0 evaluation")
model_card_path = PATHS.reports / "failure_model_card.json"
if model_card_path.is_file():
    card = json.loads(model_card_path.read_text(encoding="utf-8"))
    comparison = pd.DataFrame(card.get("models_compared_on_calibration", []))
    if not comparison.empty:
        st.caption("Candidate comparison uses the chronological calibration partition only.")
        st.dataframe(comparison, width="stretch", hide_index=True)

    metrics = card.get("untouched_test_metrics", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected model", card.get("best_model", "—"))
    c2.metric("Final-test PR-AUC", f"{metrics.get('pr_auc', float('nan')):.4f}")
    c3.metric("Final-test ROC-AUC", f"{metrics.get('roc_auc', float('nan')):.4f}")
    c4.metric("Final-test Brier", f"{metrics.get('brier_score', float('nan')):.4f}")

    rates = card.get("positive_rates", {})
    train_dates = card.get("train_date_range", ["—", "—"])
    test_dates = card.get("test_date_range", ["—", "—"])
    st.caption(
        f"Chronological train: {card.get('train_rows', 0):,} rows ({train_dates[0]} to {train_dates[1]}); "
        f"untouched final test: {card.get('test_rows', 0):,} rows ({test_dates[0]} to {test_dates[1]}). "
        f"Positive rates — train {rates.get('train', float('nan')):.2%}, "
        f"calibration {rates.get('calibration', float('nan')):.2%}, "
        f"test {rates.get('test', float('nan')):.2%}."
    )
    threshold = card.get("recommended_threshold", {})
    st.caption(
        f"Threshold selected on calibration data: {threshold.get('recommended_threshold', float('nan')):.4f}; "
        f"calibration recall: {threshold.get('recall_at_threshold', float('nan')):.2%}."
    )
    folds = pd.DataFrame(card.get("rolling_origin_development_diagnostics", []))
    if not folds.empty:
        with st.expander("Expanding-window stability diagnostics"):
            st.dataframe(folds, width="stretch", hide_index=True)
else:
    st.warning("Classifier model card not found. Run the complete pipeline.")

st.subheader("Remaining Useful Life — Censor-aware AFT")
rul_card_path = PATHS.reports / "rul_model_card.json"
if rul_card_path.is_file():
    card = json.loads(rul_card_path.read_text(encoding="utf-8"))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Event-only MAE", f"{card.get('event_only_mae_days', float('nan')):.1f} days")
    c2.metric("Median baseline MAE", f"{card.get('train_event_median_baseline_mae_days', float('nan')):.1f} days")
    c_index = card.get("harrell_c_index_sampled")
    c3.metric("Harrell C-index", f"{c_index:.3f}" if isinstance(c_index, (int, float)) else "N/A")
    c4.metric("Observed test events", f"{card.get('test_event_rows', 0):,}")
    st.caption(
        f"XGBoost AFT · cap {card.get('rul_cap_days', 60)} days · "
        f"test rows {card.get('test_rows', 0):,} · censored {card.get('test_censored_rows', 0):,}. "
        f"{card.get('ground_truth_caveat', 'Synthetic data only.')}"
    )
    with st.expander("RUL limitations and subgroup diagnostics"):
        st.write("\n".join(f"- {item}" for item in card.get("limitations", [])))
        st.json(card.get("final_test_subgroup_diagnostics", {}))
else:
    st.warning("RUL model card not found. Run the complete pipeline.")

st.subheader("Global Feature Importance (SHAP)")
shap_path = PATHS.reports / "shap_global_importance.csv"
if shap_path.is_file():
    shap_df = pd.read_csv(shap_path).head(15)
    if not shap_df.empty:
        fig = px.bar(shap_df, x="mean_abs_shap", y="feature", orientation="h")
        fig.update_layout(height=450, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")
else:
    st.info("SHAP report not found. Run the complete pipeline.")

render_footer()
