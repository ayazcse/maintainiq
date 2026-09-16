# Explainability

## Setup

`src/explainability/explain.py` picks the right SHAP backend automatically based on which model
won the comparison in `docs/model_card.md`:
- `shap.LinearExplainer` for Logistic Regression (the current best model)
- `shap.TreeExplainer` for Random Forest / XGBoost (used automatically if either becomes the
  selected model in a future run)

Two outputs:
- **Global importance** (`global_feature_importance()`) — mean |SHAP value| across a 5,000-row
  sample, written to `shap_global_importance.csv`, shown in the app's Predictive Maintenance page.
- **Local explanation** (`explain_rows()`) — per-(machine, day) top-5 SHAP contributors, used by
  the root-cause narrative generator and the GenAI analyst.

## A real bug I found and fixed while building this

The first working version of `explain_rows()` built the SHAP background reference set from the
*same rows being explained*. When called with a single machine's single most recent row (the
normal call pattern for root-cause analysis), the "background" was one row sampled 200 times —
identical to the instance being explained. Since SHAP measures deviation *from* the background
distribution, every contribution came out as exactly zero (confirmed directly:
`shap_values.sum() == 0.0` while the model's actual predicted probability was 58.5%, nowhere
near the background's base rate of 34.2%).

**Fix:** `_get_background_matrix()` now builds a fixed, 500-row population sample from the full
feature table, cached per model bundle, completely independent of whatever specific row(s) are
being explained. Re-running the same M-0204 root-cause query after the fix produced non-trivial,
sensibly-signed SHAP contributions. This is left in as a documented lesson rather than smoothed
over, because it's a genuinely easy mistake to make with SHAP and a good illustration of why you
verify explainability output numerically (sum of SHAP values should reconcile to
`prediction - expected_value`) rather than trusting that "it ran without an error" means it's
correct.

## Correlation vs. causation (stated explicitly, everywhere this output is shown)

SHAP contributions are statistical associations the model learned, not proof of physical
causation. The root-cause narrative generator (`src/risk_engine/root_cause.py`) and every GenAI
analyst response that cites evidence include an explicit disclaimer to this effect — see
`docs/business_logic.md` for the full policy. A rising vibration trend is strong *evidence*
worth inspecting; it is not, on its own, proof of a specific physical failure mode.

## Example output (from this dataset, post-fix)

For machine M-0026 (Compressor, Plant B) on its most recent simulated day, the top SHAP drivers
of its 61.0% 7-day failure probability are, in order: mean vibration, peak vibration, and the
3-day and 7-day rolling vibration averages (all increasing risk), followed by machine age — a
coherent, physically sensible story (vibration drift dominating) rather than a scattered mix of
unrelated features. The exact ranking is regenerated each run and available live via
`python -m src.risk_engine.root_cause --machine M-0026` or the AI Analyst page in the app.
