# MaintainIQ 2.0 evaluation status

The classifier training workflow has been changed to use chronological train, calibration,
and untouched final-test partitions. Feature category levels, median imputation, and scaling
are fit on training data only. Candidate selection, isotonic calibration, and threshold
selection use the calibration partition. The final test partition is reserved for the final
metrics only.

**Important:** the historical classifier and RUL metrics below describe the earlier baseline
run. They are not the results of the MaintainIQ 2.0 workflow. The 2.0 model card is generated
at runtime at data/processed/reports/failure_model_card.json after running the complete
pipeline; do not replace the historical figures with unverified estimates.

The persisted classifier bundle now includes the calibrator, train-only imputation values,
split boundaries, and selected operating threshold. Fleet health scoring and SHAP probability
outputs consume the persisted calibrator. A fresh end-to-end pipeline run and CI result are
still required before declaring this phase validated.

---

# Model Cards

## 1. Failure Prediction Classifier

**Objective:** Predict whether a machine will experience a failure within the next 7 days,
at (machine, day) grain.

**Target:** `failure_within_7d` (binary), built in `src/feature_engineering/build_features.py`
by looking strictly forward from each row's date.

**Features (69 after one-hot encoding):** rolling sensor aggregates and drift signals (3/7/21-day
windows) for vibration, temperature, pressure, rotational speed, acoustic level, power;
maintenance recency/frequency (`days_since_last_maintenance`, `n_maintenance_last_30d/90d`,
`n_failures_to_date`); machine metadata (type, plant, criticality, age); operational
(`hours_run`, `avg_load_percent`, `uptime_flag`); production (`units_produced`, `defect_rate`,
where applicable).

**Excluded (leakage):** `days_to_next_failure`, `machine_id`, raw `date`/`installation_date`.
See `docs/ml_methodology.md` for why.

**Data split:** Time-aware — train on the first 80% of days (175,500 rows, through
2025-07-30), test on the trailing 20% (43,800 rows). No random shuffling of temporally
correlated rows.

**Class imbalance:** Train positive rate 3.48%, test positive rate 3.63%. Handled via
`class_weight="balanced"` (LogReg, RF) / `scale_pos_weight` (XGBoost); reported probabilities
are recalibrated (see below) before any business use.

**Metrics (test set):**

| Model | PR-AUC | ROC-AUC | Precision @0.5 | Recall @0.5 | F1 |
|---|---|---|---|---|---|
| **Random Forest (selected)** | **0.0702** | **0.6644** | 0.0563 | 0.5087 | 0.1013 |
| Logistic Regression | 0.0636 | 0.6534 | 0.0479 | 0.6919 | 0.0896 |
| XGBoost | 0.0617 | 0.6404 | 0.0536 | 0.4666 | 0.0961 |

**Threshold selection:** business-driven — highest-precision threshold achieving ≥70% recall
(since a missed failure costs far more than a false alarm; see `docs/business_logic.md`).
Reference run recommends threshold 0.4457 (precision 0.047, recall 0.701) rather than the
default 0.5, which only achieves 51% recall for the selected model. Recommended threshold and
the precision/recall achieved at it are written to `failure_model_card.json`
(`recommended_threshold`) on each training run.

**Top feature importances (Random Forest, reference run)** — note vibration-related features
dominate, directly validating the wear-driven simulation design (`docs/data_generation.md`):
`vibration_mm_s_mean` (0.095), `vibration_mm_s_max` (0.072), `vibration_mm_s_mean_roll3d`
(0.068), `machine_age_days` (0.062), `days_since_last_preventive` (0.060),
`vibration_mm_s_mean_roll21d` (0.047), `vibration_mm_s_mean_roll7d` (0.046),
`vibration_mm_s_mean_drift_3v21` (0.031) — six of the top eight features are vibration-derived.

**Probability calibration (MaintainIQ 2.0):** Raw `predict_proba()` output is not assumed
calibrated. The persisted isotonic calibrator is fitted on the dedicated chronological
calibration partition; the trailing final-test partition is reserved for one-time evaluation.
Health-score and SHAP probability outputs consume the persisted calibrator.

**Known limitations:**
- PR-AUC is low in absolute terms (expected at this base rate — see interpretation in
  `docs/ml_methodology.md`).
- The metrics in the table above are historical results from the earlier two-way split, not a
  MaintainIQ 2.0 result. The new pipeline records expanding-window fold metrics and final-test
  subgroup diagnostics in the generated model card; those results must be reviewed after a
  successful run before making a model-selection claim.
- By design (see `docs/data_generation.md`), a fraction of ground-truth failures are
  wear-independent, which caps the achievable recall/precision for any model on this dataset —
  this is a property of the (documented) data-generating process, not just this model.
- Trained on synthetic data; absolute metrics should not be read as claims about real-world
  predictive maintenance performance.

---

## 2. Remaining Useful Life (RUL) — MaintainIQ 2.0

**Objective:** Estimate capped time to next failure (maximum 60 days) using survival modelling.

**Ground truth caveat:** Failure timestamps come from the synthetic simulator. They are not
real-world observed equipment outcomes.

**Target construction:**
- Failure observed within 60 days: event, with exact lower and upper time bounds.
- Failure beyond 60 days: right-censored at the smaller of 60 days and the available follow-up.
- No future failure in the observation window: right-censored at the available follow-up,
  capped at 60 days.
- No follow-up: excluded.

**Model:** XGBoost Accelerated Failure Time (AFT), normal log-time distribution. Censored rows
contribute through lower/upper survival bounds rather than being dropped.

**Evaluation protocol:** chronological 70% train / 15% validation / 15% untouched final test,
partitioned by unique calendar dates. Preprocessing is fit on train only; early stopping uses
validation only.

**Metrics generated on each run** in `data/processed/reports/rul_model_card.json`:
- Event-only MAE/RMSE, conditional on a failure being observed within the capped horizon.
- Training-event-median baseline MAE on the exact same final-test event rows.
- Harrell concordance index on a deterministic sample of up to 5,000 final-test rows.
- Event/censor counts and exact temporal split boundaries.

**Status:** The old ordinary-regression result (15.13-day MAE vs 14.83-day naive baseline) is
historical only. The AFT model and subgroup reporting have been implemented but have not yet
been run end-to-end in this environment. Do not claim improvement until fresh metrics and tests
are verified.

**Limitations:** Synthetic data only; event-only MAE does not describe error for censored
machines; sampled concordance is a ranking metric, not an individual prediction interval.

## Data leakage checklist (both models)

| Risk | Mitigation |
|---|---|
| Future sensor values in features | All rolling windows use `.rolling(...)` up to and including the current row only |
| Future maintenance outcomes | `days_since_last_maintenance` computed via as-of-date filtering per row, not a full-history join |
| Future failure information | Label is explicitly forward-looking; `days_to_next_failure` excluded from features |
| Random train/test split on temporal data | Time-aware split by calendar date throughout |
| Row-level near-duplicates across split | Same time-aware split addresses this (see `docs/ml_methodology.md`) |
