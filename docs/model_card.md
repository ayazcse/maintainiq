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

**Probability calibration:** Raw `predict_proba()` output is NOT calibrated (class-weighting
shifts it) — see `docs/ml_methodology.md`. Business-facing probabilities (health score, GenAI
analyst) apply a post-hoc isotonic recalibration fit on the held-out test split.

**Known limitations:**
- PR-AUC is low in absolute terms (expected at this base rate — see interpretation in
  `docs/ml_methodology.md`).
- Results are sensitive to the random seed and exact train/test split: an earlier run on a
  different regeneration of the same simulator had Logistic Regression winning instead of
  Random Forest, with similar overall ROC-AUC (~0.65-0.66) in both cases. This is reported
  directly rather than treated as a settled result — see `docs/ml_methodology.md`.
- By design (see `docs/data_generation.md`), a fraction of ground-truth failures are
  wear-independent, which caps the achievable recall/precision for any model on this dataset —
  this is a property of the (documented) data-generating process, not just this model.
- Trained on synthetic data; absolute metrics should not be read as claims about real-world
  predictive maintenance performance.

---

## 2. Remaining Useful Life (RUL) Regressor

**Objective:** Estimate days remaining until the next failure, capped at 60 days.

**Ground truth caveat:** `days_to_next_failure` comes directly from the simulator's internal
failure timestamps — it is a simulation label, not a real-world validated measurement. Treated
throughout as illustrative, never as a validated forecast.

**Training data:** Right-censored — only rows with a *known* future failure within the 60-day
cap are used for training/evaluation (57,463 of 219,300 total rows); rows with no failure within
the horizon are excluded rather than assigned a fabricated exact RUL value.

**Model:** XGBoost regression, same leakage-safe feature set as the classifier (minus the label
itself), same time-aware split.

**Metrics (test set, uncensored rows only):**

| Metric | Value |
|---|---|
| MAE | 15.13 days |
| RMSE | 17.54 days |
| Naive baseline (predict training mean) MAE | 14.83 days |
| **Result vs. baseline** | **Model does NOT beat the naive baseline (-2.1%)** |

**Honest finding (verbatim from `rul_model_card.json`):** *"The learned model does NOT beat a
naive 'predict the training mean' baseline on this dataset. This is reported rather than hidden:
because a meaningful share of simulated failures are wear-independent (random hazard, by design),
the exact day-count-to-failure is only weakly learnable from sensor drift, even though the binary
7-day failure classifier (ROC-AUC ~0.66) does show real skill. Practical takeaway: treat the
binary risk classifier and the 0-100 health score as the primary decision signals; use this RUL
estimate as a rough, low-confidence planning aid only, not a precise countdown."*

**Reported uncertainty:** ± MAE (15.7 days) as a simple, honest error band — not a fabricated
confidence interval from a model that doesn't produce one natively.

---

## Data leakage checklist (both models)

| Risk | Mitigation |
|---|---|
| Future sensor values in features | All rolling windows use `.rolling(...)` up to and including the current row only |
| Future maintenance outcomes | `days_since_last_maintenance` computed via as-of-date filtering per row, not a full-history join |
| Future failure information | Label is explicitly forward-looking; `days_to_next_failure` excluded from features |
| Random train/test split on temporal data | Time-aware split by calendar date throughout |
| Row-level near-duplicates across split | Same time-aware split addresses this (see `docs/ml_methodology.md`) |
