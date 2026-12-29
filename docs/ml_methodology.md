# ML Methodology

## The prediction task

**Will a given machine fail within the next 7 days?** — a binary classification problem at
(machine, day) grain. This horizon was chosen because it's long enough to schedule a technician
and order parts, but short enough that "risk today" is still meaningfully different from "risk
in 3 months."

## Leakage discipline (the part I actually spent the most time on)

Two categories of leakage were explicitly designed against, not just avoided incidentally:

**1. Feature leakage.** The feature whitelist in `src/models/failure_prediction.py`
(`LEAKAGE_COLS`) explicitly excludes:
- `days_to_next_failure` — this literally *is* the future outcome, restated. It exists in the
  feature table only because it's also the RUL regression target.
- `machine_id` — including this would let a tree model memorize "M-0204 fails a lot" from
  training history rather than learning generalizable sensor/wear patterns. (Machine-level
  history is still available through legitimate, non-identifying features:
  `n_failures_to_date`, `machine_age_days`, `days_since_last_maintenance`.)
- Raw `date` / `installation_date` — `machine_age_days` is the derived, appropriate feature.

**2. Split leakage.** The MaintainIQ 2.0 classifier uses a **three-way chronological split**
(train / calibration / untouched test), with all rows from a calendar date kept together. The
training partition fits preprocessing and candidate models; the calibration partition selects
the candidate, fits probability calibration, and selects the operating threshold; the final
trailing test partition is used only once for final reporting. A random row split would place
near-duplicate rolling-window observations in multiple partitions and inflate metrics.

## Model comparison (reference run)

Time-aware split: train through 2025-08-07 (175,500 rows), test after (43,800 rows).
Test-set positive rate: 3.14% (severe class imbalance, handled via `class_weight="balanced"`
for LogReg/RF and `scale_pos_weight` for XGBoost).

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Random Forest (selected)** | **0.0702** | **0.6644** | 0.0563 | 0.5087 | 0.1013 |
| Logistic Regression | 0.0636 | 0.6534 | 0.0479 | 0.6919 | 0.0896 |
| XGBoost | 0.0617 | 0.6404 | 0.0536 | 0.4666 | 0.0961 |

Random Forest wins on both PR-AUC and ROC-AUC in this run — but **this ranking is not stable
across reruns**, which is itself worth stating plainly: an earlier run of the identical code
against a different regeneration of the same simulator (different random seed state for the
maintenance/failure timing) had Logistic Regression winning by a similar margin, with
comparable overall ROC-AUC (~0.65-0.66) either way. Rather than picking whichever result looks
best and presenting it as settled, both outcomes are documented. The practical lesson: with a
small effective sample of positive events (~1,500-1,700 failures) and a single time-based train/
test split, the "winning" model among closely-matched candidates is somewhat sensitive to the
specific split — a real deployment would use repeated time-series cross-validation (multiple
rolling splits) before committing to one model, which is flagged below as a concrete next step.

**Why PR-AUC (~0.06-0.07) looks low but is meaningful:** with a ~3.1-3.6% base rate, a model with
zero skill scores PR-AUC roughly equal to that base rate. The best model here is consistently
~2x that — genuine, if modest, lift. ROC-AUC of ~0.65-0.66 is a more intuitive number: a randomly
chosen failing machine-day is ranked higher-risk than a randomly chosen non-failing one about
two-thirds of the time.

**Feature importance validates the simulation design.** For the Random Forest model, 6 of the
top 8 features by importance are vibration-derived (`vibration_mm_s_mean`,
`vibration_mm_s_max`, three rolling-window variants, and the drift signal) — exactly the pattern
you'd expect if vibration genuinely carries the strongest wear signal in the underlying
data-generating process (`docs/data_generation.md`), and a reassuring sign the model is learning
the intended physical relationship rather than an artifact.

## Business-driven threshold selection

A missed failure (false negative) costs far more than an unnecessary inspection (false
positive) — see `docs/business_logic.md`. Rather than defaulting to the standard 0.5
probability cutoff, `recommend_threshold()` searches the precision-recall curve for the
highest-precision threshold that still achieves **at least 70% recall**, and reports it
alongside the achieved precision at that point (see `failure_model_card.json`,
`recommended_threshold`).

## Probability calibration and untouched evaluation (MaintainIQ 2.0)

The original implementation fitted isotonic calibration on the same trailing time holdout
used to report classifier metrics. That made the reported test metrics optimistic and was not
an acceptable final evaluation protocol.

MaintainIQ 2.0 now uses three strictly chronological partitions:

1. **Train (first 70% of unique dates):** fit feature category levels, median imputation,
   scaling, and candidate classifiers. Preprocessing statistics are persisted with the model.
2. **Calibration (next 15% of unique dates):** compare candidate models by PR-AUC, fit the
   selected model's isotonic calibrator, and choose the probability threshold for the stated
   recall target.
3. **Final test (last 15% of unique dates):** evaluate the selected and calibrated model once.
   It is not used for model selection, calibration, preprocessing, or threshold tuning.

The persisted model artifact contains the calibrator, training-only imputation values, split
boundaries, and selected threshold. Fleet health scoring and SHAP inference load this same
artifact instead of refitting calibration during prediction.

The updated run writes final-test PR-AUC/ROC-AUC, thresholded precision/recall/F1, confusion
counts, and Brier score to failure_model_card.json. Historical figures in earlier sections
are from the previous two-way evaluation and are retained only as historical reference; they
must not be presented as MaintainIQ 2.0 results. The new metrics are not asserted until the
pipeline has been rerun and the generated model card inspected.

## Why percentile-based risk tiers, not fixed probability cutoffts

The maintenance decision engine originally used fixed cutoffs (>0.60 = HIGH, etc.) tuned when
probabilities were still on the pre-calibration ~0.5-average scale. After calibration, true
probabilities cluster much lower (max ~11% in the reference snapshot) because the real base
rate is 3.6% — fixed cutoffs silently stopped firing and every machine showed as LOW priority.
The fix: risk tiers are defined **relative to the current fleet's probability distribution**
(p90/p75/p50), which keeps the priority queue populated and rank-ordered regardless of how the
fleet's overall risk level drifts over time — a deliberate design choice, not a workaround (see
`src/recommendations/decision_engine.py` docstring for the full rationale).

## RUL: an honest negative result

The Remaining Useful Life regressor (`src/forecasting/rul_estimation.py`, XGBoost on
`days_to_next_failure`, capped at 60 days, trained only on rows with a known future failure
within that horizon) achieves **MAE 15.13 days vs. a naive "predict the training mean" baseline
of 14.83 days — i.e., it does not beat the naive baseline (-2.1%).** This is reported directly in the
model card rather than hidden or re-tuned until it looks better. The likely reason: a meaningful
share of simulated failures are wear-independent by design (`docs/data_generation.md`), so the
*exact day count* to failure is only weakly learnable even where the *binary* 7-day risk
classifier shows real skill. Practical takeaway, stated in the model card itself: treat the
binary classifier and the 0-100 health score as the primary decision signals; treat RUL as a
low-confidence planning aid only.

## What I would change in production

- Three-way split (train/calibration/test) instead of reusing the test set for isotonic
  calibration.
- Try monotonic constraints on the gradient boosting models for sensor-drift features (vibration
  should never *decrease* modeled risk, for example) — would likely close the gap with logistic
  regression while keeping the interpretability benefit of monotonicity.
- Replace the simple knapsack scheduler's "1 slot per job" assumption with actual estimated job
  duration per machine type.
- Add drift monitoring in production (see `docs/deployment.md` / model monitoring section) rather
  than a one-time train/test split, since real sensor and failure distributions shift over time.
- Move the isotonic calibration and threshold selection into a versioned, re-fit-on-schedule job
  rather than being recomputed ad hoc inside `health_score.py`.
