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
rolling splits) before committing to one model, which motivated the rolling-origin diagnostics now implemented in MaintainIQ 2.0.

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

## Rolling-origin stability and subgroup diagnostics (MaintainIQ 2.0)

The classifier pipeline now runs three expanding-window folds over the development period
(train plus calibration only). Each fold refits category levels, median imputation, optional
scaling, and a fresh estimator using that fold's training window; validation is always later
than training. Fold reports include PR-AUC, ROC-AUC, raw (uncalibrated) Brier score, positive rate, row counts,
and date boundaries. The untouched final test is not used to choose a model or tune thresholds.

The final classifier test report also includes plant, machine-type, and criticality subgroup
metrics (sample count, positive count/rate, PR-AUC where positives exist, ROC-AUC only where
both classes exist, and Brier score). Small groups are omitted below the configured minimum
sample size; single-class groups explicitly report that ROC-AUC is unavailable rather than
manufacturing a value.

The RUL final-test report includes equipment subgroup counts, event/censor counts, event rate,
and conditional event-only MAE/RMSE/mean error. These error metrics apply only to rows with an
observed event; censored rows are not treated as exact failure times.

These are evaluation procedures, not performance claims. Actual fold and subgroup results are
written into the generated model cards only after a successful pipeline run. Results on this
synthetic simulator do not establish real-world equipment performance.

## Why percentile-based risk tiers, not fixed probability cutoffs

The maintenance decision engine originally used fixed cutoffs (>0.60 = HIGH, etc.) tuned when
probabilities were still on the pre-calibration ~0.5-average scale. After calibration, true
probabilities cluster much lower (max ~11% in the reference snapshot) because the real base
rate is 3.6% — fixed cutoffs silently stopped firing and every machine showed as LOW priority.
The fix: risk tiers are defined **relative to the current fleet's probability distribution**
(p90/p75/p50), which keeps the priority queue populated and rank-ordered regardless of how the
fleet's overall risk level drifts over time — a deliberate design choice, not a workaround (see
`src/recommendations/decision_engine.py` docstring for the full rationale).

## RUL: censor-aware survival modelling (MaintainIQ 2.0)

The previous RUL regressor trained only on rows with a known failure within 60 days. That
created a selected sample: machines without a failure observed during the simulator window
were dropped, even though those rows still contain useful right-censored survival information.
The old result (MAE 15.13 days versus a 14.83-day training-mean baseline) remains a historical
baseline and is not a MaintainIQ 2.0 performance claim.

The 2.0 implementation changes the target and model:

- An observed failure within 60 days is an event with equal lower/upper survival bounds.
- A failure beyond 60 days is right-censored at 60 days, not incorrectly recorded as an exact
  60-day failure.
- A row with no observed future failure is right-censored at the smaller of its remaining
  observation window and 60 days.
- Rows with no follow-up are excluded because they provide no survival exposure.
- XGBoost's Accelerated Failure Time (AFT) objective trains on both observed and censored rows.
- The split is chronological by unique dates: 70% train, 15% validation/early stopping, and
  15% untouched final test. Feature preprocessing is fitted on train only.

Evaluation reports event-only MAE/RMSE (conditional on an event being observed within the
horizon), a train-event-median baseline on the same final-test event subset, and Harrell's
concordance index on a deterministic sample of up to 5,000 final-test rows. C-index measures
ranking under censoring; it does not establish accurate individual countdowns. The model card
also records event/censor counts, split boundaries, and the synthetic-ground-truth caveat.

No claim that AFT beats the old baseline is made until the full pipeline is rerun and the
generated model card is reviewed. Synthetic telemetry and failure timestamps are not evidence
of real factory performance.

## What I would change in production

- Continue expanding-window evaluation across new time periods and monitor whether fold and subgroup performance remains stable.
- Try monotonic constraints on the gradient boosting models for sensor-drift features (vibration
  should never *decrease* modeled risk, for example) — would likely close the gap with logistic
  regression while keeping the interpretability benefit of monotonicity.
- Replace the simple knapsack scheduler's "1 slot per job" assumption with actual estimated job
  duration per machine type.
- Add drift monitoring in production (see `docs/deployment.md` / model monitoring section) rather
  than a one-time train/test split, since real sensor and failure distributions shift over time.
- Move the isotonic calibration and threshold selection into a versioned, re-fit-on-schedule job
  rather than being recomputed ad hoc inside `health_score.py`.
