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

**2. Split leakage.** The train/test split is **by calendar date** with a **7-day purge gap** (train ends 7 days
before the 80th-percentile date; test starts after that date), not a random row split. This matters more than it sounds: a machine's rolling
21-day sensor average on day *t* is highly correlated with its value on day *t+1*. A random
split would place near-duplicate rows from the same local time window in both train and test,
inflating every metric. The purge gap additionally prevents training labels whose forward
7-day outcome window crosses into the test period. The temporal split means the test set
represents genuinely unseen future behavior, including machines' full history evolving in ways
the model never saw during training.

## Model comparison (historical reference run — pre-purge)

The table below records the original baseline before the 7-day purge and train-only imputation
were added. It is retained for reproducibility, **not presented as the current validated score**.
The CI pipeline rebuilds the data and model using the corrected split; update this table only
from a successful fresh run.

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

## Preprocessing and validation safeguards

Numeric missing values are now imputed using medians fitted on the training partition only.
Those medians are stored with each model artifact and reused unchanged for holdout evaluation
and inference, including health scoring, probability calibration and SHAP explanations.
Test-set statistics are never used to fit preprocessing. The final seven training
days before the classifier cutoff are purged because its label looks seven days forward; the RUL
model uses a 60-day purge matching its maximum target horizon. This prevents training target
windows from overlapping the holdout period. Unit tests cover the classifier safeguards and the
persisted RUL preprocessing/purge metadata.

## Probability calibration (a bug I found and fixed)

`class_weight="balanced"` improves recall at a low base rate, but it also shifts
`predict_proba()` away from true calibrated probabilities — average predicted probability came
out ~0.51 across the whole fleet snapshot, which would make every machine look "at risk" in the
health score. **Fix:** a one-way isotonic regression (`sklearn.isotonic.IsotonicRegression`) is
fit mapping raw model score → empirical failure frequency on the model's own time-held-out test
split, and applied before the probability is used anywhere business-facing (health score, GenAI
analyst, recommendation engine) — see `src/risk_engine/health_score.py`. In a production system
this calibration set should be a dedicated third split, not double-used with evaluation; that
simplification is called out explicitly in the code.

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
