# Interview Guide — 35+ Questions & Credible Answers

Grouped by theme. Answers are written to be technically accurate but explainable to a fresher-
level interviewer, and every specific number is traceable to a doc or file in this repo.

## Why this project / framing

**1. Why predictive maintenance as a project?**
It forces end-to-end breadth in one coherent story — a real business problem (unplanned
downtime), a data pipeline, SQL, statistics, ML with a genuinely hard imbalanced target, an
explainability requirement (you can't just say "82% risk" to a plant manager without saying
why), a financial translation layer, and a decision-support output. Most portfolio projects stop
at "here's a model with 95% accuracy" — this one goes from raw data to an actual recommended
action with a dollar amount attached.

**2. Why build synthetic data instead of using a public dataset (e.g., NASA CMAPSS, AI4I 2020)?**
Public predictive-maintenance datasets are heavily used in tutorials, which makes them a weak
portfolio signal (an interviewer has seen the "same" 98%-accuracy model a hundred times). Building
the simulator myself let me demonstrate a different skill — data generation design — and let me
control exactly how failures relate to sensors, which is what let me write an honest
methodology doc instead of accepting whatever properties a downloaded CSV happened to have.

**3. Why this data model (star schema) instead of one big flat table?**
Separating dimensions (machine, plant, date, failure/maintenance type) from facts (sensor
readings, failures, maintenance, production) avoids repeating machine/plant attributes in
876,000+ sensor rows, keeps joins explicit and indexable, and matches how a real BI team would
model this — Power BI's DAX engine is specifically optimized for star schemas.

## Data & engineering

**4. Why PostgreSQL as the "preferred" database but SQLite as the shipped default?**
SQLite needs zero setup — critical for a portfolio project a recruiter might actually try to
run. But I wanted this to be a genuine claim, not just a design doc, so I actually installed
PostgreSQL 16, applied the schema, loaded the full 1.24M-row dataset with foreign keys enforced,
and ran the SQL analytics file against it — see `docs/sql_analytics.md`. SQLAlchemy abstracts
the connection so the same code path (`src/ingestion/load_warehouse.py`) works against either.

**5. Why Python for the pipeline and SQL for analytics, rather than doing everything in SQL
(e.g., dbt) or everything in pandas?**
Rolling-window feature engineering with leakage control (as-of-date joins, forward-looking
labels) is genuinely easier to get right and verify in pandas than in window-function SQL,
especially when you need custom logic like "reset a counter when maintenance happens." BI/
reporting stays in SQL because that's what a BI tool and a non-Python teammate can read and
audit. Two paths from one warehouse, not two independent sources of truth.

**6. Walk me through your data quality checks.**
21 rules across five categories: uniqueness/PKs (duplicate sensor readings, duplicate IDs),
referential integrity (every fact row's machine_id exists in dim_machine), physical plausibility
(no negative costs, defect rates in [0,1], downtime in a sane range), consistency (corrective
maintenance should link back to a failure_id), and statistical (values beyond 5σ, flagged as
LOW severity for review, not auto-failed). One rule (5σ outliers) genuinely caught 5 real
outliers in the last generation run out of 3.5M+ sensor-metric measurements — see
`src/validation/data_quality.py`.

**7. How would this scale to real production data volumes (millions of sensors, sub-second
readings)?**
Aggregate at ingestion (don't store every raw reading if you don't need to — daily/hourly
rollups for most analytics), partition the sensor fact table by date, use a columnar warehouse
(BigQuery/Snowflake/Redshift) instead of Postgres past a certain scale, and move feature
engineering to Spark or a streaming framework (Flink) for real-time scoring instead of batch
pandas.

## Statistics & EDA

**8. Give me a finding from your EDA that surprised you.**
Not just a finding but how fragile one of them turned out to be: an early run found machine age
didn't significantly predict failure count (r=0.063, p=0.28). After regenerating the dataset with
the same code, the same test came back r=0.269, p<0.001 — significant. I report both results
rather than only the final one, because it's a genuinely useful lesson: a single p-value from one
dataset snapshot isn't automatically a stable population truth, especially with a moderate-strength
relationship and a few hundred machines. See `docs/eda_findings.md`, finding #6, for the full
writeup.
alone is a weak signal once you control for maintenance history. I reported this rather than
searching for a version of the test that "worked."

**9. Why chi-square for the plant/failure-rate question, and why report the non-significant
result?**
Chi-square tests independence between two categorical variables (plant, and "above/below
median failure count") — appropriate since I'm not comparing means. I reported p=0.138 (not
significant) because presenting only significant findings while quietly dropping null results
is the definition of p-hacking; a real analyst should flag "this looks different in the SQL
ranking but isn't statistically robust" rather than let a raw ranking imply more certainty than
exists.

**10. What's a confidence interval, in plain terms, and why give one for MTTR?**
It's a range that (under the test's assumptions) very likely contains the true fleet-wide mean,
not just the number computed from this particular sample. Quoting "12.29 hours" without the
95% CI (11.79-12.80) implies a precision the data doesn't actually support.

**11. What's Statistical Process Control, and what did you use it for?**
Control limits (typically mean ± 3σ) define the range a process should normally operate within.
I computed per-machine-type vibration control limits and found only 0.43% of readings fall
outside them fleet-wide — close to the ~0.27% expected under a true normal distribution, which
is a useful cross-check against the separate anomaly detection module's flag rate.

## Anomaly detection

**12. Why two anomaly detection methods instead of one?**
Rolling z-score/IQR is per-sensor and auditable — good for "this exact sensor is clearly
abnormal for this exact machine." Isolation Forest is multivariate and fleet-wide — it catches
combinations where no single sensor is extreme but several are jointly unusual, which a
per-sensor threshold structurally cannot detect.

**13. Why not use Local Outlier Factor for scoring?**
LOF isn't natively inductive — there's no cheap way to score a new row against a previously-fit
reference without recomputing neighbor distances against the whole training set every time. Fine
for one-off offline analysis, a poor fit for a system that scores new rows incrementally.
Isolation Forest supports `.decision_function()` on new data cheaply.

**14. How did you pick the Isolation Forest contamination parameter?**
0.02 (expect ~2% of rows to be anomalous) — a starting assumption rather than a tuned value,
since there's no ground-truth anomaly label to optimize against in an unsupervised setting. I'd
validate this against domain expert feedback in a real deployment (does 2% match what
maintenance staff would independently flag as unusual?).

## Machine learning

**15. Walk me through your target variable and why 7 days.**
`failure_within_7d` — binary, 1 if the machine has a failure in (day, day+7]. Seven days is long
enough to schedule a technician and order parts, short enough that "at risk now" is
meaningfully different from "at risk eventually." The horizon is a config constant
(`FAILURE_HORIZON_DAYS`), easy to change and re-evaluate.

**16. What is data leakage, concretely, in your project, and how did you prevent it?**
Two kinds. Feature leakage: `days_to_next_failure` (the RUL label) and `machine_id` are
explicitly excluded from the classifier's feature set — the first literally restates the
outcome, the second would let a tree memorize specific machines' historical failure rates
instead of learning generalizable sensor patterns. Split leakage: I used a time-based split
(train on the first 80% of days, test on the last 20%) instead of a random row split, because a
machine's rolling 21-day average on day t is highly correlated with its value on day t+1 — a
random split would put near-duplicate rows in both sets and inflate every metric.

**17. Why compare three models instead of just picking XGBoost?**
Because the "obviously best" choice isn't always right, and reporting that is more honest and
more interesting than pretending otherwise. In my reference run, Random Forest edged out both
Logistic Regression and XGBoost on PR-AUC and ROC-AUC — but on an earlier regeneration of the
same simulator, Logistic Regression had won instead, with similar overall ROC-AUC either way. I
report both outcomes rather than picking whichever looks best after the fact: with a small
effective sample of positive events and one time-based split, the ranking among closely-matched
models is genuinely sensitive to the split, which itself is a useful thing to know before
committing to one model in production (see `docs/ml_methodology.md`).

**18. Explain precision vs. recall in this specific business context.**
Precision: of the machines the model flags as high-risk, what fraction actually fail within 7
days? Recall: of the machines that actually fail, what fraction did the model flag in advance?
In maintenance, a false negative (missed failure) usually costs far more than a false positive
(an unnecessary inspection) — my data shows emergency repairs cost ~8.8x preventive service, on
top of unplanned downtime. That's why I search the precision-recall curve for the
highest-precision threshold that still achieves ≥70% recall, rather than defaulting to 0.5.

**19. Your PR-AUC is ~0.07 — isn't that bad?**
Not in context. With a ~3.1-3.6% true positive rate, a zero-skill model scores PR-AUC roughly
equal to the base rate. ~0.07 is roughly double that — real, if modest, lift. ROC-AUC (~0.66) is
more
intuitive: a randomly chosen failing machine-day ranks higher-risk than a random non-failing one
about two-thirds of the time. I'd rather report an honest, moderate result with context than an
inflated headline number.

**20. What is class imbalance and how did you handle it?**
Only 3.5-3.6% of (machine, day) rows are positive. I used `class_weight="balanced"` (Logistic
Regression, Random Forest) and `scale_pos_weight` (XGBoost) to prevent the model from trivially
predicting "no failure" for everything, and evaluated with PR-AUC (more informative than
accuracy or even ROC-AUC alone at this imbalance level) alongside precision/recall/F1.

**21. What's Remaining Useful Life (RUL), and how did yours perform?**
RUL estimates days remaining until failure. Mine — an XGBoost regressor on
`days_to_next_failure`, capped at 60 days, trained only on rows with a known future failure
(right-censored) — does NOT beat a naive "predict the training mean" baseline (MAE 15.13 vs.
14.83 days). I report this directly rather than hiding it: a meaningful share of simulated
failures are wear-independent by design, so the exact day count is only weakly learnable even
though the binary classifier shows real skill. The lesson: not every modeling attempt succeeds,
and knowing when a metric like RUL isn't the right lever is itself a useful finding.

**22. What is SHAP, and why does the choice of explainer (Linear vs. Tree) matter?**
SHAP attributes a prediction to its input features using game-theoretic Shapley values.
`LinearExplainer` and `TreeExplainer` are different, more efficient approximations suited to
each model family — using the wrong one either errors out or gives meaningless results, so
`src/explainability/explain.py` picks automatically based on which model won.

**23. Tell me about a bug you actually hit and fixed.**
Early on, SHAP contributions for a single-row explanation came out as exactly zero — every
value. I'd built the SHAP "background" reference set from the same single row being explained,
so there was no distributional contrast to measure against (SHAP explains deviation FROM a
background). Fixed by building a fixed, independent 500-row population sample as the background,
cached per model. I verified the fix numerically (SHAP values summed to a non-zero delta
matching the model's actual prediction vs. its base rate), not just "it ran without an error."

**24. What's model drift, and how would you detect it here?**
The relationship between features and the target changing over time (e.g., a new machine model
introduced, a process change, seasonal effects) making a static model stale. I'd track the
prediction distribution over time (is the model suddenly flagging a very different % of the
fleet as high-risk?), population stability index on feature distributions between training and
current data, and recall on a rolling window of newly-resolved outcomes — none of this runs as
a live service in this project; it's documented as a known gap in `docs/deployment.md`.

## GenAI

**25. Describe your GenAI architecture and how you prevent hallucination.**
Retrieval-then-generate: question routing (regex intent matching) → a structured context dict
built ONLY from pre-computed reports (never raw tables, never a live model call) → either an LLM
or a deterministic local template, both constrained to cite only what's in that dict. If context
building fails (unknown machine, out-of-domain question), the response is hard-coded to
"Insufficient evidence in the available data" — tested directly (`test_out_of_domain_question_
returns_insufficient_evidence`).

**26. Why build a local (non-LLM) fallback mode at all?**
Zero cost, zero external dependency, and — because the fallback response is built via plain
f-strings directly from the context dict — every number in a fallback answer traces to one
specific line of Python, which is a genuinely useful property for auditability, not just a
cost-saving trick.

**27. What happens if the real LLM API call fails?**
`ask()` catches the exception and falls back to the same local template rather than surfacing a
raw API error — the six-section response format stays identical either way, so the app/API
consumer doesn't need to handle two different failure shapes.

**28. Why the FINDING/EVIDENCE/RISK/BUSINESS IMPACT/RECOMMENDED ACTION/LIMITATIONS format
specifically?**
It forces separation of "what the data shows" from "what we recommend doing about it," and the
mandatory LIMITATIONS section is a structural guard against overclaiming — every single response
has to state that this is a synthetic dataset and that probabilities/costs are estimates, not
guarantees.

## Business & decision logic

**29. Why a rule-based decision engine on top of the ML model instead of another model?**
Auditability. A plant manager (or an auditor) can read every IF/THEN branch and understand
exactly why a machine got a given priority. That trust matters more in a maintenance context
than squeezing out marginal accuracy from a black-box policy layer trained on top of another
model's output.

**30. Why percentile-based risk tiers instead of fixed probability thresholds?**
I hit this as a real bug: fixed cutoffs (e.g. >0.60 = HIGH) were tuned when probabilities
happened to average ~0.5 due to class-weighting. After I fixed probability calibration (see
Q31), true probabilities dropped to a realistic <15% range, and every machine started showing
as LOW priority. Percentile-based tiers (p90/p75/p50 of the current fleet) stay meaningful
regardless of the fleet's absolute risk level.

**31. What is probability calibration and why did you need it?**
`class_weight="balanced"` improves recall at a low base rate but shifts `predict_proba()` away
from true probabilities — average output was ~0.51 across the fleet despite a true 3.5% base
rate, which would make the health score call every machine "at risk." I fit an isotonic
regression mapping raw score → empirical failure frequency on the model's own held-out test
split, and apply it before any business-facing probability is shown.

**32. How did you turn risk into a dollar figure?**
`expected_failure_impact = expected_downtime_hours × downtime_cost_per_hour[criticality] +
expected_production_loss_units × avg_production_loss_value`, where
`expected_downtime_hours = failure_probability × typical_downtime_hours(machine_type)` (the
latter measured directly from generated failure history, not assumed). Unit costs are explicit,
documented planning assumptions (`config/settings.py`), never claimed as real observed prices.

**33. What's the difference between your decision engine and your optimizer?**
The decision engine assigns a priority/action to every machine independently (a classification
problem). The optimizer answers a different question — given a fixed daily technician capacity,
which SUBSET of at-risk machines should be serviced today to maximize total avoided loss? That's
a 0/1 knapsack problem, solved via dynamic programming, and in my reference run it beats a naive
"take the top-N most urgent" allocation by about 4.3% in captured value.

## Limitations & what's next

**34. What are the biggest limitations of this project?**
(1) Data is synthetic — absolute metrics don't transfer to claims about a real factory. (2) RUL
regression doesn't beat a naive baseline (reported honestly, not hidden). (3) Model calibration
reuses the test set (documented as a simplification; production would use a third split).
(4) No live model-monitoring service. (5) The knapsack scheduler assumes flat per-job duration.

**35. If you had another two weeks, what would you do?**
Three-way train/calibration/test split; monotonic-constrained gradient boosting for sensor-drift
features; real job-duration estimates in the optimizer; a scheduled drift-monitoring job instead
of a one-time evaluation; and actually exercising the real-LLM path (Anthropic/OpenAI) end-to-end
with a live key, since only the local fallback was tested in this build.

**36. How would you deploy this for real?**
Containerize the API (Dockerfile is provided but not yet validated against a live Docker
daemon — flagged honestly in `docs/deployment.md`), move the warehouse to managed PostgreSQL,
add scheduled retraining + drift monitoring, put the Streamlit app behind auth, and connect
Power BI via DirectQuery against Postgres for live refresh instead of static CSV exports.
