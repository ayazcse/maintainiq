# Anomaly Detection

## Method choice (and why LOF was rejected for the production path)

Two complementary techniques, run together in `src/anomaly_detection/detect.py`:

**1. Rolling z-score / IQR (per machine, per sensor).** Each sensor's daily average is compared
to that specific machine's own trailing 21-day rolling mean/std (z-score, threshold |z|>3.5) and
independently to a 60-day rolling IQR fence. This is simple and, critically, **auditable** — a
maintenance engineer can look at "vibration is 4.2 standard deviations above this machine's own
recent baseline" and sanity-check it by eye. This is the right default for single-sensor
alerting precisely because it's boring and explainable.

**2. Isolation Forest (fleet-wide, multivariate).** Trained across all engineered sensor + drift
features together (not per-machine), contamination=0.02. This catches anomalies where *no single
sensor* is individually extreme but the *combination* is unusual — e.g., vibration and
temperature both moderately (not extremely) elevated while rotational speed is moderately
reduced, simultaneously. Each signal alone might sit inside 2 standard deviations and never trip
the z-score rule, but jointly represent a genuinely unusual operating state. This is the
higher-value signal for catching a novel degradation pattern a fixed per-sensor threshold would
miss by construction. Fleet-wide (not per-machine) training also lets it flag a machine
behaving unlike the rest of the fleet, not just unlike its own history — useful for a newly
installed or newly-drifting-from-peers machine with limited history of its own.

**Local Outlier Factor — considered, not used in the scoring path.** LOF is not natively
inductive: there's no cheap way to score a new row against a previously-fit reference set
without recomputing neighbor distances against the training set each time. That's a poor fit for
a system that needs to score new daily rows incrementally. LOF is kept available
(`src/anomaly_detection/detect.py::lof_scan`) for offline batch comparison, but Isolation Forest
is what actually runs in the scoring path — a deliberate choice, not an oversight.

## Severity scoring

`severity_from_scores()` combines both signals into a single blended score
(`0.5 × univariate/6 + 0.5 × multivariate/100`, clipped to [0,1]) and buckets into
LOW/MEDIUM/HIGH/CRITICAL. Neither signal alone determines severity — a machine has to show up
as unusual on both the "compared to itself" and "compared to the fleet" views to reach the
highest bands.

## Output

Per (machine, date): `univariate_anomaly_score` (max |z-score| across sensors),
`univariate_anomaly_flag`, `contributing_signals` (which specific sensors tripped the
univariate rule — e.g. `"acoustic_db,vibration_mm_s"`), `multivariate_anomaly_score` (0-100,
Isolation Forest, min-max scaled for business readability), `severity`.

## Cross-check against the EDA baseline

The EDA module's independent SPC analysis (`docs/eda_findings.md`, finding #5) found 0.43% of
raw vibration readings fall outside ±3σ control limits fleet-wide — a similar order of magnitude
to this module's flag rate, which is a useful sanity check that the two independently-built
statistical views of "how much of this fleet is behaving abnormally" roughly agree.

## A concrete example from this dataset

Machine **M-0026** (Compressor, Plant B) shows up as a top-10 anomaly early in the simulated
period, is independently ranked in the top 10 for financial exposure by the business impact
engine, and is flagged **CRITICAL** priority by the maintenance decision engine — with the root
cause narrative pointing to rising vibration (mean, peak, and rolling 3-/7-day averages are the
top 4 SHAP contributors to its 61% failure probability) and machine age as the leading evidence.
Three independently-built components (anomaly detection, business impact, decision engine)
converging on the same machine, with a coherent physical story (vibration drift) behind it, is a
good sign the signal is real rather than a coincidence in one module's scoring — though with a
synthetic dataset this should be read as "the pipeline is internally consistent," not as
evidence about any real machine.
