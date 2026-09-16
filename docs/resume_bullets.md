# Resume Bullets

All metrics below are real numbers produced by this project. No business outcome (e.g. "saved
the company $X") is claimed, since this is a synthetic dataset — bullets describe what was
*built* and what the system *demonstrably does*, not fabricated company impact.

## Data Analyst

- Built an end-to-end predictive maintenance analytics pipeline across 300 machines and 4
  plants, engineering a star-schema warehouse (14 tables, PostgreSQL-tested) and writing 27
  SQL queries (CTEs, window functions, rolling aggregates) to surface MTBF, MTTR, availability,
  and Pareto failure analysis.
- Designed and ran an automated data quality framework (21 validation rules covering
  uniqueness, referential integrity, and physical-value sanity) against 1.24M+ warehouse rows,
  producing an auditable quality report with severity-ranked findings.
- Conducted statistical analysis (t-tests, chi-square, 95% confidence intervals, SPC control
  limits) to validate or reject 7 maintenance hypotheses, correctly identifying that 2 of 7
  hypotheses (plant effect, machine age effect) were not statistically significant rather than
  overstating weak patterns.
- Built 6 interactive Power BI-ready data marts and 15+ DAX measures (Availability %, OEE, MTBF,
  MTTR, YoY/MoM trend) from a reproducible ETL pipeline, with a documented page-by-page dashboard
  build guide.

## Data Scientist

- Engineered a leakage-safe ML feature pipeline (63 features across 219K machine-day rows) with
  rolling 3/7/21-day sensor drift signals, and trained/compared 3 classifiers (Logistic
  Regression, Random Forest, XGBoost) for 7-day failure prediction under a strict time-aware
  train/test split, achieving ROC-AUC 0.664 / PR-AUC 0.070 (roughly 2x lift over the 3.6% base
  rate) with the selected model.
- Diagnosed and fixed a probability miscalibration bug caused by class-weighted logistic
  regression, implementing isotonic recalibration so business-facing risk scores reflected true
  failure likelihood rather than an artificially inflated decision-boundary shift.
- Built and evaluated a Remaining Useful Life regression model, and correctly identified and
  reported that it did not outperform a naive baseline — tracing the result to the underlying
  data-generating process rather than over-tuning to a misleading metric.
- Implemented dual anomaly detection (rolling z-score/IQR + Isolation Forest) and SHAP-based
  explainability (including a documented root-cause debug of a zero-contribution SHAP background
  bug), producing per-machine, human-readable risk narratives.

## BI Analyst / Power BI Developer

- Modeled a star schema (7 dimensions, 7 fact tables) suitable for Power BI import, including a
  marked date dimension and documented relationship diagram.
- Authored 15+ production-style DAX measures (Availability %, OEE, MTBF, MTTR, Failure Rate,
  Preventive/Corrective %, YoY/MoM time intelligence) and Power Query M load/transform steps.
- Designed a 7-page executive dashboard specification (Executive Overview, Machine Health,
  Predictive Maintenance, Failure Analysis, Maintenance Intelligence, Plant Performance, AI
  Decision Center) with exact visual-to-column mapping for reproducible dashboard recreation.
- Delivered curated, cleaned CSV data marts from a Python ETL pipeline, keeping the analytics
  layer decoupled from raw operational data.

## Business Analyst

- Translated ML-predicted failure risk into financial terms (expected downtime cost, production
  loss, potential avoided loss) via a documented cost model, surfacing a computed fleet-wide
  expected financial exposure estimate from a single risk snapshot.
- Designed a transparent, rule-based maintenance prioritization policy (auditable IF/THEN logic)
  bridging ML output and operational action, explicitly favoring recall over precision in
  threshold selection based on the ~8.8x cost differential between emergency and preventive
  maintenance (measured directly from generated maintenance records).
- Built a capacity-constrained scheduling optimizer (0/1 knapsack) that improved total avoided
  financial loss by roughly 4% over naive urgency-based scheduling under a fixed daily
  technician capacity.
- Authored a "Correlation vs. Causation" policy applied consistently across all model
  explanations and AI-generated outputs, preventing the system from overstating evidence as
  proof.
