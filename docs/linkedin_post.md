# LinkedIn Content

## Project launch post

I built an end-to-end predictive maintenance platform for a fictional manufacturer, and I want to
talk about the parts that don't usually make it into a portfolio README: the bugs I hit, and the
results that came out worse than I hoped.

**The problem.** Nova Manufacturing Group (a fictional 4-plant, 300-machine company I built for
this project) loses money to unplanned downtime and emergency repairs. The question: which
machines are likely to fail, when, why, what will it cost, and what should we do about it?

**The pipeline.** Raw sensor and maintenance data → a data quality engine (21 validation rules)
→ a PostgreSQL warehouse (I actually installed Postgres, applied the schema, and loaded 1.24
million rows to prove the schema works, not just wrote the DDL) → 27 SQL analytics queries →
leakage-safe ML feature engineering → three failure-prediction models compared → SHAP
explainability → a 0-100 health score → a financial impact model → a rule-based maintenance
decision engine → an AI analyst that answers questions grounded in the actual computed data (with
a free, zero-API-cost local mode) → a Streamlit app and FastAPI on top.

**What I'd rather share than hide:**

The Remaining Useful Life model I built doesn't beat a naive "predict the average" baseline. I
could have kept tuning until a chart looked better, or quietly dropped it from the writeup. I
didn't — I wrote up why, and what it taught me about which of my modeling assumptions to trust.

Class-weighted logistic regression gave me technically-valid probabilities that averaged ~51%
across a fleet where the real failure rate is 3.5%. Every machine looked "at risk." I found this
by actually checking the numbers the health score was producing before shipping it, traced it to
a calibration issue, and fixed it with isotonic regression.

My SHAP explanations came out as exactly zero for every feature on my first working version — I'd
built the background reference set from the same row I was explaining, so there was nothing to
compare against. An easy mistake, and a good reminder to verify explainability output
numerically, not just check that it runs.

**What actually works well:** a failure classifier with a real (if modest) ROC-AUC of 0.66 on a
genuinely hard, time-based holdout; 27 SQL queries verified against a live Postgres instance; a
knapsack-based maintenance scheduler that beats naive prioritization by ~4%; and an AI analyst
that correctly says "insufficient evidence" when asked something outside its data instead of
making something up.

Full writeup, code, and docs (including the bugs) on GitHub: [link]

#DataScience #MachineLearning #PredictiveMaintenance #SQL #PowerBI #Python #MLOps

---

## Short LinkedIn project description (for the Featured/Projects section)

**MaintainIQ — AI-Powered Predictive Maintenance Platform**
End-to-end analytics platform: synthetic industrial dataset (876K+ sensor readings, 300
machines) → PostgreSQL warehouse → 27 SQL analytics queries → ML failure prediction (time-aware
validation, SHAP explainability) → financial risk scoring → a grounded AI analyst → Streamlit
app + FastAPI + Power BI. Built and documented with an emphasis on honest reporting of
limitations (an RUL model that doesn't beat baseline, calibration bugs found and fixed) over
inflated metrics.

## GitHub repository description (short, for the repo's "About" field)

AI-powered predictive maintenance platform for a simulated multi-plant manufacturer — data
generation, SQL analytics, ML failure prediction with SHAP, anomaly detection, a grounded GenAI
analyst, Streamlit app, FastAPI, and Power BI, with an honestly-reported model card.

## Tagline

**From raw sensor data to a maintenance decision — with the receipts.**
