# Business Logic

## Cost assumptions (all in `config/settings.py::COST_ASSUMPTIONS`)

These are **illustrative planning assumptions**, not observed real-world costs — they exist so
the business impact engine can produce a coherent, internally-consistent financial narrative,
not because they represent validated pricing for any real facility.

| Assumption | Value | Basis |
|---|---|---|
| Downtime cost/hour — LOW criticality | ₹4,000 | Planning assumption |
| Downtime cost/hour — MEDIUM | ₹9,000 | Planning assumption |
| Downtime cost/hour — HIGH | ₹18,000 | Planning assumption |
| Downtime cost/hour — CRITICAL | ₹32,000 | Planning assumption |
| Emergency vs. preventive cost multiplier | 2.6x (config) — **8.82x observed** in generated data | Config value; EDA measured the actual realized ratio directly from `fact_maintenance` (see `docs/eda_findings.md`, finding #7) — the two numbers differ because the config multiplier only scales *parts cost*, while labor cost also carries a 1.5x emergency premium and severity-scaled parts cost ranges compound the effect. This gap is worth noting explicitly rather than papering over. |
| Preventive inspection cost | ₹6,500 | Planning assumption |
| Avg. production loss value/unit | ₹180 | Planning assumption |

## Business impact formulas (`src/risk_engine/business_impact.py`)

```
typical_downtime_hours(machine_type)  = mean(downtime_hours) observed in fact_failures for that type
expected_downtime_hours               = failure_probability × typical_downtime_hours
expected_production_loss_units        = expected_downtime_hours × capacity_units_per_hour × 0.6
expected_failure_impact_inr           = expected_downtime_hours × downtime_cost_per_hour[criticality]
                                         + expected_production_loss_units × avg_production_loss_value_per_unit
potential_avoided_loss_inr            = max(0, expected_failure_impact_inr - preventive_intervention_cost_inr)
```

`typical_downtime_hours` and `failure_probability` are both derived from real computed
artifacts (the actual generated failure history, and the calibrated ML model respectively) —
only the unit cost assumptions above are external inputs.

## The maintenance decision engine's rule table

`src/recommendations/decision_engine.py::apply_decision_rules` — every branch, for the record:

| Condition | Priority | Action | Urgency |
|---|---|---|---|
| health_band = Critical, OR (risk ≥ p90 AND criticality ∈ {HIGH, CRITICAL}) | CRITICAL | Inspect within 24 hours; prepare spare parts | 24h |
| risk ≥ p90, OR (health_band = At Risk AND criticality ∈ {HIGH, CRITICAL}) | HIGH | Schedule inspection within 72 hours | 72h |
| risk ≥ p75 AND criticality ∈ {HIGH, CRITICAL} | HIGH | Schedule inspection within 72 hours (criticality-driven) | 72h |
| risk ≥ p75, OR health_band = At Risk | MEDIUM | Add to next routine maintenance window (2 weeks) | 336h |
| risk ≥ p50 | MEDIUM | Monitor closely | 336h |
| health_band = Healthy AND risk < p50 | LOW | No action — continue scheduled PM | — |
| (otherwise) | LOW | Continue monitoring | — |

**Why percentile-based (p90/p75/p50), not fixed probability cutoffs:** see
`docs/ml_methodology.md` — fixed cutoffs tuned against one probability scale silently stop
firing once probabilities are properly calibrated to a low true base rate. Percentile-based
tiers stay meaningful regardless of the fleet's overall risk level.

This is a deliberately simple, auditable rule table sitting on top of the ML model's output —
not another model. A plant manager (or an auditor) can read every branch and understand exactly
why a given machine got a given priority, which matters more in a maintenance context than
squeezing out marginal additional predictive accuracy from a black-box policy layer.

## Correlation vs. causation policy

Every place this project surfaces "why is this machine at risk" (root cause narratives, the
GenAI analyst, the SHAP explainability page) includes an explicit, unambiguous statement that:
1. The evidence shown is a statistical association the model learned (SHAP contribution), not a
   proven causal mechanism.
2. It should be used to prioritize *where to investigate*, not as a substitute for physical
   inspection.

This is policy, not an afterthought — see `src/risk_engine/root_cause.py`'s
`causal_disclaimer` field, which is generated fresh (referencing the actual top evidence item)
on every call rather than being a generic boilerplate sentence bolted on afterward.

## Financial exposure is expected value, not a guarantee

`expected_failure_impact_inr` is a probability-weighted estimate
(`P(failure) × cost_if_it_happens`), not a claim that the failure *will* happen or that this
exact amount *will* be spent. This distinction is stated in the app, the API responses (via the
GenAI analyst's LIMITATIONS section), and here.
