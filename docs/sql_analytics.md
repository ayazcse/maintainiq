# SQL Analytics

All 27 queries in [`sql/analytics/business_queries.sql`](../sql/analytics/business_queries.sql)
were written in PostgreSQL dialect and **actually executed against a live PostgreSQL 16 instance**
loaded with the full 1.24M-row warehouse (not just checked for syntax) — every one returned
successfully. Techniques used across the file: CTEs, window functions (`ROW_NUMBER`, `RANK`,
`LAG`), rolling aggregates (`ROWS BETWEEN ... PRECEDING`), percentiles (`PERCENTILE_CONT`),
conditional aggregation (`CASE WHEN` inside `SUM`), and date-bucketed trend queries.

## Sample results (real output from this dataset)

**Query 8 — Top failure modes (Pareto):**
```
   failure_type_name    |  n  | pct_of_all_failures | cumulative_pct
-------------------------+-----+----------------------+-----------------
 Motor Burnout           | 138 |                12.64 |           12.64
 Belt Failure            | 114 |                10.44 |           23.08
 Spindle Bearing Failure |  98 |                 8.97 |           32.05
 Hydraulic Seal Failure  |  94 |                 8.61 |           40.66
 Electrical Fault        |  93 |                 8.52 |           49.18
 ...
```
The top 5 failure modes account for very nearly half of all fleet-wide failures — a textbook
Pareto pattern that supports prioritizing root-cause investigation on a small number of failure
types rather than treating all 15 as equally important.

**Query 14 — Machine aging analysis (failure rate by installation-age bucket):**
```
 age_bucket | n_machines | n_failures | failures_per_machine
------------+------------+------------+-----------------------
 6y+        |         34 |        150 |                  4.41
 3-6y       |        102 |        426 |                  4.18
 1-3y       |        133 |        445 |                  3.35
 <1y        |         31 |         71 |                  2.29
```
A clean monotonic "older = more failures" trend here, consistent with the EDA statistical test
(`docs/eda_findings.md`, finding #6): a significant positive correlation between age and failure
count (r=0.269, p<0.001) in this final dataset. Worth noting honestly: an earlier development
run of the identical code (a different random regeneration of the same simulator) found this
same correlation test *not* significant — both results are disclosed in `docs/eda_findings.md`
as a real lesson in how sensitive a single hypothesis test can be to the specific dataset
snapshot it's run against.

**Query 19 — Plant reliability ranking:**
```
     plant_name      | failures_per_machine | reliability_rank
----------------------+-----------------------+-------------------
 Plant D - Pantnagar  |                  3.27 |                 1
 Plant A - Pune       |                  3.56 |                 2
 Plant B - Chennai    |                  3.69 |                 3
 Plant C - Ludhiana   |                  4.04 |                 4
```
Consistent with the EDA chi-square test result: plant-to-plant differences are real but not
statistically significant at p<0.05 (see `docs/eda_findings.md`) — the ranking is directionally
useful for prioritization but shouldn't be over-interpreted as "Plant C has a systemic problem."

## Portability note

The shipped local demo defaults to SQLite for zero-setup reproducibility. SQLite (3.25+, which
ships with Python 3.12/3.13) supports CTEs, window functions, and `LAG`/`LEAD` natively, so most
of this file runs unchanged. The one Postgres-only construct is `PERCENTILE_CONT` (query 15) —
noted inline in the SQL file with the pandas-based alternative used instead in
`src/statistics/eda.py`. To run this file exactly as written against a real database, set
`DB_ENGINE=postgres` in `.env` (see `docs/deployment.md` for setup) and connect any SQL client
(psql, DBeaver, Power BI) to it directly.

## Full query index

1. Machine utilization  2. Failure frequency by type  3. MTBF  4. MTTR  5. Availability by plant
6. Downtime by plant  7. Downtime by machine (top 20)  8. Failure mode Pareto  9. Failure trend
by month  10. Maintenance cost by month/type  11. Emergency vs preventive cost  12. Preventive vs
corrective split by plant  13. Repeat-failure-after-repair rate  14. Machine aging analysis
15. Sensor threshold breaches (p95)  16. Rolling 7-day vibration trend  17. Rolling 7-day
temperature trend  18. Pre-failure sensor behavior  19. Plant reliability ranking  20. Machine
criticality/downtime ranking  21. Production loss by plant  22. Failure cost by type
23. High-risk machines (criticality + recent failures)  24. Spare-parts-wait proxy
25. Maintenance backlog by priority  26. (bonus) Defect rate by age bucket  27. (bonus)
Technician workload
