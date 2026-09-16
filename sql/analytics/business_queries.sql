-- ============================================================================
-- MaintainIQ — Business SQL Analytics Library (PostgreSQL dialect)
-- ============================================================================
-- Every query below was executed against a live PostgreSQL 16 instance loaded
-- with the full synthetic warehouse (see docs/sql_analytics.md for sample
-- output and commentary). They are grouped by theme and numbered to match
-- the project brief. Techniques used across this file: CTEs, window
-- functions (ROW_NUMBER/RANK/LAG/LEAD), rolling aggregates, percentiles
-- (PERCENTILE_CONT), date-bucketed trends, and conditional aggregation.
--
-- NOTE ON PORTABILITY: the shipped local demo pipeline defaults to SQLite
-- (zero-setup). SQLite supports most of this file (CTEs, window functions,
-- LAG/LEAD are all fine in SQLite 3.25+), with two exceptions noted inline:
-- PERCENTILE_CONT (Q17) and TRUNCATE-related admin statements. Where a query
-- is Postgres-only, a SQLite-compatible approach is described in comments.
-- ============================================================================


-- 1. Machine utilization (avg load %, uptime %) by machine, last 90 days of data
SELECT
    m.machine_id, m.machine_type_id, m.plant_id,
    ROUND(AVG(o.avg_load_percent)::numeric, 2) AS avg_load_pct,
    ROUND(100.0 * SUM(CASE WHEN o.uptime_flag THEN 1 ELSE 0 END) / COUNT(*), 2) AS uptime_pct
FROM fact_operations o
JOIN dim_machine m ON m.machine_id = o.machine_id
JOIN dim_date d ON d.date_id = o.date_id
WHERE d.date >= (SELECT MAX(date) - INTERVAL '90 days' FROM dim_date)
GROUP BY m.machine_id, m.machine_type_id, m.plant_id
ORDER BY avg_load_pct DESC;


-- 2. Failure frequency by machine type
SELECT mt.machine_type_name, COUNT(*) AS failure_count,
       ROUND(COUNT(*)::numeric / COUNT(DISTINCT m.machine_id), 2) AS failures_per_machine
FROM fact_failures f
JOIN dim_machine m ON m.machine_id = f.machine_id
JOIN dim_machine_type mt ON mt.machine_type_id = m.machine_type_id
GROUP BY mt.machine_type_name
ORDER BY failure_count DESC;


-- 3. MTBF (Mean Time Between Failures, in days) per machine
WITH ordered_failures AS (
    SELECT machine_id, "timestamp",
           LAG("timestamp") OVER (PARTITION BY machine_id ORDER BY "timestamp") AS prev_ts
    FROM fact_failures
)
SELECT machine_id,
       ROUND(AVG(EXTRACT(EPOCH FROM ("timestamp" - prev_ts)) / 86400.0)::numeric, 1) AS mtbf_days,
       COUNT(*) AS failure_count
FROM ordered_failures
WHERE prev_ts IS NOT NULL
GROUP BY machine_id
HAVING COUNT(*) >= 2
ORDER BY mtbf_days ASC;


-- 4. MTTR (Mean Time To Repair, in hours) per machine type
SELECT mt.machine_type_name,
       ROUND(AVG(f.downtime_hours)::numeric, 2) AS mttr_hours,
       COUNT(*) AS n_failures
FROM fact_failures f
JOIN dim_machine m ON m.machine_id = f.machine_id
JOIN dim_machine_type mt ON mt.machine_type_id = m.machine_type_id
GROUP BY mt.machine_type_name
ORDER BY mttr_hours DESC;


-- 5. Availability % by plant = (scheduled_hours - downtime_hours) / scheduled_hours
WITH downtime AS (
    SELECT m.plant_id, SUM(f.downtime_hours) AS total_downtime_hours
    FROM fact_failures f JOIN dim_machine m ON m.machine_id = f.machine_id
    GROUP BY m.plant_id
),
scheduled AS (
    SELECT m.plant_id, COUNT(DISTINCT m.machine_id) * (SELECT COUNT(*) FROM dim_date) * 24.0 AS scheduled_hours
    FROM dim_machine m GROUP BY m.plant_id
)
SELECT p.plant_name,
       ROUND(100.0 * (s.scheduled_hours - COALESCE(dt.total_downtime_hours,0)) / s.scheduled_hours, 3) AS availability_pct
FROM scheduled s
JOIN dim_plant p ON p.plant_id = s.plant_id
LEFT JOIN downtime dt ON dt.plant_id = s.plant_id
ORDER BY availability_pct ASC;


-- 6. Downtime hours by plant
SELECT p.plant_name, ROUND(SUM(f.downtime_hours)::numeric, 1) AS total_downtime_hours,
       COUNT(*) AS failure_count
FROM fact_failures f
JOIN dim_machine m ON m.machine_id = f.machine_id
JOIN dim_plant p ON p.plant_id = m.plant_id
GROUP BY p.plant_name
ORDER BY total_downtime_hours DESC;


-- 7. Downtime hours by machine (top 20 worst offenders)
SELECT f.machine_id, m.machine_type_id, ROUND(SUM(f.downtime_hours)::numeric, 1) AS total_downtime_hours,
       COUNT(*) AS n_failures
FROM fact_failures f JOIN dim_machine m ON m.machine_id = f.machine_id
GROUP BY f.machine_id, m.machine_type_id
ORDER BY total_downtime_hours DESC
LIMIT 20;


-- 8. Top failure modes fleet-wide (Pareto)
SELECT ft.failure_type_name, COUNT(*) AS n,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_of_all_failures,
       ROUND(100.0 * SUM(COUNT(*)) OVER (ORDER BY COUNT(*) DESC) / SUM(COUNT(*)) OVER (), 2) AS cumulative_pct
FROM fact_failures f JOIN dim_failure_type ft ON ft.failure_type_id = f.failure_type_id
GROUP BY ft.failure_type_name
ORDER BY n DESC;


-- 9. Failure trend by month
SELECT DATE_TRUNC('month', "timestamp")::date AS month, COUNT(*) AS failures,
       ROUND(SUM(downtime_hours)::numeric, 1) AS downtime_hours
FROM fact_failures
GROUP BY 1 ORDER BY 1;


-- 10. Total maintenance cost by month and type
SELECT DATE_TRUNC('month', "timestamp")::date AS month, maintenance_type_id,
       ROUND(SUM(parts_cost + labor_cost)::numeric, 0) AS total_cost
FROM fact_maintenance
GROUP BY 1, 2
ORDER BY 1, 2;


-- 11. Emergency maintenance cost vs preventive cost (conditional aggregation)
SELECT
    SUM(CASE WHEN maintenance_type_id = 'EMERGENCY' THEN parts_cost + labor_cost ELSE 0 END) AS emergency_cost,
    SUM(CASE WHEN maintenance_type_id = 'PREVENTIVE' THEN parts_cost + labor_cost ELSE 0 END) AS preventive_cost,
    ROUND(
      SUM(CASE WHEN maintenance_type_id = 'EMERGENCY' THEN parts_cost + labor_cost ELSE 0 END) /
      NULLIF(SUM(CASE WHEN maintenance_type_id = 'PREVENTIVE' THEN parts_cost + labor_cost ELSE 0 END), 0)
    ::numeric, 2) AS emergency_to_preventive_ratio
FROM fact_maintenance;


-- 12. Preventive vs corrective/emergency maintenance split by plant
SELECT p.plant_name,
       ROUND(100.0 * SUM(CASE WHEN mt2.maintenance_type_id = 'PREVENTIVE' THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct_preventive,
       ROUND(100.0 * SUM(CASE WHEN mt2.maintenance_type_id IN ('CORRECTIVE','EMERGENCY') THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct_corrective
FROM fact_maintenance mt2
JOIN dim_machine m ON m.machine_id = mt2.machine_id
JOIN dim_plant p ON p.plant_id = m.plant_id
GROUP BY p.plant_name;


-- 13. Maintenance effectiveness: does a machine fail again soon after a repair?
-- (failures occurring within 30 days of a completed corrective/emergency repair)
WITH repairs AS (
    SELECT machine_id, "timestamp" AS repair_ts
    FROM fact_maintenance
    WHERE maintenance_type_id IN ('CORRECTIVE','EMERGENCY') AND outcome = 'COMPLETED'
)
SELECT COUNT(*) AS repeat_failures_within_30d
FROM fact_failures f
JOIN repairs r ON r.machine_id = f.machine_id
             AND f."timestamp" > r.repair_ts
             AND f."timestamp" <= r.repair_ts + INTERVAL '30 days';


-- 14. Machine aging analysis: failure rate by installation-age bucket
SELECT
    CASE
        WHEN (m.installation_date <= '2024-01-01'::date - INTERVAL '6 years') THEN '6y+'
        WHEN (m.installation_date <= '2024-01-01'::date - INTERVAL '3 years') THEN '3-6y'
        WHEN (m.installation_date <= '2024-01-01'::date - INTERVAL '1 year')  THEN '1-3y'
        ELSE '<1y'
    END AS age_bucket,
    COUNT(DISTINCT m.machine_id) AS n_machines,
    COUNT(f.failure_id) AS n_failures,
    ROUND(COUNT(f.failure_id)::numeric / COUNT(DISTINCT m.machine_id), 2) AS failures_per_machine
FROM dim_machine m
LEFT JOIN fact_failures f ON f.machine_id = m.machine_id
GROUP BY 1
ORDER BY failures_per_machine DESC;


-- 15. Sensor threshold breaches (vibration > 95th percentile of its own machine-type distribution)
WITH type_thresholds AS (
    SELECT m.machine_type_id,
           PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY s.vibration_mm_s) AS p95_vibration
    FROM fact_sensor_readings s JOIN dim_machine m ON m.machine_id = s.machine_id
    GROUP BY m.machine_type_id
)
SELECT s.machine_id, COUNT(*) AS breach_count
FROM fact_sensor_readings s
JOIN dim_machine m ON m.machine_id = s.machine_id
JOIN type_thresholds t ON t.machine_type_id = m.machine_type_id
WHERE s.vibration_mm_s > t.p95_vibration
GROUP BY s.machine_id
ORDER BY breach_count DESC
LIMIT 25;
-- SQLite note: PERCENTILE_CONT is unavailable; compute the threshold in pandas
-- (see src/statistics/eda.py) and pass it in, or approximate with NTILE.


-- 16. Rolling 7-day vibration trend per machine (window function, daily grain)
WITH daily AS (
    SELECT machine_id, DATE("timestamp") AS d, AVG(vibration_mm_s) AS avg_vibration
    FROM fact_sensor_readings GROUP BY machine_id, DATE("timestamp")
)
SELECT machine_id, d,
       AVG(avg_vibration) OVER (PARTITION BY machine_id ORDER BY d
                                 ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS rolling_7d_vibration
FROM daily
ORDER BY machine_id, d;


-- 17. Rolling 7-day temperature trend per machine
WITH daily AS (
    SELECT machine_id, DATE("timestamp") AS d, AVG(temperature_c) AS avg_temp
    FROM fact_sensor_readings GROUP BY machine_id, DATE("timestamp")
)
SELECT machine_id, d,
       AVG(avg_temp) OVER (PARTITION BY machine_id ORDER BY d
                            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS rolling_7d_temp
FROM daily
ORDER BY machine_id, d;


-- 18. Pre-failure sensor behaviour: avg vibration in the 7 days before each failure
-- vs. that machine's trailing 90-day baseline (evidence for the "wear drifts before
-- failure" hypothesis used throughout the EDA / model features).
WITH fail_events AS (
    SELECT failure_id, machine_id, "timestamp" AS fail_ts FROM fact_failures
),
near_window AS (
    SELECT fe.failure_id, AVG(s.vibration_mm_s) AS near_vibration
    FROM fail_events fe
    JOIN fact_sensor_readings s ON s.machine_id = fe.machine_id
        AND s."timestamp" >= fe.fail_ts - INTERVAL '7 days' AND s."timestamp" < fe.fail_ts
    GROUP BY fe.failure_id
),
baseline_window AS (
    SELECT fe.failure_id, AVG(s.vibration_mm_s) AS baseline_vibration
    FROM fail_events fe
    JOIN fact_sensor_readings s ON s.machine_id = fe.machine_id
        AND s."timestamp" >= fe.fail_ts - INTERVAL '90 days' AND s."timestamp" < fe.fail_ts - INTERVAL '30 days'
    GROUP BY fe.failure_id
)
SELECT n.failure_id, ROUND(n.near_vibration::numeric,3) AS near_vibration,
       ROUND(b.baseline_vibration::numeric,3) AS baseline_vibration,
       ROUND((n.near_vibration - b.baseline_vibration)::numeric,3) AS delta
FROM near_window n JOIN baseline_window b ON b.failure_id = n.failure_id
ORDER BY delta DESC;


-- 19. Plant reliability ranking (composite: availability + MTBF, RANK window function)
WITH plant_mtbf AS (
    SELECT m.plant_id, COUNT(f.failure_id)::numeric / NULLIF(COUNT(DISTINCT m.machine_id),0) AS failures_per_machine
    FROM dim_machine m LEFT JOIN fact_failures f ON f.machine_id = m.machine_id
    GROUP BY m.plant_id
)
SELECT p.plant_name, ROUND(pm.failures_per_machine::numeric,2) AS failures_per_machine,
       RANK() OVER (ORDER BY pm.failures_per_machine ASC) AS reliability_rank
FROM plant_mtbf pm JOIN dim_plant p ON p.plant_id = pm.plant_id
ORDER BY reliability_rank;


-- 20. Machine criticality ranking by financial exposure (failures x downtime x criticality weight)
SELECT m.machine_id, m.criticality, COUNT(f.failure_id) AS n_failures,
       ROUND(SUM(f.downtime_hours)::numeric,1) AS total_downtime_hours,
       RANK() OVER (ORDER BY SUM(f.downtime_hours) DESC NULLS LAST) AS downtime_rank
FROM dim_machine m LEFT JOIN fact_failures f ON f.machine_id = m.machine_id
WHERE m.criticality IN ('HIGH','CRITICAL')
GROUP BY m.machine_id, m.criticality
ORDER BY total_downtime_hours DESC NULLS LAST
LIMIT 25;


-- 21. Production loss due to failures, by plant
SELECT p.plant_name, SUM(f.production_loss_units) AS total_units_lost
FROM fact_failures f JOIN dim_machine m ON m.machine_id = f.machine_id
JOIN dim_plant p ON p.plant_id = m.plant_id
GROUP BY p.plant_name ORDER BY total_units_lost DESC;


-- 22. Total failure cost (parts + labor of the linked repair) by failure type
SELECT ft.failure_type_name,
       COUNT(*) AS n,
       ROUND(SUM(mt3.parts_cost + mt3.labor_cost)::numeric,0) AS total_repair_cost,
       ROUND(AVG(mt3.parts_cost + mt3.labor_cost)::numeric,0) AS avg_repair_cost
FROM fact_failures f
JOIN dim_failure_type ft ON ft.failure_type_id = f.failure_type_id
JOIN fact_maintenance mt3 ON mt3.maintenance_id = f.maintenance_id
GROUP BY ft.failure_type_name
ORDER BY total_repair_cost DESC;


-- 23. High-risk machines: elevated failure rate AND high criticality (current snapshot logic)
SELECT m.machine_id, m.criticality, m.machine_type_id,
       COUNT(f.failure_id) AS failures_last_180d
FROM dim_machine m
JOIN fact_failures f ON f.machine_id = m.machine_id
    AND f."timestamp" >= (SELECT MAX("timestamp") - INTERVAL '180 days' FROM fact_failures)
WHERE m.criticality IN ('HIGH','CRITICAL')
GROUP BY m.machine_id, m.criticality, m.machine_type_id
HAVING COUNT(f.failure_id) >= 2
ORDER BY failures_last_180d DESC;


-- 24. Spare-parts-related maintenance delay proxy: repair duration vs downtime
-- (a large gap between downtime_hours and repair duration suggests wait time,
-- e.g. for parts, rather than active repair work)
SELECT f.failure_id, f.machine_id, f.downtime_hours, mt4.duration_hours,
       ROUND((f.downtime_hours - mt4.duration_hours)::numeric,2) AS estimated_wait_hours
FROM fact_failures f
JOIN fact_maintenance mt4 ON mt4.maintenance_id = f.maintenance_id
WHERE (f.downtime_hours - mt4.duration_hours) > 10
ORDER BY estimated_wait_hours DESC
LIMIT 25;


-- 25. Maintenance backlog: open work orders by age and priority
SELECT wo.priority,
       COUNT(*) AS n_open,
       ROUND(AVG(EXTRACT(EPOCH FROM ((SELECT MAX(created_at) FROM fact_work_orders) - wo.created_at)) / 86400.0)::numeric,1) AS avg_age_days
FROM fact_work_orders wo
WHERE wo.status = 'OPEN'
GROUP BY wo.priority
ORDER BY avg_age_days DESC;


-- 26. (bonus) Defect rate vs machine wear proxy: production defect rate trend by machine age bucket
SELECT
    CASE
        WHEN (m.installation_date <= '2024-01-01'::date - INTERVAL '6 years') THEN '6y+'
        WHEN (m.installation_date <= '2024-01-01'::date - INTERVAL '3 years') THEN '3-6y'
        WHEN (m.installation_date <= '2024-01-01'::date - INTERVAL '1 year')  THEN '1-3y'
        ELSE '<1y'
    END AS age_bucket,
    ROUND(AVG(pr.defect_rate)::numeric, 4) AS avg_defect_rate
FROM fact_production pr JOIN dim_machine m ON m.machine_id = pr.machine_id
GROUP BY 1 ORDER BY avg_defect_rate DESC;


-- 27. (bonus) Technician workload — number of maintenance events handled, total labor hours
SELECT technician, COUNT(*) AS jobs, ROUND(SUM(duration_hours)::numeric,1) AS total_hours
FROM fact_maintenance
GROUP BY technician
ORDER BY jobs DESC
LIMIT 15;
