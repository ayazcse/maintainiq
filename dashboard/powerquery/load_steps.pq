// ============================================================================
// MaintainIQ — Power Query (M) load steps
// Two options are shown below. Option A (folder of CSVs) is the fastest path
// for a portfolio review; Option B (direct DB connection) is how a real BI
// developer would connect for the full sensor-reading grain.
// ============================================================================

// ---- OPTION A: Import from dashboard/exports/*.csv -------------------------
// In Power BI Desktop: Get Data > Folder > point at MaintainIQ/dashboard/exports
// Then for each table, right-click > Edit, and apply per-table steps like this
// example for fact_failures.csv:

let
    Source = Csv.Document(
        File.Contents("C:\MaintainIQ\dashboard\exports\fact_failures.csv"),
        [Delimiter = ",", Columns = 9, Encoding = 65001, QuoteStyle = QuoteStyle.None]
    ),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    TypedColumns = Table.TransformColumnTypes(PromotedHeaders, {
        {"failure_id", type text}, {"machine_id", type text}, {"failure_type_id", type text},
        {"timestamp", type datetime}, {"severity", type text},
        {"downtime_hours", type number}, {"production_loss_units", Int64.Type},
        {"maintenance_id", type text}, {"wear_at_failure", type number}
    })
in
    TypedColumns

// Repeat the same pattern (PromoteHeaders + TransformColumnTypes with the
// correct column list) for every CSV in dashboard/exports/: dim_plant,
// dim_machine_type, dim_product, dim_failure_type, dim_maintenance_type,
// dim_date, dim_machine, fact_environmental, fact_failures,
// business_impact, maintenance_recommendations, optimized_schedule,
// machine_health_scores, data_quality_report.

// ---- dim_date: mark as a Date Table after import ---------------------------
// Model view > select dim_date > Mark as Date Table > pick the `date` column.
// This is required for the DAX time-intelligence measures (MoM/YoY) to work.

// ---- OPTION B: Direct database connection (full sensor-reading grain) ------
// For fact_sensor_readings, fact_operations, fact_production, fact_maintenance,
// and fact_work_orders at full native grain (these are not duplicated as CSV
// exports to keep the portfolio ZIP a reasonable size — see docs/powerbi.md):
//
//   SQLite (default local demo DB):
//     Get Data > ODBC > (requires a SQLite ODBC driver installed) >
//     point at data/processed/maintainiq.db
//
//   PostgreSQL (recommended for a full BI-developer-style connection —
//   this project's schema was built and tested against real Postgres 16):
//     Get Data > PostgreSQL database > server "localhost", database
//     "maintainiq" > enter credentials from your .env > select the tables
//     needed > Import (recommended for this data volume) or DirectQuery.
//
// See docs/deployment.md for exact PostgreSQL setup commands, and
// docs/powerbi.md for the full page-by-page dashboard build guide.

// ---- Relationships to create in Model view ---------------------------------
// dim_machine[machine_id]      -> fact_failures[machine_id]            (1:*)
// dim_machine[machine_id]      -> business_impact[machine_id]          (1:*)
// dim_machine[machine_id]      -> maintenance_recommendations[machine_id] (1:1)
// dim_machine[plant_id]        -> dim_plant[plant_id]                  (*:1)
// dim_machine[machine_type_id] -> dim_machine_type[machine_type_id]    (*:1)
// dim_failure_type[failure_type_id] -> fact_failures[failure_type_id]  (1:*)
// dim_date[date_id]            -> fact_environmental[date_id]          (1:*)
