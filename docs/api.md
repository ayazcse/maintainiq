# API Reference

Local base URL: `http://127.0.0.1:8000`.

Start after generating the dataset and analytics outputs:

```powershell
python scripts\run_pipeline.py
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI documentation is available at `/docs`.

All business and sensor data in this portfolio project is synthetic. The telemetry alert
rules are configurable demonstration guardrails, not OEM-approved operating limits.

## Health and readiness

- `GET /health` — liveness; confirms the API process is running.
- `GET /ready` — readiness; returns 503 with missing artifact names until required data and
  reports exist.

## Fleet analytics

- `GET /kpis` — fleet-wide machine, health, failure, downtime, maintenance-cost, and
  expected-exposure summary.
- `GET /machines` — machine master data; filters: `plant_id`, `machine_type_id`,
  `criticality`; `limit` 1–300.
- `GET /machines/high-risk` — priority-ranked machines; `limit` 1–300.
- `GET /machines/{machine_id}` — machine profile and current recommendation; 404 if unknown.
- `GET /predictions` — per-machine probability, health band, and priority; `limit` 1–300.
- `GET /anomalies` — top simulated historical anomalies; `limit` 1–1000.
- `GET /maintenance/priorities` — recommendation queue; `limit` 1–300.
- `GET /failures` — failure history; optional `machine_id`, `limit` 1–2000.
- `GET /monitoring/drift` — retrospective PSI/KS/missingness report comparing early and late synthetic feature windows. This is not proof of concept drift or model performance loss.

All pagination limits are validated. Missing pipeline artifacts return 503 instead of an
unhandled file-not-found error.

## What-if scenario evaluation

- `GET /scenarios/economics` — per-machine expected-exposure and intervention-effectiveness sensitivity; `limit` 1–1000. These are assumptions, not realized savings.

### `POST /scenarios/evaluate`

In production, requires `X-MaintainIQ-Analyst-Token` matching `MAINTAINIQ_ANALYST_TOKEN`.

Accepts `machine_id` plus bounded deltas for vibration, temperature, average load, and
operating hours. It rebuilds the latest rolling sensor features, then compares baseline and
scenario probabilities using the persisted calibrated failure classifier. Out-of-training-range
features are returned as warnings. The output is model sensitivity analysis, not a physical or
causal forecast.

## Telemetry ingestion and processing

The local telemetry queue uses SQLite, a bounded pending-event count, unique event IDs,
payload hashes, and a single-process consumer. Replaying the same ID and payload is idempotent;
reusing an ID with a different payload returns 409. The queue is not a distributed broker.
The queue database is ephemeral on hosts without persistent storage.

### `POST /telemetry/ingest`

Accepts a single sensor event:

```json
{
  "event_id": "sensor-gateway-001-0001",
  "machine_id": "M-0001",
  "timestamp": "2025-12-31T23:59:00Z",
  "readings": {
    "vibration_mm_s": 8.2,
    "temperature_c": 91.0
  }
}
```

Allowed reading keys: `vibration_mm_s`, `temperature_c`, `pressure_bar`,
`rotational_speed_rpm`, `acoustic_db`, and `power_kw`.

Responses: 202 queued/already received; 404 unknown machine; 409 conflicting event ID;
422 invalid payload; 429 queue capacity reached; 503 machine dimension unavailable or production token not configured. In production, the `X-Telemetry-Ingest-Token` header must match `TELEMETRY_INGEST_TOKEN`.

### `POST /telemetry/process?batch_size=100`

Consumes 1–1000 pending events and creates illustrative rule-based alerts. This endpoint
is intended for a trusted local demonstration; authentication and a distributed worker
are required before exposing processing controls publicly. In production, `X-Telemetry-Admin-Token` must match `TELEMETRY_ADMIN_TOKEN`.

### `GET /telemetry/status`

Returns pending/processed counts, alert count, and latest receive timestamp.

### `GET /telemetry/alerts?limit=100`

Returns the newest rule-based alerts and the sensor signals that crossed configured demo
guardrails. Alert classification is explicitly marked `rule_based_demo_alert`.

Generate deterministic synthetic events locally:

```bash
python -m src.ingestion.telemetry_simulator --count 100 --seed 42 --process
```

## Maintenance work orders

- `GET /work-orders` — list simulated work orders; optional `status` and `limit`.
- `POST /work-orders` — create a proposed work order from a supplied machine/action/priority; machine ID must exist in the generated machine dimension.
- `POST /work-orders/from-recommendation/{machine_id}` — create a work order from the current
  recommendation for that machine.
- `PATCH /work-orders/{work_order_id}/transition` — move through the guarded state machine:
  proposed → approved → assigned → in progress → completed, with cancellation paths.
- `GET /work-orders/{work_order_id}/audit` — return the creation and transition history.

Work-order and document writes require `X-MaintainIQ-Admin-Token`; in production they fail
closed until `MAINTAINIQ_ADMIN_TOKEN` is configured. The analyst endpoint requires
`X-MaintainIQ-Analyst-Token` in production, backed by `MAINTAINIQ_ANALYST_TOKEN`. The local
SQLite register is a simulated CMMS workflow, not a real technician or maintenance system.

## Maintenance document retrieval

- `GET /documents` — list indexed manual metadata.
- `POST /documents` — upload PDF/TXT/Markdown (max 10 MB, PDF max 200 pages); requires
  `X-MaintainIQ-Admin-Token` in production.
- `POST /ask/manual` — TF-IDF lexical retrieval with source filename and page citations.
  Low-confidence retrieval abstains; the endpoint returns excerpts, not generated maintenance
  instructions.

Document content is treated as untrusted source text. The local retrieval baseline does not
execute embedded instructions and is not a semantic embedding/vector database. Manual index
storage is local and ephemeral unless a persistent disk is configured.

## Analyst

### `POST /ask`

Body: `{"question":"Which machines are most likely to fail?"}`.

Question length is restricted to 3–1000 characters and whitespace-only prompts are rejected.
The response identifies local fallback or provider mode. A provider-backed call requires
credentials supplied through environment variables; do not commit keys. In production, the API also requires the analyst access token.

## Testing

`tests/test_api.py`, `tests/test_telemetry_queue.py`, `tests/test_telemetry_simulator.py`,
`tests/test_work_orders.py`, `tests/test_digital_twin.py`, `tests/test_manual_library.py`, and
`tests/test_drift_monitoring.py` cover API validation, idempotency, work-order state transitions,
scenario feature rebuilding, cited retrieval/abstention, and historical drift diagnostics. The complete pytest suite
is run by GitHub Actions.
