from fastapi.testclient import TestClient

from tests.conftest import requires_reports


@requires_reports
class TestAPI:
    @classmethod
    def setup_class(cls):
        from src.api.main import app
        cls.client = TestClient(app)

    def test_health(self):
        r = self.client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_readiness(self):
        r = self.client.get("/ready")
        assert r.status_code == 200
        assert r.json()["status"] == "ready"

    def test_machine_limit_must_be_positive(self):
        r = self.client.get("/machines?limit=0")
        assert r.status_code == 422

    def test_ask_rejects_blank_question(self):
        r = self.client.post("/ask", json={"question": "   "})
        assert r.status_code == 422

    def test_ask_rejects_oversized_question(self):
        r = self.client.post("/ask", json={"question": "x" * 1001})
        assert r.status_code == 422

    def test_kpis(self):
        r = self.client.get("/kpis")
        assert r.status_code == 200
        body = r.json()
        assert body["total_machines"] > 0
        assert 0 <= body["avg_health_score"] <= 100

    def test_machines_list(self):
        r = self.client.get("/machines?limit=5")
        assert r.status_code == 200
        assert len(r.json()) <= 5

    def test_machines_filter_by_criticality(self):
        r = self.client.get("/machines?criticality=CRITICAL")
        assert r.status_code == 200
        for m in r.json():
            assert m["criticality"] == "CRITICAL"

    def test_machine_detail_found(self):
        machines = self.client.get("/machines?limit=1").json()
        mid = machines[0]["machine_id"]
        r = self.client.get(f"/machines/{mid}")
        assert r.status_code == 200
        assert r.json()["machine_id"] == mid

    def test_machine_detail_not_found(self):
        r = self.client.get("/machines/M-9999")
        assert r.status_code == 404

    def test_high_risk_machines(self):
        r = self.client.get("/machines/high-risk?limit=10")
        assert r.status_code == 200
        assert len(r.json()) <= 10

    def test_predictions(self):
        r = self.client.get("/predictions?limit=5")
        assert r.status_code == 200
        for row in r.json():
            assert 0 <= row["failure_probability"] <= 1

    def test_anomalies(self):
        r = self.client.get("/anomalies?limit=5")
        assert r.status_code == 200

    def test_maintenance_priorities(self):
        r = self.client.get("/maintenance/priorities?limit=5")
        assert r.status_code == 200

    def test_failures(self):
        r = self.client.get("/failures?limit=5")
        assert r.status_code == 200

    def test_manual_upload_and_cited_query_api(self, monkeypatch, tmp_path):
        from src.llm import manual_library

        monkeypatch.setattr(
            manual_library, "_index_path",
            lambda index_path=None: tmp_path / "manual_index.json",
        )
        uploaded = self.client.post(
            "/documents",
            files={"file": (
                "bearing_manual.txt",
                b"The bearing must be lubricated every 500 operating hours.",
                "text/plain",
            )},
        )
        assert uploaded.status_code == 201
        assert uploaded.json()["chunks"] >= 1

        documents = self.client.get("/documents")
        assert documents.status_code == 200
        assert documents.json()[0]["source_name"] == "bearing_manual.txt"

        answer = self.client.post("/ask/manual", json={
            "question": "When should the bearing be lubricated?",
            "top_k": 3,
        })
        assert answer.status_code == 200
        assert answer.json()["abstained"] is False
        assert answer.json()["results"][0]["page"] == 1

    def test_manual_upload_requires_admin_token_in_production(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "production")
        monkeypatch.delenv("MAINTAINIQ_ADMIN_TOKEN", raising=False)
        response = self.client.post(
            "/documents",
            files={"file": ("manual.txt", b"Maintenance manual.", "text/plain")},
        )
        assert response.status_code == 503

    def test_work_order_api_lifecycle_and_audit(self, monkeypatch, tmp_path):
        from src.operations import work_orders

        monkeypatch.setattr(
            work_orders, "_database_path",
            lambda db_path=None: tmp_path / "api-work-orders.sqlite3",
        )
        machine_id = self.client.get("/machines?limit=1").json()[0]["machine_id"]
        created = self.client.post(
            f"/work-orders/from-recommendation/{machine_id}",
            json={"actor": "planner", "reason": "Approved synthetic demo action."},
        )
        assert created.status_code == 200
        work_order_id = created.json()["work_order_id"]

        approved = self.client.patch(
            f"/work-orders/{work_order_id}/transition",
            json={"to_status": "approved", "actor": "supervisor", "reason": "Reviewed."},
        )
        assert approved.status_code == 200
        assigned = self.client.patch(
            f"/work-orders/{work_order_id}/transition",
            json={
                "to_status": "assigned", "actor": "supervisor",
                "reason": "Assigned in demo.", "assigned_to": "tech-01",
            },
        )
        assert assigned.status_code == 200
        completed = self.client.patch(
            f"/work-orders/{work_order_id}/transition",
            json={"to_status": "in_progress", "actor": "tech-01", "reason": "Started."},
        )
        assert completed.status_code == 200
        completed = self.client.patch(
            f"/work-orders/{work_order_id}/transition",
            json={"to_status": "completed", "actor": "tech-01", "reason": "Completed in simulation."},
        )
        assert completed.status_code == 200
        assert completed.json()["status"] == "completed"

        audit = self.client.get(f"/work-orders/{work_order_id}/audit")
        assert audit.status_code == 200
        assert [entry["to_status"] for entry in audit.json()] == [
            "proposed", "approved", "assigned", "in_progress", "completed"
        ]

    def test_work_order_write_requires_admin_token_in_production(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "production")
        monkeypatch.delenv("MAINTAINIQ_ADMIN_TOKEN", raising=False)
        response = self.client.post("/work-orders", json={
            "machine_id": "M-0001",
            "title": "Inspect machine",
            "action": "Inspect and record findings.",
            "priority": "HIGH",
            "actor": "planner",
            "reason": "Synthetic demo test.",
        })
        assert response.status_code == 503

    def test_scenario_economics_endpoint(self):
        response = self.client.get("/scenarios/economics?limit=1")
        assert response.status_code == 200
        row = response.json()[0]
        assert "break_even_effectiveness" in row
        assert "net_expected_value_50pct_inr" in row

    def test_scenario_endpoint_returns_model_sensitivity(self):
        machine_id = self.client.get("/machines?limit=1").json()[0]["machine_id"]
        response = self.client.post("/scenarios/evaluate", json={
            "machine_id": machine_id,
            "delta_vibration_mm_s": 1.0,
            "delta_temperature_c": 5.0,
        })
        assert response.status_code == 200
        body = response.json()
        assert body["machine_id"] == machine_id
        assert 0 <= body["baseline_failure_probability"] <= 1
        assert 0 <= body["scenario_failure_probability"] <= 1
        assert "out_of_training_range_warnings" in body
        assert "not a causal" in body["interpretation"]

    def test_scenario_endpoint_requires_analyst_token_in_production(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "production")
        monkeypatch.delenv("MAINTAINIQ_ANALYST_TOKEN", raising=False)
        response = self.client.post("/scenarios/evaluate", json={
            "machine_id": "M-0001",
            "delta_vibration_mm_s": 1.0,
        })
        assert response.status_code == 503

    def test_manual_work_order_rejects_unknown_machine(self):
        response = self.client.post("/work-orders", json={
            "machine_id": "M-DOES-NOT-EXIST",
            "title": "Inspect unknown machine",
            "action": "Inspect and record findings.",
            "priority": "HIGH",
            "actor": "planner",
            "reason": "Validation test.",
        })
        assert response.status_code == 404

    def test_scenario_endpoint_rejects_out_of_bounds_inputs(self):
        response = self.client.post("/scenarios/evaluate", json={
            "machine_id": "M-0001",
            "delta_vibration_mm_s": 100.0,
        })
        assert response.status_code == 422

    def test_historical_drift_endpoint(self):
        response = self.client.get("/monitoring/drift")
        assert response.status_code == 200
        body = response.json()
        assert body["report_type"] == "historical_feature_distribution_shift"
        assert "features" in body

    def test_telemetry_ingest_process_and_alerts(self, monkeypatch, tmp_path):
        from src.ingestion import telemetry

        monkeypatch.setattr(
            telemetry, "_database_path",
            lambda db_path=None: tmp_path / "api-telemetry.sqlite3",
        )
        machine_id = self.client.get("/machines?limit=1").json()[0]["machine_id"]
        payload = {
            "event_id": "api-telemetry-event-001",
            "machine_id": machine_id,
            "timestamp": "2025-01-01T00:00:00Z",
            "readings": {"vibration_mm_s": 8.2, "temperature_c": 91.0},
        }

        first = self.client.post("/telemetry/ingest", json=payload)
        replay = self.client.post("/telemetry/ingest", json=payload)
        assert first.status_code == 202
        assert first.json()["duplicate"] is False
        assert replay.status_code == 202
        assert replay.json()["duplicate"] is True

        processed = self.client.post("/telemetry/process?batch_size=10")
        assert processed.status_code == 200
        assert processed.json() == {"processed": 1, "alerts_created": 1}
        status = self.client.get("/telemetry/status")
        assert status.json()["pending"] == 0
        assert status.json()["alerts"] == 1
        alerts = self.client.get("/telemetry/alerts?limit=10")
        assert alerts.status_code == 200
        assert alerts.json()[0]["classification"] == "rule_based_demo_alert"

    def test_telemetry_rejects_unknown_machine(self):
        response = self.client.post("/telemetry/ingest", json={
            "event_id": "unknown-machine-event",
            "machine_id": "M-DOES-NOT-EXIST",
            "timestamp": "2025-01-01T00:00:00Z",
            "readings": {"vibration_mm_s": 2.0},
        })
        assert response.status_code == 404

    def test_telemetry_ingest_requires_token_in_production(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "production")
        monkeypatch.delenv("TELEMETRY_INGEST_TOKEN", raising=False)
        machine_id = self.client.get("/machines?limit=1").json()[0]["machine_id"]
        response = self.client.post("/telemetry/ingest", json={
            "event_id": "production-token-required",
            "machine_id": machine_id,
            "timestamp": "2025-01-01T00:00:00Z",
            "readings": {"vibration_mm_s": 2.0},
        })
        assert response.status_code == 503

    def test_telemetry_rejects_unsupported_sensor(self):
        machine_id = self.client.get("/machines?limit=1").json()[0]["machine_id"]
        response = self.client.post("/telemetry/ingest", json={
            "event_id": "unsupported-sensor-event",
            "machine_id": machine_id,
            "timestamp": "2025-01-01T00:00:00Z",
            "readings": {"unknown_sensor": 2.0},
        })
        assert response.status_code == 422

    def test_analyst_api_requires_token_in_production(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "production")
        monkeypatch.delenv("MAINTAINIQ_ANALYST_TOKEN", raising=False)
        response = self.client.post(
            "/ask", json={"question": "Which machines are most likely to fail?"}
        )
        assert response.status_code == 503

    def test_ask_endpoint(self):
        r = self.client.post("/ask", json={"question": "Which machines are most likely to fail?"})
        assert r.status_code == 200
        body = r.json()
        assert "FINDING" in body["answer"]

    def test_ask_endpoint_rejects_missing_question(self):
        r = self.client.post("/ask", json={})
        assert r.status_code == 422
