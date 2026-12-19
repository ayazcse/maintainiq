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

    def test_ask_endpoint(self):
        r = self.client.post("/ask", json={"question": "Which machines are most likely to fail?"})
        assert r.status_code == 200
        body = r.json()
        assert "FINDING" in body["answer"]

    def test_ask_endpoint_rejects_missing_question(self):
        r = self.client.post("/ask", json={})
        assert r.status_code == 422


    def test_health_reports_dependencies(self):
        r = self.client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert "database_connected" in body
        assert "reports_present" in body
        assert "synthetic_data_present" in body

    def test_api_rejects_invalid_limits(self):
        assert self.client.get("/machines?limit=0").status_code == 422
        assert self.client.get("/machines?limit=301").status_code == 422
        assert self.client.get("/anomalies?limit=0").status_code == 422

    def test_ask_rejects_blank_and_oversized_questions(self):
        assert self.client.post("/ask", json={"question": "   "}).status_code == 422
        assert self.client.post("/ask", json={"question": "x" * 2001}).status_code == 422

def test_executive_dashboard_is_available_at_root():
    from src.api.main import app
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert "MaintainIQ" in response.text
    assert "AI maintenance analyst" in response.text
    assert "Failure activity by month" in response.text
    assert 'href="#analyst"' in response.text


def test_dashboard_exposes_machine_lookup_and_ai_controls():
    from src.api.main import app
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert "lookupMachine()" in response.text
    assert "askAnalyst()" in response.text
    assert "/ask" in response.text


def test_json_records_normalizes_nan_and_infinity():
    import pandas as pd
    from src.api.main import _json_records

    result = _json_records(pd.DataFrame({
        "finite": [12.5],
        "missing": [float("nan")],
        "positive_infinity": [float("inf")],
        "negative_infinity": [float("-inf")],
    }))
    assert result == [{
        "finite": 12.5,
        "missing": None,
        "positive_infinity": None,
        "negative_infinity": None,
    }]
