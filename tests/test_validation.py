import pandas as pd

from src.validation.data_quality import run_all_checks, RuleResult
from tests.conftest import requires_pipeline


@requires_pipeline
class TestDataQuality:
    def test_all_rules_return_results(self):
        from src.validation.data_quality import load_tables
        tables = load_tables()
        results = run_all_checks(tables)
        assert len(results) >= 15
        assert all(isinstance(r, RuleResult) for r in results)

    def test_no_critical_failures_on_clean_data(self):
        from src.validation.data_quality import load_tables
        tables = load_tables()
        results = run_all_checks(tables)
        critical_failures = [r for r in results if r.severity == "CRITICAL" and not r.passed]
        assert critical_failures == [], f"Unexpected CRITICAL failures: {critical_failures}"

    def test_duplicate_detection_catches_injected_duplicate(self):
        """Sanity-check the rule logic itself: inject a duplicate row and
        confirm the rule actually detects it (not just always passing)."""
        from src.validation.data_quality import load_tables
        tables = load_tables()
        dup_tables = dict(tables)
        sr = dup_tables["fact_sensor_readings"]
        dup_tables["fact_sensor_readings"] = pd.concat([sr, sr.iloc[[0]]], ignore_index=True)
        results = run_all_checks(dup_tables)
        dup_rule = next(r for r in results if r.rule == "no_duplicate_sensor_readings")
        assert dup_rule.records_failed >= 1
        assert not dup_rule.passed
