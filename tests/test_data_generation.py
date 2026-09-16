import pandas as pd
import pytest

from config.settings import PATHS, SIM
from tests.conftest import requires_pipeline


@requires_pipeline
class TestDataGeneration:
    def test_machine_count_matches_config(self):
        dm = pd.read_parquet(PATHS.data_synthetic / "dim_machine.parquet")
        assert len(dm) == SIM.n_machines

    def test_machine_ids_unique(self):
        dm = pd.read_parquet(PATHS.data_synthetic / "dim_machine.parquet")
        assert dm["machine_id"].is_unique

    def test_all_required_tables_present(self):
        required = [
            "dim_plant", "dim_machine_type", "dim_product", "dim_failure_type",
            "dim_maintenance_type", "dim_date", "dim_machine", "fact_environmental",
            "fact_sensor_readings", "fact_operations", "fact_production",
            "fact_maintenance", "fact_failures", "fact_work_orders",
        ]
        for name in required:
            assert (PATHS.data_synthetic / f"{name}.parquet").exists(), f"Missing {name}.parquet"

    def test_sensor_readings_volume_meets_target(self):
        sr = pd.read_parquet(PATHS.data_synthetic / "fact_sensor_readings.parquet")
        assert len(sr) >= 500_000

    def test_failures_volume_in_realistic_band(self):
        fl = pd.read_parquet(PATHS.data_synthetic / "fact_failures.parquet")
        assert 500 <= len(fl) <= 3000, "Failure count should be a small, realistic fraction of machine-days"

    def test_maintenance_volume_meets_target(self):
        mt = pd.read_parquet(PATHS.data_synthetic / "fact_maintenance.parquet")
        assert len(mt) >= 15_000

    def test_work_orders_volume_meets_target(self):
        wo = pd.read_parquet(PATHS.data_synthetic / "fact_work_orders.parquet")
        assert len(wo) >= 8_000

    def test_no_negative_costs(self):
        mt = pd.read_parquet(PATHS.data_synthetic / "fact_maintenance.parquet")
        assert (mt["parts_cost"] >= 0).all()
        assert (mt["labor_cost"] >= 0).all()

    def test_no_negative_production(self):
        pr = pd.read_parquet(PATHS.data_synthetic / "fact_production.parquet")
        assert (pr["units_produced"] >= 0).all()

    def test_defect_rate_bounded(self):
        pr = pd.read_parquet(PATHS.data_synthetic / "fact_production.parquet")
        assert pr["defect_rate"].between(0, 1).all()

    def test_downtime_hours_positive(self):
        fl = pd.read_parquet(PATHS.data_synthetic / "fact_failures.parquet")
        assert (fl["downtime_hours"] > 0).all()

    def test_criticality_values_valid(self):
        dm = pd.read_parquet(PATHS.data_synthetic / "dim_machine.parquet")
        assert set(dm["criticality"].unique()) <= {"LOW", "MEDIUM", "HIGH", "CRITICAL"}

    def test_foreign_keys_valid_sensor_readings(self):
        dm = pd.read_parquet(PATHS.data_synthetic / "dim_machine.parquet")
        sr = pd.read_parquet(PATHS.data_synthetic / "fact_sensor_readings.parquet")
        assert sr["machine_id"].isin(dm["machine_id"]).all()

    def test_foreign_keys_valid_failures(self):
        dm = pd.read_parquet(PATHS.data_synthetic / "dim_machine.parquet")
        fl = pd.read_parquet(PATHS.data_synthetic / "fact_failures.parquet")
        assert fl["machine_id"].isin(dm["machine_id"]).all()

    def test_reproducibility_with_fixed_seed(self):
        """Regenerating dim_machine with the same seed must be deterministic."""
        from src.data_generation.simulate import build_dim_machine
        a = build_dim_machine()
        b = build_dim_machine()
        pd.testing.assert_frame_equal(a, b)

    def test_fleet_simulation_reproducibility_with_fixed_seed(self):
        """Regression test: the per-machine RNG in engine.py was originally
        seeded from Python's built-in hash() on machine_id, which is
        randomized per-process (PEP 456) unless PYTHONHASHSEED is fixed —
        this silently broke the 'same seed -> same dataset' guarantee. Now
        seeded from (seed, machine_index) instead; verify two independent
        simulation runs over a short window produce identical output."""
        from src.data_generation.simulate import build_dim_machine, build_dim_date, build_dim_environmental_daily
        from src.data_generation.engine import simulate_fleet

        dm = build_dim_machine()
        dd = build_dim_date("2024-01-01", "2024-02-15")
        env = build_dim_environmental_daily(dd)
        r1 = simulate_fleet(dm, dd, env)
        r2 = simulate_fleet(dm, dd, env)
        for name in r1:
            pd.testing.assert_frame_equal(
                r1[name].reset_index(drop=True), r2[name].reset_index(drop=True),
                check_like=False,
            )
