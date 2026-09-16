import pandas as pd

from config.settings import FAILURE_HORIZON_DAYS, PATHS
from tests.conftest import requires_features


@requires_features
class TestFeatureEngineering:
    def test_no_duplicate_machine_date_rows(self):
        df = pd.read_parquet(PATHS.data_processed / "features_daily.parquet")
        assert not df.duplicated(subset=["machine_id", "date"]).any()

    def test_label_is_binary(self):
        df = pd.read_parquet(PATHS.data_processed / "features_daily.parquet")
        assert set(df["failure_within_7d"].unique()) <= {0, 1}

    def test_label_matches_forward_looking_definition(self):
        """Spot-check: for a sample of positive-labeled rows, confirm a real
        failure exists for that machine within the horizon window AFTER the
        row's date (this directly tests against leakage in the other
        direction — that positives are not mislabeled)."""
        df = pd.read_parquet(PATHS.data_processed / "features_daily.parquet")
        fail = pd.read_parquet(PATHS.data_synthetic / "fact_failures.parquet")
        fail["fail_date"] = pd.to_datetime(fail["timestamp"]).dt.normalize()

        positives = df[df["failure_within_7d"] == 1].sample(min(50, (df["failure_within_7d"] == 1).sum()), random_state=0)
        for _, row in positives.iterrows():
            future_fails = fail[(fail.machine_id == row["machine_id"])
                                 & (fail["fail_date"] > row["date"])
                                 & (fail["fail_date"] <= row["date"] + pd.Timedelta(days=FAILURE_HORIZON_DAYS))]
            assert len(future_fails) > 0, f"Positive label for {row['machine_id']} on {row['date']} has no matching future failure"

    def test_days_to_next_failure_is_nonneg_when_present(self):
        df = pd.read_parquet(PATHS.data_processed / "features_daily.parquet")
        valid = df["days_to_next_failure"].dropna()
        assert (valid >= 0).all()

    def test_no_infinite_values_in_numeric_features(self):
        import numpy as np
        df = pd.read_parquet(PATHS.data_processed / "features_daily.parquet")
        numeric = df.select_dtypes(include=[np.number])
        assert not np.isinf(numeric.to_numpy()).any()
