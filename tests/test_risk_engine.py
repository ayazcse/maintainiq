from config.settings import HEALTH_BANDS
from src.risk_engine.health_score import band_for_score
from tests.conftest import requires_model, requires_reports


class TestHealthScoreBands:
    def test_band_boundaries(self):
        assert band_for_score(100) == "Healthy"
        assert band_for_score(90) == "Healthy"
        assert band_for_score(70) == "Watch"
        assert band_for_score(50) == "At Risk"
        assert band_for_score(10) == "Critical"
        assert band_for_score(0) == "Critical"

    def test_bands_cover_full_range_with_no_gaps(self):
        covered = sorted(HEALTH_BANDS, key=lambda b: b[0])
        for i in range(len(covered) - 1):
            assert covered[i][1] >= covered[i + 1][0], "Gap between health bands"


@requires_model
class TestHealthScoreEngine:
    def test_scores_bounded_0_100(self):
        from src.risk_engine.health_score import compute_health_scores
        df = compute_health_scores()
        assert df["health_score"].between(0, 100).all()

    def test_every_machine_scored(self):
        from src.risk_engine.health_score import compute_health_scores
        from config.settings import SIM
        df = compute_health_scores()
        assert len(df) == SIM.n_machines

    def test_band_matches_score(self):
        from src.risk_engine.health_score import compute_health_scores
        df = compute_health_scores()
        for _, row in df.sample(min(30, len(df)), random_state=0).iterrows():
            assert row["health_band"] == band_for_score(row["health_score"])


@requires_model
class TestBusinessImpact:
    def test_impact_non_negative(self):
        from src.risk_engine.business_impact import compute_business_impact
        df = compute_business_impact()
        assert (df["expected_failure_impact_inr"] >= 0).all()
        assert (df["expected_downtime_hours"] >= 0).all()

    def test_potential_avoided_loss_non_negative(self):
        from src.risk_engine.business_impact import compute_business_impact
        df = compute_business_impact()
        assert (df["potential_avoided_loss_inr"] >= 0).all()


@requires_model
class TestRecommendationEngine:
    def test_every_machine_has_a_priority(self):
        from src.recommendations.decision_engine import build_recommendations
        df = build_recommendations()
        assert set(df["priority"].unique()) <= {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        assert df["priority"].notna().all()

    def test_priority_rank_is_unique_and_sequential(self):
        from src.recommendations.decision_engine import build_recommendations
        df = build_recommendations()
        assert sorted(df["intervention_priority_rank"]) == list(range(1, len(df) + 1))

    def test_capacity_allocation_respects_capacity(self):
        from src.recommendations.decision_engine import build_recommendations, greedy_capacity_allocation
        df = build_recommendations()
        scheduled = greedy_capacity_allocation(df, capacity=10)
        assert scheduled["scheduled_today"].sum() <= 10
