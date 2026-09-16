import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config.settings import PATHS  # noqa: E402


def _pipeline_has_run() -> bool:
    return (PATHS.data_synthetic / "dim_machine.parquet").exists()


requires_pipeline = pytest.mark.skipif(
    not _pipeline_has_run(),
    reason="Synthetic data not generated yet — run `python -m src.data_generation.generate_data` first.",
)

requires_features = pytest.mark.skipif(
    not (PATHS.data_processed / "features_daily.parquet").exists(),
    reason="Feature table not built yet — run `python -m src.feature_engineering.build_features` first.",
)

requires_model = pytest.mark.skipif(
    not (PATHS.models / "failure_model.pkl").exists(),
    reason="Failure model not trained yet — run `python -m src.models.failure_prediction` first.",
)

requires_reports = pytest.mark.skipif(
    not (PATHS.reports / "maintenance_recommendations.csv").exists(),
    reason="Reports not generated yet — run the full pipeline first.",
)
