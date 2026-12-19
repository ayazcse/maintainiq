import json

import joblib
import numpy as np
import pandas as pd

from src.models.failure_prediction import build_feature_matrix, time_aware_split

from config.settings import PATHS
from src.models.failure_prediction import LEAKAGE_COLS
from tests.conftest import requires_model


@requires_model
class TestFailureModel:
    def test_model_artifact_loads(self):
        bundle = joblib.load(PATHS.models / "failure_model.pkl")
        assert "model" in bundle and "feature_columns" in bundle

    def test_leakage_columns_excluded_from_features(self):
        bundle = joblib.load(PATHS.models / "failure_model.pkl")
        for col in LEAKAGE_COLS:
            assert col not in bundle["feature_columns"] or col in ("machine_type_id", "plant_id", "criticality"), (
                f"Potential leakage column '{col}' found in trained feature set"
            )
        assert "days_to_next_failure" not in bundle["feature_columns"]
        assert "machine_id" not in bundle["feature_columns"]

    def test_model_card_metrics_are_valid_probabilities_range(self):
        card = json.loads((PATHS.reports / "failure_model_card.json").read_text())
        for result in card["models_compared"]:
            assert 0.0 <= result["precision"] <= 1.0
            assert 0.0 <= result["recall"] <= 1.0
            assert 0.0 <= result["roc_auc"] <= 1.0
            assert 0.0 <= result["pr_auc"] <= 1.0

    def test_predictions_are_valid_probabilities(self):
        import pandas as pd
        from src.models.failure_prediction import build_feature_matrix

        bundle = joblib.load(PATHS.models / "failure_model.pkl")
        df = pd.read_parquet(PATHS.data_processed / "features_daily.parquet").sample(200, random_state=0)
        X, _ = build_feature_matrix(
            df,
            encoder_categories=bundle["categorical_categories"],
            imputation_values=bundle["imputation_values"],
        )
        X = X.reindex(columns=bundle["feature_columns"], fill_value=0)
        X_input = bundle["scaler"].transform(X) if bundle["scaler"] is not None else X
        proba = bundle["model"].predict_proba(X_input)[:, 1]
        assert np.all((proba >= 0) & (proba <= 1))
        assert not np.any(np.isnan(proba))


@requires_model
class TestExplainability:
    def test_explain_rows_handles_any_model_shap_shape(self):
        """Regression test: TreeExplainer for tree models (RF/XGBoost) can
        return a 3D array (n_samples, n_features, n_classes), while
        LinearExplainer for logistic regression returns 2D. explain_rows()
        must handle whichever model was actually selected without crashing."""
        import pandas as pd
        from src.explainability.explain import explain_rows

        df = pd.read_parquet(PATHS.data_processed / "features_daily.parquet").sample(5, random_state=0)
        result = explain_rows(df)
        assert len(result) == 5
        for _, row in result.iterrows():
            assert 0.0 <= row["failure_probability"] <= 1.0
            assert len(row["top_drivers"]) > 0
            for d in row["top_drivers"]:
                assert "feature" in d and "shap_contribution" in d

    def test_shap_contributions_are_not_all_zero(self):
        """Regression test for the background-set bug: SHAP values for a row
        must not all be trivially zero (which happens if the background
        reference set is built from the same row being explained)."""
        import pandas as pd
        from src.explainability.explain import explain_rows

        df = pd.read_parquet(PATHS.data_processed / "features_daily.parquet").sample(1, random_state=3)
        result = explain_rows(df)
        contributions = [d["shap_contribution"] for d in result.iloc[0]["top_drivers"]]
        assert any(abs(c) > 1e-6 for c in contributions), "All SHAP contributions are ~zero — background set bug?"


class TestLeakageSafePreprocessing:
    def test_imputation_is_fitted_on_training_data_and_reused(self):
        train = pd.DataFrame({"machine_type_id": ["A", "B", "A"], "sensor": [1.0, np.nan, 3.0], "failure_within_7d": [0, 1, 0]})
        test = pd.DataFrame({"machine_type_id": ["A", "B"], "sensor": [np.nan, 1000.0], "failure_within_7d": [0, 1]})
        X_train, categories, medians = build_feature_matrix(train, return_imputation=True)
        X_test, _ = build_feature_matrix(test, encoder_categories=categories, imputation_values=medians)
        assert medians["sensor"] == 2.0
        assert X_test["sensor"].iloc[0] == 2.0
        assert X_test["sensor"].iloc[1] == 1000.0

    def test_temporal_split_purges_forward_label_horizon(self):
        dates = pd.date_range("2025-01-01", periods=100, freq="D")
        frame = pd.DataFrame({"date": dates, "failure_within_7d": 0})
        train, test, cutoff, train_end = time_aware_split(frame, label_horizon_days=7)
        assert train["date"].max() <= cutoff - pd.Timedelta(days=7)
        assert test["date"].min() > cutoff
        assert (cutoff - train_end).days == 7
        assert train["date"].max() < test["date"].min()


@requires_model
class TestRULModelArtifact:
    def test_rul_artifact_persists_training_preprocessing_and_purge(self):
        bundle = joblib.load(PATHS.models / "rul_model.pkl")
        assert bundle["imputation_values"]
        assert bundle["purge_gap_days"] == bundle["rul_cap_days"] == 60
        assert bundle["train_end_date_after_purge"] < bundle["split_cutoff_date"]
