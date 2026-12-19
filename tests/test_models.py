import json

import joblib
import numpy as np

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
