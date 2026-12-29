"""
Explainability layer for the failure prediction model.

Produces, for any machine/day row: fleet-wide feature importance (global)
and a per-row SHAP breakdown (local) — "why is THIS machine's probability
82%, not just the model's overall feature ranking." Automatically picks
shap.LinearExplainer for the logistic regression baseline or
shap.TreeExplainer for RandomForest/XGBoost, since they need different
SHAP backends.

Usage:
    python -m src.explainability.explain
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS  # noqa: E402
from src.models.failure_prediction import build_feature_matrix  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("explainability.explain")


def load_model_bundle():
    return joblib.load(PATHS.models / "failure_model.pkl")


_BACKGROUND_CACHE: dict = {}


def _get_background_matrix(bundle) -> pd.DataFrame:
    """A fixed, population-representative background sample for SHAP —
    deliberately independent of whatever specific row(s) are being explained
    (using the instance itself as background would make every contribution
    trivially cancel to zero, since SHAP measures deviation FROM the
    background distribution)."""
    key = id(bundle)
    if key in _BACKGROUND_CACHE:
        return _BACKGROUND_CACHE[key]
    full = pd.read_parquet(PATHS.data_processed / "features_daily.parquet")
    if bundle.get("train_end_date"):
        full = full[pd.to_datetime(full["date"]) <= pd.Timestamp(bundle["train_end_date"])]
    if full.empty:
        raise ValueError("No training-period rows available for the SHAP background sample.")
    sample = full.sample(min(500, len(full)), random_state=0)
    feature_cols = bundle["feature_columns"]
    cats = bundle["categorical_categories"]
    X_bg, _ = build_feature_matrix(sample, encoder_categories=cats, imputation_values=bundle.get("imputation_values"))
    X_bg = X_bg.reindex(columns=feature_cols, fill_value=0)
    _BACKGROUND_CACHE[key] = X_bg
    return X_bg


def make_explainer(bundle, X_background: pd.DataFrame | None = None):
    model = bundle["model"]
    scaler = bundle["scaler"]
    bg_raw = _get_background_matrix(bundle)
    if scaler is not None:
        background = shap.sample(scaler.transform(bg_raw), 200, random_state=0)
        explainer = shap.LinearExplainer(model, background)
        return explainer, scaler
    else:
        explainer = shap.TreeExplainer(model)
        return explainer, None


def explain_rows(df: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
    """df must contain the raw engineered feature columns (as in
    features_daily.parquet) for the rows to explain. Returns one row per
    input row with the top-k SHAP contributors as a compact string plus the
    model's predicted probability."""
    bundle = load_model_bundle()
    feature_cols = bundle["feature_columns"]
    cats = bundle["categorical_categories"]

    X, _ = build_feature_matrix(df, encoder_categories=cats, imputation_values=bundle.get("imputation_values"))
    X = X.reindex(columns=feature_cols, fill_value=0)

    explainer, scaler = make_explainer(bundle)
    X_input = scaler.transform(X) if scaler is not None else X
    shap_values = explainer.shap_values(X_input)
    if isinstance(shap_values, list):  # some explainers return a list per class
        shap_values = shap_values[-1]
    shap_values = np.asarray(shap_values)
    if shap_values.ndim == 3:  # (n_samples, n_features, n_classes) — take the positive class
        shap_values = shap_values[:, :, -1]

    model = bundle["model"]
    raw_proba = (model.predict_proba(X_input)[:, 1] if scaler is not None else model.predict_proba(X)[:, 1])
    calibrator = bundle.get("calibrator")
    if calibrator is None:
        raise RuntimeError("Failure model artifact has no persisted calibrator; retrain the model.")
    proba = calibrator.predict(raw_proba)

    results = []
    for i in range(len(df)):
        row_shap = pd.Series(shap_values[i], index=feature_cols)
        top = row_shap.reindex(row_shap.abs().sort_values(ascending=False).index).head(top_k)
        drivers = [{"feature": f, "shap_contribution": round(float(v), 4)} for f, v in top.items()]
        results.append({
            "failure_probability": round(float(proba[i]), 4),
            "top_drivers": drivers,
        })
    out = pd.DataFrame(results)
    out.index = df.index
    return out


def global_feature_importance(sample_size: int = 5000) -> pd.DataFrame:
    df = pd.read_parquet(PATHS.data_processed / "features_daily.parquet")
    bundle = load_model_bundle()
    if bundle.get("train_end_date"):
        df = df[pd.to_datetime(df["date"]) <= pd.Timestamp(bundle["train_end_date"])]
    if df.empty:
        raise ValueError("No training-period rows available for global SHAP importance.")
    sample = df.sample(min(sample_size, len(df)), random_state=0)
    feature_cols = bundle["feature_columns"]
    cats = bundle["categorical_categories"]
    X, _ = build_feature_matrix(
        sample, encoder_categories=cats, imputation_values=bundle.get("imputation_values")
    )
    X = X.reindex(columns=feature_cols, fill_value=0)

    explainer, scaler = make_explainer(bundle)
    X_input = scaler.transform(X) if scaler is not None else X
    shap_values = np.asarray(explainer.shap_values(X_input))
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, -1]
    mean_abs = pd.Series(np.abs(shap_values).mean(axis=0), index=feature_cols).sort_values(ascending=False)
    return mean_abs.rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"})


def main() -> None:
    log.info("Computing global SHAP feature importance...")
    global_imp = global_feature_importance()
    PATHS.reports.mkdir(parents=True, exist_ok=True)
    global_imp.to_csv(PATHS.reports / "shap_global_importance.csv", index=False)
    print("\nTop 15 global SHAP drivers of failure-within-7-days risk:")
    print(global_imp.head(15).to_string(index=False))

    log.info("Explaining a sample of individual rows...")
    df = pd.read_parquet(PATHS.data_processed / "features_daily.parquet")
    sample = df[df["failure_within_7d"] == 1].sample(min(5, (df["failure_within_7d"] == 1).sum()), random_state=1)
    explanations = explain_rows(sample)
    for (idx, row), (_, exp) in zip(sample.iterrows(), explanations.iterrows()):
        print(f"\nMachine {row['machine_id']} on {row['date'].date()} "
              f"-> predicted failure probability: {exp['failure_probability']:.2%}")
        for d in exp["top_drivers"]:
            print(f"    {d['feature']:<40s} SHAP={d['shap_contribution']:+.4f}")


if __name__ == "__main__":
    main()
