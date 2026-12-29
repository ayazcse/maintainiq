"""
Failure Prediction Model: will this machine fail within the next
FAILURE_HORIZON_DAYS (7) days?

LEAKAGE DISCIPLINE:
  - Feature whitelist below explicitly EXCLUDES `days_to_next_failure`
    (that IS the leak — it's derived from future failure timestamps),
    `machine_id` (avoids memorizing 300 individual machines instead of
    learning generalizable wear/sensor patterns), raw date/installation_date
    (age_days is used instead), and `uptime_flag`/`hours_run` are kept since
    they are same-day operational facts, not future information.
  - TIME-AWARE SPLIT: train on the first ~80% of the simulation window by
    calendar date, test on the trailing ~20%. A random row-level split would
    leak information because a machine's rolling-window features on one day
    are highly correlated with its features 1-2 days later — a random split
    would put near-duplicate rows in both train and test and produce
    artificially inflated metrics. See docs/ml_methodology.md.

Usage:
    python -m src.models.failure_prediction
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                              f1_score, precision_score, recall_score, confusion_matrix,
                              brier_score_loss)
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBClassifier

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS, SIM  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402
from src.evaluation.temporal_diagnostics import (  # noqa: E402
    rolling_origin_classification, classification_subgroup_metrics,
)

log = get_logger("models.failure_prediction")

LABEL_COL = "failure_within_7d"
LEAKAGE_COLS = {"days_to_next_failure", "machine_id", "date", "installation_date"}
CATEGORICAL_COLS = ["machine_type_id", "plant_id", "criticality"]

TRAIN_FRACTION_BY_DATE = 0.80


def load_dataset() -> pd.DataFrame:
    df = pd.read_parquet(PATHS.data_processed / "features_daily.parquet")
    return df.sort_values("date").reset_index(drop=True)


def time_aware_split(df: pd.DataFrame):
    """Backward-compatible two-way chronological split used by legacy analyses."""
    cutoff = df["date"].quantile(TRAIN_FRACTION_BY_DATE)
    train = df[df["date"] <= cutoff].copy()
    test = df[df["date"] > cutoff].copy()
    log.info("Time-aware split: train up to %s (%s rows), test after (%s rows)",
              cutoff.date(), len(train), len(test))
    return train, test, cutoff


def temporal_three_way_split(
    df: pd.DataFrame, train_fraction: float = 0.70, calibration_fraction: float = 0.15
):
    """Split by unique calendar dates into train, calibration, and untouched test.

    Rows sharing a date always remain in the same partition. Fractions refer
    to the number of unique dates, not row counts.
    """
    if not 0 < train_fraction < 1 or not 0 < calibration_fraction < 1:
        raise ValueError("Split fractions must be between 0 and 1.")
    if train_fraction + calibration_fraction >= 1:
        raise ValueError("Train + calibration fractions must leave a test partition.")

    dates = pd.Series(pd.to_datetime(df["date"]).dropna().unique()).sort_values().reset_index(drop=True)
    if len(dates) < 3:
        raise ValueError("At least three unique dates are required for a temporal three-way split.")

    train_idx = max(1, min(len(dates) - 2, int(len(dates) * train_fraction)))
    calibration_idx = max(train_idx + 1, min(len(dates) - 1,
                           int(len(dates) * (train_fraction + calibration_fraction))))
    train_end = dates.iloc[train_idx - 1]
    calibration_end = dates.iloc[calibration_idx - 1]
    date_values = pd.to_datetime(df["date"])

    train = df[date_values <= train_end].copy()
    calibration = df[(date_values > train_end) & (date_values <= calibration_end)].copy()
    test = df[date_values > calibration_end].copy()
    if min(len(train), len(calibration), len(test)) == 0:
        raise ValueError("Temporal split produced an empty partition.")

    log.info("Temporal split: train through %s (%s rows), calibration through %s (%s rows), test (%s rows)",
             train_end.date(), len(train), calibration_end.date(), len(calibration), len(test))
    return train, calibration, test, train_end, calibration_end


def build_feature_matrix(
    df: pd.DataFrame,
    encoder_categories: dict | None = None,
    imputation_values: pd.Series | dict | None = None,
    return_imputation: bool = False,
):
    """Build numeric features; fit category levels and imputation on train only."""
    feature_cols = [c for c in df.columns if c not in LEAKAGE_COLS and c != LABEL_COL]
    X = df[feature_cols].copy()

    if encoder_categories is None:
        encoder_categories = {c: sorted(X[c].dropna().unique().tolist()) for c in CATEGORICAL_COLS if c in X.columns}

    for c in CATEGORICAL_COLS:
        if c in X.columns:
            X[c] = pd.Categorical(X[c], categories=encoder_categories[c])
    X = pd.get_dummies(X, columns=[c for c in CATEGORICAL_COLS if c in X.columns], dummy_na=False)

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    if imputation_values is None:
        fitted_imputation = X.median(numeric_only=True).fillna(0.0)
    else:
        fitted_imputation = pd.Series(imputation_values, dtype=float)

    X = X.fillna(fitted_imputation).fillna(0.0)
    if return_imputation:
        return X, encoder_categories, fitted_imputation
    return X, encoder_categories


def align_columns(X_train: pd.DataFrame, X_test: pd.DataFrame):
    all_cols = sorted(set(X_train.columns) | set(X_test.columns))
    X_train = X_train.reindex(columns=all_cols, fill_value=0)
    X_test = X_test.reindex(columns=all_cols, fill_value=0)
    return X_train, X_test


def evaluate(model_name: str, y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    pr_auc = average_precision_score(y_true, y_proba)
    roc_auc = roc_auc_score(y_true, y_proba)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "model": model_name, "threshold": threshold,
        "pr_auc": round(float(pr_auc), 4), "roc_auc": round(float(roc_auc), 4),
        "precision": round(float(precision), 4), "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "true_positives": int(tp), "false_positives": int(fp),
        "true_negatives": int(tn), "false_negatives": int(fn),
    }


def recommend_threshold(y_true: np.ndarray, y_proba: np.ndarray, min_recall: float = 0.70) -> dict:
    """Business framing: a missed failure (false negative) costs far more than
    an unnecessary inspection (false positive) — see docs/business_logic.md.
    We therefore search for the highest-precision threshold that still
    achieves at least `min_recall`, rather than defaulting to 0.5."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    # precision_recall_curve returns thresholds of len(n-1); align by dropping last p/r
    candidates = [(t, p, r) for t, p, r in zip(thresholds, precisions[:-1], recalls[:-1]) if r >= min_recall]
    if not candidates:
        best = (0.5, precisions[-2] if len(precisions) > 1 else 0, recalls[-2] if len(recalls) > 1 else 0)
    else:
        best = max(candidates, key=lambda c: c[0])  # highest threshold meeting recall floor -> best precision
    return {"recommended_threshold": round(float(best[0]), 4),
            "precision_at_threshold": round(float(best[1]), 4),
            "recall_at_threshold": round(float(best[2]), 4),
            "min_recall_target": min_recall}


def main() -> None:
    df = load_dataset()
    train, calibration, test, train_end, calibration_end = temporal_three_way_split(df)

    y_train = train[LABEL_COL].astype(int).values
    y_calibration = calibration[LABEL_COL].astype(int).values
    y_test = test[LABEL_COL].astype(int).values
    if len(np.unique(y_train)) < 2 or len(np.unique(y_calibration)) < 2 or len(np.unique(y_test)) < 2:
        raise ValueError("Each temporal partition must contain both failure classes; adjust simulation window or split fractions.")

    X_train_raw, cats, imputation = build_feature_matrix(train, return_imputation=True)
    X_calibration_raw, _ = build_feature_matrix(
        calibration, encoder_categories=cats, imputation_values=imputation
    )
    X_test_raw, _ = build_feature_matrix(
        test, encoder_categories=cats, imputation_values=imputation
    )
    X_train, X_calibration = align_columns(X_train_raw, X_calibration_raw)
    X_train, X_test = align_columns(X_train, X_test_raw)
    X_calibration = X_calibration.reindex(columns=X_train.columns, fill_value=0)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    log.info("Feature matrix: %s train, %s calibration, %s test rows; %s features",
             len(X_train), len(X_calibration), len(X_test), X_train.shape[1])
    log.info("Positive rates — train %.4f | calibration %.4f | test %.4f",
             y_train.mean(), y_calibration.mean(), y_test.mean())

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_calibration_scaled = scaler.transform(X_calibration)
    X_test_scaled = scaler.transform(X_test)

    candidates = {
        "LogisticRegression": (LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=SIM.random_seed
        ), scaler, X_calibration_scaled, X_test_scaled),
        "RandomForest": (RandomForestClassifier(
            n_estimators=150, max_depth=8, min_samples_leaf=30,
            class_weight="balanced", random_state=SIM.random_seed, n_jobs=-1
        ), None, X_calibration, X_test),
        "XGBoost": (XGBClassifier(
            n_estimators=250, max_depth=5, learning_rate=0.06, subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=(y_train == 0).sum() / max(1, (y_train == 1).sum()),
            eval_metric="aucpr", random_state=SIM.random_seed, n_jobs=-1
        ), None, X_calibration, X_test),
    }

    fitted = {}
    calibration_results = []
    for name, (model, model_scaler, x_cal, _) in candidates.items():
        model.fit(X_train_scaled if model_scaler else X_train, y_train)
        raw_calibration = model.predict_proba(x_cal)[:, 1]
        calibration_results.append({
            "model": name,
            "calibration_pr_auc": float(average_precision_score(y_calibration, raw_calibration)),
            "calibration_roc_auc": float(roc_auc_score(y_calibration, raw_calibration)),
        })
        fitted[name] = (model, model_scaler)

    # Model selection uses calibration data only; the final test remains untouched.
    selected = max(calibration_results, key=lambda item: item["calibration_pr_auc"])
    best_name = selected["model"]
    best_model, best_scaler = fitted[best_name]
    x_cal = X_calibration_scaled if best_scaler else X_calibration
    x_test = X_test_scaled if best_scaler else X_test
    raw_calibration = best_model.predict_proba(x_cal)[:, 1]
    raw_test = best_model.predict_proba(x_test)[:, 1]

    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator.fit(raw_calibration, y_calibration)
    calibrated_calibration = calibrator.predict(raw_calibration)
    calibrated_test = calibrator.predict(raw_test)

    threshold_rec = recommend_threshold(y_calibration, calibrated_calibration, min_recall=0.70)
    threshold = threshold_rec["recommended_threshold"]
    test_metrics = evaluate(best_name, y_test, calibrated_test, threshold=threshold)
    test_metrics["brier_score"] = round(float(brier_score_loss(y_test, calibrated_test)), 5)
    test_metrics["raw_test_pr_auc"] = round(float(average_precision_score(y_test, raw_test)), 4)
    test_metrics["raw_test_roc_auc"] = round(float(roc_auc_score(y_test, raw_test)), 4)

    # Stability diagnostics use only the development period (train + calibration).
    # The final test remains reserved for the single final report below.
    development = pd.concat([train, calibration], ignore_index=True)
    rolling_origin_results = rolling_origin_classification(
        development, best_model, LABEL_COL, n_splits=3,
        min_train_fraction=0.50, scale=best_scaler is not None,
    )
    subgroup_results = classification_subgroup_metrics(
        test.reset_index(drop=True), y_test, calibrated_test,
        group_columns=("plant_id", "machine_type_id", "criticality"),
        min_group_size=30,
    )

    print("\n=== Model selection (calibration partition only) ===")
    print(json.dumps(calibration_results, indent=2))
    print(f"Selected model: {best_name}")
    print("\n=== Final untouched temporal test metrics ===")
    print(json.dumps(test_metrics, indent=2))
    print("\nThreshold selected on calibration partition:")
    print(json.dumps(threshold_rec, indent=2))

    PATHS.models.mkdir(parents=True, exist_ok=True)
    PATHS.reports.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": best_model, "scaler": best_scaler,
        "feature_columns": list(X_train.columns),
        "categorical_categories": cats, "imputation_values": imputation,
        "model_name": best_name, "calibrator": calibrator,
        "recommended_threshold": threshold,
        "split_strategy": "chronological_train_calibration_test",
        "train_end_date": str(pd.Timestamp(train_end).date()),
        "calibration_end_date": str(pd.Timestamp(calibration_end).date()),
    }, PATHS.models / "failure_model.pkl")

    if best_name in ("RandomForest", "XGBoost"):
        importances = pd.Series(best_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
        importances.head(25).to_csv(PATHS.reports / "failure_model_feature_importance.csv")

    model_card = {
        "objective": "Predict failure within the next 7 days at machine-day grain.",
        "label": LABEL_COL,
        "split_strategy": "chronological train / calibration / untouched test",
        "train_rows": len(X_train), "calibration_rows": len(X_calibration), "test_rows": len(X_test),
        "train_date_range": [str(pd.to_datetime(train["date"]).min().date()), str(pd.to_datetime(train["date"]).max().date())],
        "calibration_date_range": [str(pd.to_datetime(calibration["date"]).min().date()), str(pd.to_datetime(calibration["date"]).max().date())],
        "test_date_range": [str(pd.to_datetime(test["date"]).min().date()), str(pd.to_datetime(test["date"]).max().date())],
        "train_end_date": str(pd.Timestamp(train_end).date()),
        "calibration_end_date": str(pd.Timestamp(calibration_end).date()),
        "positive_rates": {
            "train": round(float(y_train.mean()), 5),
            "calibration": round(float(y_calibration.mean()), 5),
            "test": round(float(y_test.mean()), 5),
        },
        "models_compared_on_calibration": calibration_results,
        "best_model": best_name,
        "calibration_method": "isotonic",
        "threshold_selection_partition": "calibration",
        "recommended_threshold": threshold_rec,
        "untouched_test_metrics": test_metrics,
        "rolling_origin_development_diagnostics": rolling_origin_results,
        "final_test_subgroup_diagnostics": subgroup_results,
        "leakage_columns_excluded": sorted(LEAKAGE_COLS),
        "preprocessing_fit_partition": "train_only",
    }
    with open(PATHS.reports / "failure_model_card.json", "w") as fh:
        json.dump(model_card, fh, indent=2, default=str)
    print(f"\nArtifacts saved: {PATHS.models / 'failure_model.pkl'}, {PATHS.reports / 'failure_model_card.json'}")


if __name__ == "__main__":
    main()
