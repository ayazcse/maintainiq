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
                              f1_score, precision_score, recall_score, confusion_matrix)
from xgboost import XGBClassifier

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS, SIM  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("models.failure_prediction")

LABEL_COL = "failure_within_7d"
LEAKAGE_COLS = {"days_to_next_failure", "machine_id", "date", "installation_date"}
CATEGORICAL_COLS = ["machine_type_id", "plant_id", "criticality"]

TRAIN_FRACTION_BY_DATE = 0.80


def load_dataset() -> pd.DataFrame:
    df = pd.read_parquet(PATHS.data_processed / "features_daily.parquet")
    return df.sort_values("date").reset_index(drop=True)


def time_aware_split(df: pd.DataFrame, label_horizon_days: int = 7):
    """Chronological holdout with a purge gap equal to the forward label horizon.

    Training labels near the cutoff can otherwise look into the test period:
    a failure in the test window could become a positive training label.
    Purging the final horizon days prevents that target-window overlap.
    """
    cutoff = df["date"].quantile(TRAIN_FRACTION_BY_DATE)
    train_end = cutoff - pd.Timedelta(days=label_horizon_days)
    train = df[df["date"] <= train_end].copy()
    test = df[df["date"] > cutoff].copy()
    if train.empty or test.empty:
        raise ValueError("Time split produced an empty train or test set; check date coverage.")
    log.info("Purged time split: train through %s (%s rows), purge %s days, test after %s (%s rows)",
             train_end.date(), len(train), label_horizon_days, cutoff.date(), len(test))
    return train, test, cutoff, train_end


def build_feature_matrix(
    df: pd.DataFrame,
    encoder_categories: dict | None = None,
    imputation_values: pd.Series | dict | None = None,
    return_imputation: bool = False,
):
    """Build numeric features; fit medians on training data and reuse at inference."""
    feature_cols = [c for c in df.columns if c not in LEAKAGE_COLS and c != LABEL_COL]
    X = df[feature_cols].copy()

    if encoder_categories is None:
        encoder_categories = {c: sorted(X[c].dropna().unique().tolist()) for c in CATEGORICAL_COLS if c in X.columns}

    for c in CATEGORICAL_COLS:
        if c in X.columns:
            X[c] = pd.Categorical(X[c], categories=encoder_categories.get(c, []))
    X = pd.get_dummies(X, columns=[c for c in CATEGORICAL_COLS if c in X.columns], dummy_na=False)
    X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

    if imputation_values is None:
        medians = X.median(numeric_only=True).fillna(0.0)
    else:
        medians = pd.Series(imputation_values, dtype=float)

    X = X.fillna(medians).fillna(0.0)
    if return_imputation:
        return X, encoder_categories, medians.to_dict()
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
    train, test, cutoff, train_end = time_aware_split(df, label_horizon_days=7)

    y_train = train[LABEL_COL].values
    y_test = test[LABEL_COL].values

    X_train_raw, cats, imputation_values = build_feature_matrix(train, return_imputation=True)
    X_test_raw, _ = build_feature_matrix(
        test, encoder_categories=cats, imputation_values=imputation_values
    )
    X_train, X_test = align_columns(X_train_raw, X_test_raw)

    log.info("Feature matrix: %s train rows, %s test rows, %s features", len(X_train), len(X_test), X_train.shape[1])
    log.info("Train positive rate: %.4f | Test positive rate: %.4f", y_train.mean(), y_test.mean())

    results = []
    models = {}

    # ---- 1. Logistic Regression baseline (scaled, class-balanced) ----------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    logreg = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SIM.random_seed)
    logreg.fit(X_train_scaled, y_train)
    proba = logreg.predict_proba(X_test_scaled)[:, 1]
    results.append(evaluate("LogisticRegression", y_test, proba))
    models["LogisticRegression"] = (logreg, scaler)

    # ---- 2. Random Forest ---------------------------------------------------
    # n_estimators/max_depth chosen to balance predictive capacity against
    # training time on constrained hardware; validated not to materially change
    # the model comparison story vs. a larger forest (see docs/ml_methodology.md).
    rf = RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=30,
                                 class_weight="balanced", random_state=SIM.random_seed, n_jobs=-1)
    rf.fit(X_train, y_train)
    proba = rf.predict_proba(X_test)[:, 1]
    results.append(evaluate("RandomForest", y_test, proba))
    models["RandomForest"] = (rf, None)

    # ---- 3. XGBoost ----------------------------------------------------------
    scale_pos_weight = (y_train == 0).sum() / max(1, (y_train == 1).sum())
    xgb = XGBClassifier(
        n_estimators=250, max_depth=5, learning_rate=0.06, subsample=0.85, colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight, eval_metric="aucpr", random_state=SIM.random_seed, n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    proba = xgb.predict_proba(X_test)[:, 1]
    results.append(evaluate("XGBoost", y_test, proba))
    models["XGBoost"] = (xgb, None)

    results_df = pd.DataFrame(results).sort_values("pr_auc", ascending=False)
    print("\n=== Model comparison (test set, time-aware holdout) ===")
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["model"]
    best_model, best_scaler = models[best_name]
    best_proba = (best_model.predict_proba(scaler.transform(X_test) if best_scaler else X_test)[:, 1])
    threshold_rec = recommend_threshold(y_test, best_proba, min_recall=0.70)
    print(f"\nBest model: {best_name}")
    print("Business-driven threshold recommendation (prioritizing recall, "
          "since a missed failure costs far more than a false alarm):")
    print(json.dumps(threshold_rec, indent=2))

    # ---- persist artifacts --------------------------------------------------
    PATHS.models.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "scaler": best_scaler, "feature_columns": list(X_train.columns),
                 "categorical_categories": cats, "imputation_values": imputation_values,
                 "model_name": best_name}, PATHS.models / "failure_model.pkl")

    if best_name in ("RandomForest", "XGBoost"):
        importances = pd.Series(best_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
        importances.head(25).to_csv(PATHS.reports / "failure_model_feature_importance.csv")
        print("\nTop 15 feature importances:")
        print(importances.head(15))

    PATHS.reports.mkdir(parents=True, exist_ok=True)
    model_card = {
        "objective": f"Predict whether a machine will experience a failure within the next {7} days.",
        "label": LABEL_COL,
        "train_rows": len(X_train), "test_rows": len(X_test),
        "train_date_range": [str(train['date'].min().date()), str(train['date'].max().date())],
        "test_date_range": [str(test['date'].min().date()), str(test['date'].max().date())],
        "split_cutoff_date": str(cutoff.date()),
        "train_end_date_after_purge": str(train_end.date()),
        "purge_gap_days": 7,
        "imputation_strategy": "Training-set medians persisted and reused for test/inference",
        "train_positive_rate": round(float(y_train.mean()), 4),
        "test_positive_rate": round(float(y_test.mean()), 4),
        "n_features": X_train.shape[1],
        "models_compared": results,
        "best_model": best_name,
        "recommended_threshold": threshold_rec,
        "leakage_columns_excluded": sorted(LEAKAGE_COLS),
    }
    with open(PATHS.reports / "failure_model_card.json", "w") as fh:
        json.dump(model_card, fh, indent=2, default=str)
    print(f"\nArtifacts saved: {PATHS.models / 'failure_model.pkl'}, {PATHS.reports / 'failure_model_card.json'}")


if __name__ == "__main__":
    main()
