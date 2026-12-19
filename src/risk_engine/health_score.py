"""
Machine Health Score (0-100).

A transparent, weighted composite — not a black box. Every component and
weight is listed here and in docs/business_logic.md so the score can be
defended in an interview or audit:

    health_score = 100 - (
          0.40 * failure_probability_component      (ML model output, 0-100 scale)
        + 0.25 * anomaly_component                   (multivariate anomaly score, 0-100)
        + 0.15 * maintenance_overdue_component        (how overdue vs. type schedule)
        + 0.10 * age_component                         (normalized machine age)
        + 0.10 * recent_failure_component               (failures in trailing 180 days)
    )

Bands (config.HEALTH_BANDS): Healthy 85-100, Watch 65-85, At Risk 40-65, Critical 0-40.

CALIBRATION NOTE: the classifier in src/models/failure_prediction.py uses
class_weight="balanced" to get usable recall at a realistic ~3.5% base
rate — but this shifts predict_proba() away from true calibrated
probabilities (average output ~0.5 rather than ~0.035), which would make
every machine in the fleet look "at risk". For any *displayed* probability
(health score, GenAI analyst, recommendation engine), we therefore fit a
one-way isotonic recalibration curve — raw model score -> empirical failure
frequency — on the model's own time-held-out evaluation set, and apply it
before using the probability in the health score. This is a standard
post-hoc calibration technique (see docs/ml_methodology.md); in a
production system this calibration set would be a dedicated third split,
not double-used with model evaluation.

Usage:
    python -m src.risk_engine.health_score
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import HEALTH_BANDS, PATHS  # noqa: E402
from src.models.failure_prediction import build_feature_matrix, time_aware_split  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("risk_engine.health_score")

WEIGHTS = {
    "failure_probability": 0.40,
    "anomaly": 0.25,
    "maintenance_overdue": 0.15,
    "age": 0.10,
    "recent_failures": 0.10,
}

MAINTENANCE_INTERVAL_BY_TYPE = {
    "CNC_Machine": 45, "Hydraulic_Press": 35, "Compressor": 50,
    "Industrial_Pump": 55, "Conveyor_System": 60, "Industrial_Motor": 40,
}


def band_for_score(score: float) -> str:
    for lo, hi, label in HEALTH_BANDS:
        if lo <= score <= hi:
            return label
    return "Critical"


def fit_probability_calibrator() -> IsotonicRegression:
    """Fit raw_score -> empirical_failure_frequency on the classifier's own
    time-held-out test split (see module docstring for the caveat)."""
    df = pd.read_parquet(PATHS.data_processed / "features_daily.parquet")
    df = df.sort_values("date").reset_index(drop=True)
    _, test, _, _ = time_aware_split(df, label_horizon_days=7)

    bundle = joblib.load(PATHS.models / "failure_model.pkl")
    feature_cols = bundle["feature_columns"]
    cats = bundle["categorical_categories"]
    model, scaler = bundle["model"], bundle["scaler"]

    X, _ = build_feature_matrix(
        test, encoder_categories=cats, imputation_values=bundle["imputation_values"]
    )
    X = X.reindex(columns=feature_cols, fill_value=0)
    X_input = scaler.transform(X) if scaler is not None else X
    raw_scores = model.predict_proba(X_input)[:, 1]

    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator.fit(raw_scores, test["failure_within_7d"].values)
    return calibrator


def compute_health_scores(as_of_date: str | None = None) -> pd.DataFrame:
    df = pd.read_parquet(PATHS.data_processed / "features_daily.parquet")
    if as_of_date:
        df = df[df["date"] == pd.Timestamp(as_of_date)]
    else:
        # latest available day per machine (typical "current state" snapshot)
        df = df.sort_values("date").groupby("machine_id").tail(1)

    anomalies = pd.read_parquet(PATHS.data_processed / "anomalies_daily.parquet")[
        ["machine_id", "date", "multivariate_anomaly_score"]
    ]
    df = df.merge(anomalies, on=["machine_id", "date"], how="left")
    df["multivariate_anomaly_score"] = df["multivariate_anomaly_score"].fillna(0)

    bundle = joblib.load(PATHS.models / "failure_model.pkl")
    feature_cols = bundle["feature_columns"]
    cats = bundle["categorical_categories"]
    model, scaler = bundle["model"], bundle["scaler"]
    X, _ = build_feature_matrix(
        df, encoder_categories=cats, imputation_values=bundle["imputation_values"]
    )
    X = X.reindex(columns=feature_cols, fill_value=0)
    X_input = scaler.transform(X) if scaler is not None else X
    raw_score = model.predict_proba(X_input)[:, 1]

    calibrator = fit_probability_calibrator()
    df["failure_probability"] = calibrator.predict(raw_score)
    df["failure_probability_raw_model_score"] = raw_score

    df["maintenance_interval_days"] = df["machine_type_id"].map(MAINTENANCE_INTERVAL_BY_TYPE).fillna(45)
    df["overdue_ratio"] = (df["days_since_last_preventive"].clip(upper=365)
                            / df["maintenance_interval_days"]).clip(0, 3)
    df["overdue_component"] = (df["overdue_ratio"] / 3 * 100).clip(0, 100)

    df["age_component"] = (df["machine_age_days"].clip(0, 3650) / 3650 * 100)

    df["recent_failure_component"] = (df["n_failures_to_date"].clip(0, 10) / 10 * 100)
    # (n_failures_to_date is cumulative-to-date; used here as a coarse proxy for
    #  "how failure-prone has this machine historically been", which is a
    #  legitimate input alongside the forward-looking ML probability.)

    df["failure_prob_component"] = (df["failure_probability"] * 100)

    penalty = (
        WEIGHTS["failure_probability"] * df["failure_prob_component"]
        + WEIGHTS["anomaly"] * df["multivariate_anomaly_score"]
        + WEIGHTS["maintenance_overdue"] * df["overdue_component"]
        + WEIGHTS["age"] * df["age_component"]
        + WEIGHTS["recent_failures"] * df["recent_failure_component"]
    )
    df["health_score"] = (100 - penalty).clip(0, 100).round(1)
    df["health_band"] = df["health_score"].apply(band_for_score)

    return df[["machine_id", "date", "machine_type_id", "plant_id", "criticality",
               "failure_probability", "multivariate_anomaly_score", "overdue_component",
               "age_component", "recent_failure_component", "health_score", "health_band"]]


def main() -> None:
    scores = compute_health_scores()
    out_path = PATHS.reports / "machine_health_scores.csv"
    PATHS.reports.mkdir(parents=True, exist_ok=True)
    scores.sort_values("health_score").to_csv(out_path, index=False)

    print("\n=== Fleet Health Distribution ===")
    print(scores["health_band"].value_counts())
    print(f"\nFleet average health score: {scores['health_score'].mean():.1f}")
    print(f"\nSaved -> {out_path}")
    print("\n10 lowest-health machines:")
    print(scores.sort_values("health_score").head(10)[
        ["machine_id", "machine_type_id", "plant_id", "criticality", "health_score", "health_band"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
