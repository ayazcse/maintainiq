"""
Anomaly Detection.

Two complementary techniques, deliberately combined rather than picked for
buzzword coverage:

  1. Per-machine rolling z-score / IQR on individual sensors — simple,
     transparent, and auditable ("vibration is 4.2 std devs above this
     machine's own 21-day baseline"). This is what a maintenance engineer
     can sanity-check by eye and is the right default for single-sensor
     alerting.

  2. Isolation Forest over the full engineered feature vector (all sensors +
     drift features together) — catches MULTIVARIATE anomalies where no
     single sensor is extreme but the *combination* is unusual (e.g. slightly
     elevated vibration + slightly elevated temperature + slightly reduced
     speed simultaneously — each individually inside 2 sigma, but jointly a
     meaningfully unusual operating state). This is the higher-value signal
     for genuinely novel degradation patterns a fixed threshold would miss.

Local Outlier Factor was considered and rejected for the production scoring
path: it is not natively inductive (no cheap .score_samples on new rows
without recomputing neighbours against the training set), which makes it a
poor fit for a system that needs to score new daily rows against a fitted
reference. It's kept available for offline analysis (see anomaly.py:lof_scan).

Usage:
    python -m src.anomaly_detection.detect
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS, SIM  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("anomaly_detection.detect")

SENSOR_MEAN_COLS = ["vibration_mm_s_mean", "temperature_c_mean", "pressure_bar_mean",
                     "rotational_speed_rpm_mean", "acoustic_db_mean", "power_kw_mean"]


def rolling_zscore_iqr_flags(df: pd.DataFrame, z_thresh: float = 3.5) -> pd.DataFrame:
    """For each machine and each sensor, z-score against that machine's own
    trailing 21-day rolling mean/std (already computed in feature engineering
    as *_roll21d), plus an IQR-based flag as a non-parametric cross-check."""
    out = df[["machine_id", "date"]].copy()
    contributing = pd.Series([[] for _ in range(len(df))], index=df.index)

    for col in SENSOR_MEAN_COLS:
        roll_mean_col = f"{col}_roll21d"
        if col not in df.columns or roll_mean_col not in df.columns:
            continue
        # rolling std per machine (21-day), computed once here (kept local to
        # anomaly detection since it's not needed elsewhere in the feature set)
        std_series = df.groupby("machine_id")[col].transform(
            lambda s: s.rolling(21, min_periods=5).std()
        )
        z = (df[col] - df[roll_mean_col]) / std_series.replace(0, np.nan)
        out[f"{col}_zscore"] = z

        q1 = df.groupby("machine_id")[col].transform(lambda s: s.rolling(60, min_periods=10).quantile(0.25))
        q3 = df.groupby("machine_id")[col].transform(lambda s: s.rolling(60, min_periods=10).quantile(0.75))
        iqr = (q3 - q1).replace(0, np.nan)
        iqr_flag = (df[col] > q3 + 1.5 * iqr) | (df[col] < q1 - 1.5 * iqr)
        out[f"{col}_iqr_flag"] = iqr_flag.fillna(False)

        flagged = (z.abs() > z_thresh) | out[f"{col}_iqr_flag"]
        for idx in df.index[flagged.fillna(False)]:
            contributing.at[idx] = contributing.at[idx] + [col.replace("_mean", "")]

    z_cols = [c for c in out.columns if c.endswith("_zscore")]
    out["univariate_anomaly_score"] = out[z_cols].abs().max(axis=1)
    out["univariate_anomaly_flag"] = out["univariate_anomaly_score"] > z_thresh
    out["contributing_signals"] = contributing.apply(lambda lst: ",".join(sorted(set(lst))) if lst else "")
    return out


def isolation_forest_scan(df: pd.DataFrame, contamination: float = 0.02) -> pd.Series:
    """Multivariate anomaly score across all engineered sensor + drift
    features. Trained fleet-wide (not per-machine) so it can also surface
    machines behaving unlike the rest of the fleet, not just unlike their
    own history."""
    feature_cols = [c for c in df.columns if any(s in c for s in SENSOR_MEAN_COLS)
                     and ("roll" in c or "drift" in c or c in SENSOR_MEAN_COLS)]
    X = df[feature_cols].copy()
    X = X.fillna(X.median(numeric_only=True))
    model = IsolationForest(n_estimators=300, contamination=contamination,
                             random_state=SIM.random_seed, n_jobs=-1)
    model.fit(X)
    # decision_function: higher = more normal. Flip sign so higher = more anomalous,
    # and min-max scale to a 0-100 "anomaly score" for business readability.
    raw = -model.decision_function(X)
    scaled = 100 * (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)
    return pd.Series(scaled, index=df.index, name="multivariate_anomaly_score")


def lof_scan(df: pd.DataFrame, n_neighbors: int = 35, contamination: float = 0.02) -> pd.Series:
    """Offline-only LOF scan, kept for analytical comparison (see module
    docstring for why Isolation Forest is used in the production scoring path)."""
    feature_cols = [c for c in df.columns if any(s in c for s in SENSOR_MEAN_COLS)
                     and ("roll" in c or "drift" in c or c in SENSOR_MEAN_COLS)]
    X = df[feature_cols].fillna(df[feature_cols].median(numeric_only=True))
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
    pred = lof.fit_predict(X)
    return pd.Series((pred == -1), index=df.index, name="lof_anomaly_flag")


def severity_from_scores(univariate_score: pd.Series, multivariate_score: pd.Series) -> pd.Series:
    combined = (univariate_score.fillna(0) / 6.0).clip(0, 1) * 0.5 + (multivariate_score / 100.0) * 0.5
    return pd.cut(combined, bins=[-0.01, 0.25, 0.5, 0.75, 1.01],
                  labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"])


def main() -> None:
    log.info("Loading engineered features...")
    df = pd.read_parquet(PATHS.data_processed / "features_daily.parquet")
    df = df.sort_values(["machine_id", "date"]).reset_index(drop=True)

    log.info("Running univariate rolling z-score / IQR scan...")
    uni = rolling_zscore_iqr_flags(df)

    log.info("Running multivariate Isolation Forest scan (fleet-wide)...")
    multi_score = isolation_forest_scan(df)

    result = uni.copy()
    result["multivariate_anomaly_score"] = multi_score
    result["severity"] = severity_from_scores(result["univariate_anomaly_score"], result["multivariate_anomaly_score"])
    result["machine_type_id"] = df["machine_type_id"]

    out_path = PATHS.data_processed / "anomalies_daily.parquet"
    result.to_parquet(out_path, index=False)

    print("\n=== Anomaly Detection Summary ===")
    print(result["severity"].value_counts())
    print(f"\nUnivariate flag rate: {result['univariate_anomaly_flag'].mean():.4%}")
    print(f"Rows scored: {len(result):,} -> {out_path}")

    top = result.sort_values("multivariate_anomaly_score", ascending=False).head(10)
    print("\nTop 10 most anomalous (machine, date, scores, contributing signals):")
    print(top[["machine_id", "date", "univariate_anomaly_score", "multivariate_anomaly_score",
               "severity", "contributing_signals"]].to_string(index=False))


if __name__ == "__main__":
    main()
