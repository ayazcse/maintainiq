"""Historical feature-distribution monitoring with sample-size safeguards.

This is a retrospective distribution-shift diagnostic over synthetic data. It
does not measure concept drift or model performance degradation; those require
fresh labelled outcomes and a production reference window.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("monitoring.drift")

EXCLUDED_COLUMNS = {
    "date", "machine_id", "installation_date",
    "days_to_next_failure", "failure_within_7d",
    "rul_lower_bound", "rul_upper_bound", "rul_event_observed",
    "rul_observed_days",
}


def population_stability_index(
    reference: Iterable[float],
    current: Iterable[float],
    *,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Calculate PSI using reference quantile bins and smoothed proportions."""
    ref = np.asarray(list(reference), dtype=float)
    cur = np.asarray(list(current), dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 2 or len(cur) < 2:
        raise ValueError("PSI requires at least two finite observations in each sample.")
    if bins < 2:
        raise ValueError("bins must be at least 2.")

    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) == 1:
        center = float(edges[0])
        margin = max(abs(center) * 1e-6, 1e-6)
        edges = np.array([-np.inf, center - margin, center + margin, np.inf], dtype=float)
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_pct = np.maximum(ref_counts / ref_counts.sum(), epsilon)
    cur_pct = np.maximum(cur_counts / cur_counts.sum(), epsilon)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compare_feature_distributions(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    feature_columns: Iterable[str] | None = None,
    min_samples: int = 30,
    psi_warning: float = 0.10,
    psi_high: float = 0.25,
    missing_warning: float = 0.05,
    missing_high: float = 0.15,
) -> dict:
    """Compare numeric features with PSI, KS, and missingness deltas."""
    if min_samples < 2:
        raise ValueError("min_samples must be at least 2.")
    columns = list(feature_columns) if feature_columns is not None else [
        col for col in reference.columns
        if col in current.columns
        and col not in EXCLUDED_COLUMNS
        and pd.api.types.is_numeric_dtype(reference[col])
        and pd.api.types.is_numeric_dtype(current[col])
    ]
    results = []
    for column in columns:
        if column not in reference or column not in current:
            continue
        ref_raw = pd.to_numeric(reference[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        cur_raw = pd.to_numeric(current[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        ref_values = ref_raw[np.isfinite(ref_raw)]
        cur_values = cur_raw[np.isfinite(cur_raw)]
        ref_missing = float(ref_raw.isna().mean())
        cur_missing = float(cur_raw.isna().mean())
        missing_delta = cur_missing - ref_missing
        missing_shift = abs(missing_delta)

        if min(len(ref_values), len(cur_values)) < min_samples:
            results.append({
                "feature": column,
                "status": "insufficient_sample",
                "reference_valid_rows": int(len(ref_values)),
                "current_valid_rows": int(len(cur_values)),
                "reference_missing_rate": round(ref_missing, 6),
                "current_missing_rate": round(cur_missing, 6),
                "missing_rate_delta": round(missing_delta, 6),
                "psi": None,
                "ks_statistic": None,
                "ks_p_value": None,
            })
            continue

        psi = population_stability_index(ref_values, cur_values)
        ks = ks_2samp(ref_values, cur_values, alternative="two-sided", method="auto")
        if psi >= psi_high or missing_shift >= missing_high:
            status = "high_shift"
        elif psi >= psi_warning or missing_shift >= missing_warning:
            status = "warning"
        else:
            status = "stable"
        results.append({
            "feature": column,
            "status": status,
            "reference_valid_rows": int(len(ref_values)),
            "current_valid_rows": int(len(cur_values)),
            "reference_missing_rate": round(ref_missing, 6),
            "current_missing_rate": round(cur_missing, 6),
            "missing_rate_delta": round(missing_delta, 6),
            "psi": round(psi, 6),
            "ks_statistic": round(float(ks.statistic), 6),
            "ks_p_value": round(float(ks.pvalue), 8),
        })

    counts = {
        state: sum(row["status"] == state for row in results)
        for state in ("stable", "warning", "high_shift", "insufficient_sample")
    }
    return {
        "report_type": "historical_feature_distribution_shift",
        "interpretation": (
            "Distribution shift is not proof of concept drift or model performance loss. "
            "Performance drift requires fresh labelled outcomes."
        ),
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "minimum_valid_samples_per_feature": int(min_samples),
        "thresholds": {
            "psi_warning": psi_warning,
            "psi_high": psi_high,
            "missing_rate_warning_delta": missing_warning,
            "missing_rate_high_delta": missing_high,
        },
        "summary": counts,
        "features": results,
    }


def build_historical_drift_report(
    frame: pd.DataFrame,
    *,
    min_samples: int = 30,
) -> dict:
    """Compare earliest 70% dates with the latest 15%; middle 15% is not used."""
    if "date" not in frame:
        raise ValueError("Input frame must contain a date column.")
    dates = pd.Series(pd.to_datetime(frame["date"]).dropna().unique()).sort_values().reset_index(drop=True)
    if len(dates) < 20:
        raise ValueError("At least 20 unique dates are required for drift diagnostics.")
    train_end_idx = max(1, int(len(dates) * 0.70))
    current_start_idx = min(len(dates) - 1, int(len(dates) * 0.85))
    date_values = pd.to_datetime(frame["date"])
    reference = frame[date_values <= dates.iloc[train_end_idx - 1]].copy()
    current = frame[date_values >= dates.iloc[current_start_idx]].copy()
    return compare_feature_distributions(
        reference,
        current,
        min_samples=min_samples,
    ) | {
        "reference_date_end": str(pd.Timestamp(dates.iloc[train_end_idx - 1]).date()),
        "current_date_start": str(pd.Timestamp(dates.iloc[current_start_idx]).date()),
        "data_source": "synthetic_feature_table",
    }


def main() -> None:
    feature_path = PATHS.data_processed / "features_daily.parquet"
    if not feature_path.is_file():
        raise SystemExit("features_daily.parquet not found; run feature engineering first.")
    frame = pd.read_parquet(feature_path)
    report = build_historical_drift_report(frame)
    PATHS.reports.mkdir(parents=True, exist_ok=True)
    output = PATHS.reports / "drift_report.json"
    output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log.info("Historical drift report saved to %s | summary=%s", output, report["summary"])
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
