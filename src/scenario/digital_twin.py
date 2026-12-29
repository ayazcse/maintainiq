"""Deterministic single-machine what-if scenarios for the synthetic portfolio.

This is a model sensitivity tool, not a physical digital twin. It adjusts the
latest observed feature row, rebuilds rolling sensor features, and compares
calibrated model scores. Outputs are scenario estimates, not causal forecasts.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS  # noqa: E402
from src.feature_engineering.build_features import _add_rolling_features  # noqa: E402
from src.models.failure_prediction import align_columns, build_feature_matrix  # noqa: E402


DELTA_LIMITS = {
    "delta_vibration_mm_s": (-5.0, 10.0),
    "delta_temperature_c": (-30.0, 60.0),
    "delta_load_percent": (-50.0, 50.0),
    "delta_hours_run": (-24.0, 24.0),
}


def apply_scenario_deltas(
    machine_history: pd.DataFrame,
    deltas: dict[str, float],
) -> pd.DataFrame:
    """Apply bounded changes to the latest machine-day and rebuild rolling features."""
    if machine_history.empty:
        raise ValueError("No feature history exists for this machine.")
    unknown = set(deltas) - set(DELTA_LIMITS)
    if unknown:
        raise ValueError(f"Unsupported scenario inputs: {', '.join(sorted(unknown))}.")

    normalized = {}
    for name, value in deltas.items():
        value = float(value)
        lower, upper = DELTA_LIMITS[name]
        if not np.isfinite(value) or not lower <= value <= upper:
            raise ValueError(f"{name} must be between {lower} and {upper}.")
        normalized[name] = value

    history = machine_history.sort_values("date").copy().reset_index(drop=True)
    last = history.index[-1]

    def adjust(
        column: str, delta: float, floor: float | None = None,
        ceiling: float | None = None,
    ) -> None:
        if delta == 0:
            return
        if column not in history:
            raise ValueError(f"Required scenario feature '{column}' is missing.")
        value = float(history.at[last, column]) + delta
        if floor is not None:
            value = max(floor, value)
        if ceiling is not None:
            value = min(ceiling, value)
        history.at[last, column] = value

    vibration = normalized.get("delta_vibration_mm_s", 0.0)
    adjust("vibration_mm_s_mean", vibration, 0.0)
    adjust("vibration_mm_s_max", vibration, 0.0)
    temperature = normalized.get("delta_temperature_c", 0.0)
    adjust("temperature_c_mean", temperature)
    adjust("temperature_c_max", temperature)
    adjust("avg_load_percent", normalized.get("delta_load_percent", 0.0), 0.0)
    adjust("hours_run", normalized.get("delta_hours_run", 0.0), 0.0, 24.0)

    rebuilt = _add_rolling_features(history)
    return rebuilt.tail(1).reset_index(drop=True)


def _score(bundle: dict[str, Any], row: pd.DataFrame) -> float:
    X, _ = build_feature_matrix(
        row,
        encoder_categories=bundle["categorical_categories"],
        imputation_values=bundle.get("imputation_values"),
    )
    X = X.reindex(columns=bundle["feature_columns"], fill_value=0)
    scaler = bundle.get("scaler")
    model_input = scaler.transform(X) if scaler is not None else X
    raw_probability = float(bundle["model"].predict_proba(model_input)[:, 1][0])
    calibrator = bundle.get("calibrator")
    if calibrator is None:
        raise RuntimeError("Failure model artifact is missing its probability calibrator.")
    return float(np.clip(calibrator.predict([raw_probability])[0], 0.0, 1.0))


def evaluate_machine_scenario(machine_id: str, deltas: dict[str, float]) -> dict[str, Any]:
    """Compare baseline and scenario scores using the persisted calibrated classifier."""
    feature_path = PATHS.data_processed / "features_daily.parquet"
    model_path = PATHS.models / "failure_model.pkl"
    if not feature_path.is_file() or not model_path.is_file():
        raise FileNotFoundError("Feature table or trained failure model is missing; run the full pipeline.")
    frame = pd.read_parquet(feature_path)
    history = frame[frame["machine_id"].astype(str) == str(machine_id)].sort_values("date")
    if history.empty:
        raise KeyError(f"Unknown machine ID: {machine_id}")

    bundle = joblib.load(model_path)
    baseline_row = history.tail(1).copy().reset_index(drop=True)
    scenario_row = apply_scenario_deltas(history, deltas)
    baseline_probability = _score(bundle, baseline_row)
    scenario_probability = _score(bundle, scenario_row)

    train_end = bundle.get("train_end_date")
    training_reference = frame
    if train_end:
        training_reference = frame[pd.to_datetime(frame["date"]) <= pd.Timestamp(train_end)]
    if training_reference.empty:
        raise RuntimeError("Training-period feature reference is unavailable.")

    changed = [
        "vibration_mm_s_mean", "vibration_mm_s_max",
        "temperature_c_mean", "temperature_c_max",
        "avg_load_percent", "hours_run",
    ]
    for base in ("vibration_mm_s_mean", "temperature_c_mean"):
        changed.extend([f"{base}_roll3d", f"{base}_roll7d", f"{base}_roll21d", f"{base}_drift_3v21"])

    warnings = []
    for column in changed:
        if column not in scenario_row or column not in training_reference:
            continue
        values = pd.to_numeric(training_reference[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        if values.empty:
            continue
        value = float(scenario_row.iloc[0][column])
        lower, upper = float(values.min()), float(values.max())
        if value < lower or value > upper:
            warnings.append({
                "feature": column,
                "scenario_value": round(value, 4),
                "training_min": round(lower, 4),
                "training_max": round(upper, 4),
            })

    return {
        "machine_id": str(machine_id),
        "snapshot_date": str(pd.Timestamp(baseline_row.iloc[0]["date"]).date()),
        "baseline_failure_probability": round(baseline_probability, 6),
        "scenario_failure_probability": round(scenario_probability, 6),
        "change_percentage_points": round((scenario_probability - baseline_probability) * 100, 4),
        "scenario_deltas": {key: float(value) for key, value in deltas.items()},
        "out_of_training_range_warnings": warnings,
        "interpretation": "Illustrative model sensitivity only; not a causal or physical failure forecast.",
        "data_notice": "All machine history and outcomes are synthetic.",
    }
