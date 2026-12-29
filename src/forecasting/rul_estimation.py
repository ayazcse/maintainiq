"""
Censor-aware Remaining Useful Life (RUL) modelling.

The simulator provides the next observed failure time for rows where a failure
occurs during the observation window. Rows without a failure are right-censored
at the end of the observation window. The model uses XGBoost's Accelerated
Failure Time (AFT) objective, so censored rows contribute valid survival
information rather than being silently discarded.

All outputs remain illustrative because the telemetry and failure events are
synthetic. RUL is capped at RUL_CAP_DAYS; events beyond that horizon are
right-censored at the cap.

Usage:
    python -m src.forecasting.rul_estimation
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS, SIM  # noqa: E402
from src.models.failure_prediction import build_feature_matrix, align_columns  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402
from src.evaluation.temporal_diagnostics import rul_subgroup_metrics  # noqa: E402

log = get_logger("forecasting.rul_estimation")

RUL_CAP_DAYS = 60
RUL_LABEL = "days_to_next_failure"
DATE_COL = "date"


def build_survival_targets(
    df: pd.DataFrame, observation_end: pd.Timestamp, cap_days: int = RUL_CAP_DAYS
) -> pd.DataFrame:
    """Create capped event/censoring targets from the simulation observation window.

    Event rows have exact lower=upper bounds. Rows with no event within the
    prediction horizon are right-censored: lower bound is observed follow-up
    (capped at cap_days), upper bound is +infinity. Rows with no follow-up are
    omitted because they contain no survival exposure.
    """
    if cap_days <= 0:
        raise ValueError("cap_days must be positive.")
    out = df.copy()
    dates = pd.to_datetime(out[DATE_COL])
    observed_followup = (pd.Timestamp(observation_end) - dates).dt.total_seconds() / 86400.0
    observed_followup = observed_followup.clip(lower=0.0)

    next_failure = pd.to_numeric(out[RUL_LABEL], errors="coerce")
    event_observed = (
        next_failure.notna()
        & (next_failure > 0)
        & (next_failure <= cap_days)
        & (next_failure <= observed_followup)
    )
    followup = np.minimum(observed_followup.to_numpy(dtype=float), float(cap_days))
    event_time = np.minimum(next_failure.fillna(np.inf).to_numpy(dtype=float), float(cap_days))

    lower = np.where(event_observed.to_numpy(), event_time, followup)
    upper = np.where(event_observed.to_numpy(), event_time, np.inf)
    valid = np.isfinite(lower) & (lower > 0)

    out = out.loc[valid].copy()
    out["rul_lower_bound"] = lower[valid]
    out["rul_upper_bound"] = upper[valid]
    out["rul_event_observed"] = event_observed.to_numpy(dtype=bool)[valid]
    out["rul_observed_days"] = lower[valid]
    return out


def temporal_split_three_way(df: pd.DataFrame):
    """Partition by unique dates; no calendar date is shared across partitions."""
    dates = pd.Series(pd.to_datetime(df[DATE_COL]).dropna().unique()).sort_values().reset_index(drop=True)
    if len(dates) < 3:
        raise ValueError("At least three unique dates are required for RUL temporal validation.")
    train_idx = max(1, min(len(dates) - 2, int(len(dates) * 0.70)))
    validation_idx = max(train_idx + 1, min(len(dates) - 1, int(len(dates) * 0.85)))
    train_end = dates.iloc[train_idx - 1]
    validation_end = dates.iloc[validation_idx - 1]
    date_values = pd.to_datetime(df[DATE_COL])
    train = df[date_values <= train_end].copy()
    validation = df[(date_values > train_end) & (date_values <= validation_end)].copy()
    test = df[date_values > validation_end].copy()
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("RUL temporal split produced an empty partition.")
    return train, validation, test, train_end, validation_end


def harrell_concordance_index(
    observed_time: np.ndarray, event_observed: np.ndarray, predicted_time: np.ndarray
) -> float:
    """Harrell's C-index; lower predicted RUL should rank earlier events as riskier."""
    observed_time = np.asarray(observed_time, dtype=float)
    event_observed = np.asarray(event_observed, dtype=bool)
    predicted_time = np.asarray(predicted_time, dtype=float)
    concordant = 0.0
    comparable = 0.0
    for i in range(len(observed_time)):
        if not event_observed[i]:
            continue
        later = observed_time[i] < observed_time
        valid = later
        n = int(valid.sum())
        if n == 0:
            continue
        comparable += n
        better = predicted_time[i] < predicted_time[valid]
        tied = np.isclose(predicted_time[i], predicted_time[valid])
        concordant += float(better.sum()) + 0.5 * float(tied.sum())
    return float(concordant / comparable) if comparable else float("nan")


class AFTPredictor:
    """DataFrame-friendly adapter so existing callers can keep using .predict(X)."""

    def __init__(self, booster: xgb.Booster, cap_days: int = RUL_CAP_DAYS):
        self.booster = booster
        self.cap_days = cap_days

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        matrix = xgb.DMatrix(features)
        best_iteration = getattr(self.booster, "best_iteration", None)
        iteration_range = (0, int(best_iteration) + 1) if best_iteration is not None else (0, 0)
        log_time = self.booster.predict(
            matrix, output_margin=True, iteration_range=iteration_range
        )
        return np.clip(np.exp(log_time), 0.0, float(self.cap_days))


def _matrix(features: pd.DataFrame, lower: np.ndarray, upper: np.ndarray) -> xgb.DMatrix:
    matrix = xgb.DMatrix(features)
    matrix.set_float_info("label_lower_bound", np.asarray(lower, dtype=np.float32))
    matrix.set_float_info("label_upper_bound", np.asarray(upper, dtype=np.float32))
    return matrix


def main() -> None:
    df = pd.read_parquet(PATHS.data_processed / "features_daily.parquet")
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    observation_end = df[DATE_COL].max()
    survival = build_survival_targets(df, observation_end)
    log.info(
        "Censor-aware RUL rows: %s of %s total; observed events=%s, right-censored=%s",
        len(survival), len(df), int(survival["rul_event_observed"].sum()),
        int((~survival["rul_event_observed"]).sum()),
    )

    train, validation, test, train_end, validation_end = temporal_split_three_way(survival)
    if not train["rul_event_observed"].any() or not validation["rul_event_observed"].any():
        raise ValueError("Train and validation partitions must contain observed failures.")

    X_train_raw, categories, imputation = build_feature_matrix(
        train.drop(columns=[RUL_LABEL, "rul_lower_bound", "rul_upper_bound",
                            "rul_event_observed", "rul_observed_days"]),
        return_imputation=True,
    )
    X_validation_raw, _ = build_feature_matrix(
        validation.drop(columns=[RUL_LABEL, "rul_lower_bound", "rul_upper_bound",
                                 "rul_event_observed", "rul_observed_days"]),
        encoder_categories=categories, imputation_values=imputation,
    )
    X_test_raw, _ = build_feature_matrix(
        test.drop(columns=[RUL_LABEL, "rul_lower_bound", "rul_upper_bound",
                           "rul_event_observed", "rul_observed_days"]),
        encoder_categories=categories, imputation_values=imputation,
    )
    X_train, X_validation = align_columns(X_train_raw, X_validation_raw)
    X_train, X_test = align_columns(X_train, X_test_raw)
    X_validation = X_validation.reindex(columns=X_train.columns, fill_value=0)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    dtrain = _matrix(X_train, train["rul_lower_bound"], train["rul_upper_bound"])
    dvalidation = _matrix(X_validation, validation["rul_lower_bound"], validation["rul_upper_bound"])
    dtest = xgb.DMatrix(X_test)

    params = {
        "objective": "survival:aft",
        "eval_metric": "aft-nloglik",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": 1.2,
        "tree_method": "hist",
        "max_depth": 5,
        "eta": 0.04,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "seed": SIM.random_seed,
        "nthread": -1,
    }
    booster = xgb.train(
        params, dtrain, num_boost_round=1200,
        evals=[(dtrain, "train"), (dvalidation, "validation")],
        early_stopping_rounds=60, verbose_eval=False,
    )
    predictor = AFTPredictor(booster)
    predicted_test = predictor.predict(X_test)

    # Event-only MAE/RMSE answer the conditional question: when a failure is
    # observed within the horizon, how close is the predicted event time?
    test_events = test["rul_event_observed"].to_numpy(dtype=bool)
    event_actual = test.loc[test_events, "rul_observed_days"].to_numpy(dtype=float)
    event_predicted = predicted_test[test_events]
    if len(event_actual) == 0:
        raise ValueError("The final temporal test partition contains no observed failures.")
    mae = float(mean_absolute_error(event_actual, event_predicted))
    rmse = float(np.sqrt(mean_squared_error(event_actual, event_predicted)))

    train_events = train.loc[train["rul_event_observed"], "rul_observed_days"].to_numpy(dtype=float)
    baseline_prediction = float(np.median(train_events))
    baseline_mae = float(mean_absolute_error(event_actual, np.full_like(event_actual, baseline_prediction)))

    # O(n^2) C-index is calculated on a reproducible sample, not the full fleet-day table.
    sample_n = min(5000, len(test))
    sampled = test.sample(n=sample_n, random_state=SIM.random_seed) if len(test) > sample_n else test
    sample_positions = test.index.get_indexer(sampled.index)
    c_index = harrell_concordance_index(
        sampled["rul_observed_days"].to_numpy(dtype=float),
        sampled["rul_event_observed"].to_numpy(dtype=bool),
        predicted_test[sample_positions],
    )

    subgroup_results = rul_subgroup_metrics(
        test.reset_index(drop=True),
        test["rul_observed_days"].to_numpy(dtype=float),
        predicted_test,
        test_events,
        group_columns=("plant_id", "machine_type_id", "criticality"),
        min_event_rows=10,
    )

    print("\n=== Censor-aware RUL evaluation (chronological final test) ===")
    print(f"Rows: {len(test):,} | observed events: {int(test_events.sum()):,} | censored: {int((~test_events).sum()):,}")
    print(f"Event-only MAE: {mae:.2f} days | RMSE: {rmse:.2f} days")
    print(f"Train-event median baseline MAE: {baseline_mae:.2f} days")
    print(f"Harrell C-index (sample n={sample_n:,}): {c_index:.4f}")

    PATHS.models.mkdir(parents=True, exist_ok=True)
    PATHS.reports.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": predictor,
        "feature_columns": list(X_train.columns),
        "categorical_categories": categories,
        "imputation_values": imputation,
        "rul_cap_days": RUL_CAP_DAYS,
        "model_type": "xgboost_survival_aft",
        "split_strategy": "chronological_train_validation_untouched_test",
        "train_end_date": str(pd.Timestamp(train_end).date()),
        "validation_end_date": str(pd.Timestamp(validation_end).date()),
    }, PATHS.models / "rul_model.pkl")

    model_card = {
        "objective": f"Estimate capped remaining time to next failure (maximum {RUL_CAP_DAYS} days) using right-censored survival labels.",
        "ground_truth_caveat": "Synthetic simulator failure timestamps only; not real-world validated RUL.",
        "censoring_method": "Rows without an observed failure within the cap are right-censored at min(observation_end - row_date, cap_days).",
        "model": "XGBoost Accelerated Failure Time (AFT), normal log-time distribution.",
        "split_strategy": "chronological 70% train / 15% validation / 15% untouched test by unique calendar dates",
        "train_rows": len(train), "validation_rows": len(validation), "test_rows": len(test),
        "train_event_rows": int(train["rul_event_observed"].sum()),
        "validation_event_rows": int(validation["rul_event_observed"].sum()),
        "test_event_rows": int(test_events.sum()),
        "test_censored_rows": int((~test_events).sum()),
        "event_only_mae_days": round(mae, 3),
        "event_only_rmse_days": round(rmse, 3),
        "train_event_median_baseline_mae_days": round(baseline_mae, 3),
        "harrell_c_index_sampled": round(c_index, 4) if np.isfinite(c_index) else None,
        "final_test_subgroup_diagnostics": subgroup_results,
        "c_index_sample_size": sample_n,
        "rul_cap_days": RUL_CAP_DAYS,
        "train_end_date": str(pd.Timestamp(train_end).date()),
        "validation_end_date": str(pd.Timestamp(validation_end).date()),
        "test_end_date": str(pd.to_datetime(test[DATE_COL]).max().date()),
        "preprocessing_fit_partition": "train_only",
        "early_stopping_partition": "validation",
        "final_test_used_for": "one-time evaluation only",
        "limitations": [
            "Synthetic telemetry and failure events; results do not establish factory performance.",
            "Event-only MAE/RMSE are conditional on a failure being observed within the capped horizon.",
            "Harrell C-index is estimated on a deterministic sample of at most 5000 test rows.",
            "AFT output is a model-based time estimate, not a calibrated prediction interval.",
        ],
    }
    with open(PATHS.reports / "rul_model_card.json", "w") as fh:
        json.dump(model_card, fh, indent=2)
    print(f"\nSaved model -> {PATHS.models / 'rul_model.pkl'}")
    print(f"Saved model card -> {PATHS.reports / 'rul_model_card.json'}")


if __name__ == "__main__":
    main()
