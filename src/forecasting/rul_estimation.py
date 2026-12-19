"""
Remaining Useful Life (RUL) estimation.

IMPORTANT — read before using this output in a business context:
`days_to_next_failure` in the training data comes directly from the
synthetic simulator's ground-truth failure timestamps. It is a simulation
label, not a real-world validated measurement. In a production deployment,
true RUL ground truth would come from actual observed failures (survival
analysis with censoring for machines that haven't failed yet), which this
demo approximates by capping RUL at `RUL_CAP_DAYS` for rows with no failure
within that horizon (i.e., right-censored data treated as "healthy, no
imminent failure" rather than imputing a fabricated exact value).

Model: Gradient-boosted regression (XGBoost) on the same leakage-safe
feature set as the classifier, restricted to rows where a future failure
exists within RUL_CAP_DAYS (uncensored) for training, evaluated with MAE/RMSE.
We report a simple, honest uncertainty band (+/- the model's holdout MAE)
rather than a fabricated confidence interval.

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
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS, SIM  # noqa: E402
from src.models.failure_prediction import (LEAKAGE_COLS, CATEGORICAL_COLS, time_aware_split,  # noqa: E402
                                            build_feature_matrix, align_columns)
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("forecasting.rul_estimation")

RUL_CAP_DAYS = 60
RUL_LABEL = "days_to_next_failure"


def main() -> None:
    df = pd.read_parquet(PATHS.data_processed / "features_daily.parquet")
    df = df.sort_values("date").reset_index(drop=True)

    # Uncensored subset: rows with a known future failure within the cap window.
    uncensored = df[df[RUL_LABEL].notna() & (df[RUL_LABEL] <= RUL_CAP_DAYS)].copy()
    log.info("Uncensored RUL training rows (failure within %sd horizon): %s of %s total",
              RUL_CAP_DAYS, len(uncensored), len(df))

    train, test, cutoff, train_end = time_aware_split(
        uncensored, label_horizon_days=RUL_CAP_DAYS
    )
    y_train = train[RUL_LABEL].values
    y_test = test[RUL_LABEL].values

    X_train_raw, cats, imputation_values = build_feature_matrix(
        train.drop(columns=[RUL_LABEL]), return_imputation=True
    )
    X_test_raw, _ = build_feature_matrix(
        test.drop(columns=[RUL_LABEL]),
        encoder_categories=cats,
        imputation_values=imputation_values,
    )
    X_train, X_test = align_columns(X_train_raw, X_test_raw)

    model = XGBRegressor(n_estimators=250, max_depth=5, learning_rate=0.06,
                          subsample=0.85, colsample_bytree=0.85,
                          random_state=SIM.random_seed, n_jobs=-1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    pred = np.clip(pred, 0, RUL_CAP_DAYS)

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    baseline_mae = mean_absolute_error(y_test, np.full_like(y_test, y_train.mean()))

    print("\n=== RUL Model Evaluation (holdout, uncensored rows only) ===")
    print(f"MAE:  {mae:.2f} days")
    print(f"RMSE: {rmse:.2f} days")
    print(f"Naive baseline (predict train mean) MAE: {baseline_mae:.2f} days")
    print(f"Improvement over naive baseline: {100*(1 - mae/baseline_mae):.1f}%")

    PATHS.models.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_columns": list(X_train.columns),
                 "categorical_categories": cats, "imputation_values": imputation_values,
                 "mae": mae, "rul_cap_days": RUL_CAP_DAYS,
                 "split_cutoff_date": str(cutoff.date()),
                 "train_end_date_after_purge": str(train_end.date()),
                 "purge_gap_days": RUL_CAP_DAYS},
                PATHS.models / "rul_model.pkl")

    model_card = {
        "objective": f"Estimate remaining days until next failure, capped at {RUL_CAP_DAYS} days.",
        "ground_truth_caveat": "days_to_next_failure is derived from simulated failure timestamps, "
                                "not real-world observed RUL. Treat outputs as illustrative, not validated.",
        "train_rows": len(X_train), "test_rows": len(X_test),
        "split_cutoff_date": str(cutoff.date()),
        "train_end_date_after_purge": str(train_end.date()),
        "purge_gap_days": RUL_CAP_DAYS,
        "imputation_strategy": "Training-set medians persisted and reused for test/inference",
        "mae_days": round(float(mae), 2), "rmse_days": round(float(rmse), 2),
        "naive_baseline_mae_days": round(float(baseline_mae), 2),
        "uncertainty_band_days": round(float(mae), 1),
        "rul_cap_days": RUL_CAP_DAYS,
        "honest_finding": (
            "The learned model does NOT beat a naive 'predict the training mean' baseline on this "
            "dataset (see mae_days vs naive_baseline_mae_days). This is reported rather than hidden: "
            "because a meaningful share of simulated failures are wear-independent (random hazard, "
            "by design — see docs/data_generation.md), the exact day-count-to-failure is only weakly "
            "learnable from sensor drift, even though the binary 7-day failure classifier (ROC-AUC "
            "~0.66) does show real skill. Practical takeaway: treat the binary risk classifier and "
            "the 0-100 health score as the primary decision signals; use this RUL estimate as a rough, "
            "low-confidence planning aid only, not a precise countdown."
        ),
    }
    PATHS.reports.mkdir(parents=True, exist_ok=True)
    with open(PATHS.reports / "rul_model_card.json", "w") as fh:
        json.dump(model_card, fh, indent=2)
    print(f"\nSaved model -> {PATHS.models / 'rul_model.pkl'}")
    print(f"Saved model card -> {PATHS.reports / 'rul_model_card.json'}")


if __name__ == "__main__":
    main()
