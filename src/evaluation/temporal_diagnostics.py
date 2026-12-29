"""Leakage-aware rolling-origin and subgroup diagnostics for model evaluation."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


def _rolling_date_windows(
    dates: pd.Series, n_splits: int = 3, min_train_fraction: float = 0.50
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Return expanding-window (train_end, validation_end) boundaries."""
    if n_splits < 1:
        raise ValueError("n_splits must be at least 1.")
    if not 0 < min_train_fraction < 1:
        raise ValueError("min_train_fraction must be between 0 and 1.")
    unique_dates = pd.Series(pd.to_datetime(dates).dropna().unique()).sort_values().reset_index(drop=True)
    n_dates = len(unique_dates)
    initial_train = int(n_dates * min_train_fraction)
    remaining = n_dates - initial_train
    if initial_train < 2 or remaining < n_splits:
        raise ValueError("Not enough unique dates for the requested rolling-origin folds.")
    blocks = np.array_split(np.arange(initial_train, n_dates), n_splits)
    windows = []
    for block in blocks:
        if len(block) == 0:
            continue
        train_end_index = int(block[0]) - 1
        windows.append((pd.Timestamp(unique_dates.iloc[train_end_index]),
                        pd.Timestamp(unique_dates.iloc[int(block[-1])])))
    return windows


def rolling_origin_classification(
    frame: pd.DataFrame,
    estimator: Any,
    label_col: str,
    n_splits: int = 3,
    min_train_fraction: float = 0.50,
    scale: bool = False,
) -> list[dict]:
    """Refit expanding-window classifiers; preprocessing is refit on each fold's train only.

    The input frame must exclude the final holdout. Fold validation windows are
    strictly later than their corresponding training windows.
    """
    from src.models.failure_prediction import build_feature_matrix, align_columns

    frame = frame.reset_index(drop=True)
    windows = _rolling_date_windows(frame["date"], n_splits, min_train_fraction)
    dates = pd.to_datetime(frame["date"])
    results: list[dict] = []
    previous_validation_end = None

    for fold_number, (train_end, validation_end) in enumerate(windows, start=1):
        train = frame[dates <= train_end].copy()
        validation = frame[(dates > train_end) & (dates <= validation_end)].copy()
        if validation.empty or train.empty:
            continue
        y_train = train[label_col].astype(int).to_numpy()
        y_validation = validation[label_col].astype(int).to_numpy()
        if len(np.unique(y_train)) < 2 or len(np.unique(y_validation)) < 2:
            results.append({
                "fold": fold_number,
                "train_end": str(train_end.date()),
                "validation_end": str(validation_end.date()),
                "status": "skipped_single_class_partition",
                "train_rows": len(train),
                "validation_rows": len(validation),
            })
            continue

        X_train, categories, imputation = build_feature_matrix(
            train, return_imputation=True
        )
        X_validation, _ = build_feature_matrix(
            validation, encoder_categories=categories,
            imputation_values=imputation,
        )
        X_train, X_validation = align_columns(X_train, X_validation)

        scaler = StandardScaler() if scale else None
        if scaler is not None:
            X_train_input = scaler.fit_transform(X_train)
            X_validation_input = scaler.transform(X_validation)
        else:
            X_train_input, X_validation_input = X_train, X_validation

        fitted = clone(estimator)
        fitted.fit(X_train_input, y_train)
        scores = fitted.predict_proba(X_validation_input)[:, 1]
        results.append({
            "fold": fold_number,
            "status": "evaluated",
            "train_rows": len(train),
            "validation_rows": len(validation),
            "train_end": str(train_end.date()),
            "validation_start": str(pd.to_datetime(validation["date"]).min().date()),
            "validation_end": str(validation_end.date()),
            "positive_rate": round(float(y_validation.mean()), 6),
            "pr_auc": round(float(average_precision_score(y_validation, scores)), 6),
            "roc_auc": round(float(roc_auc_score(y_validation, scores)), 6),
            "raw_brier_score": round(float(brier_score_loss(y_validation, scores)), 6),
            "probability_stage": "raw_estimator_output_not_calibrated",
        })
        previous_validation_end = validation_end

    return results


def classification_subgroup_metrics(
    frame: pd.DataFrame,
    y_true: np.ndarray,
    y_score: np.ndarray,
    group_columns: tuple[str, ...] = ("plant_id", "machine_type_id", "criticality"),
    min_group_size: int = 30,
) -> dict[str, list[dict]]:
    """Report final-holdout discrimination/calibration by operational subgroup."""
    frame = frame.reset_index(drop=True)
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    if len(frame) != len(y_true) or len(y_true) != len(y_score):
        raise ValueError("frame, y_true and y_score must have identical lengths.")
    report: dict[str, list[dict]] = {}

    for column in group_columns:
        if column not in frame.columns:
            continue
        rows = []
        groups = frame[column].fillna("UNKNOWN").astype(str)
        for group_value, positions in groups.groupby(groups).groups.items():
            idx = np.asarray(list(positions), dtype=int)
            labels = y_true[idx]
            scores = y_score[idx]
            if len(idx) < min_group_size:
                continue
            both_classes = len(np.unique(labels)) == 2
            rows.append({
                "group": str(group_value),
                "rows": int(len(idx)),
                "positive_rows": int(labels.sum()),
                "positive_rate": round(float(labels.mean()), 6),
                "pr_auc": round(float(average_precision_score(labels, scores)), 6) if labels.sum() else None,
                "roc_auc": round(float(roc_auc_score(labels, scores)), 6) if both_classes else None,
                "brier_score": round(float(brier_score_loss(labels, scores)), 6),
                "status": "evaluated" if both_classes else "single_class_auc_unavailable",
            })
        report[column] = rows
    return report


def rul_subgroup_metrics(
    frame: pd.DataFrame,
    actual_days: np.ndarray,
    predicted_days: np.ndarray,
    event_observed: np.ndarray,
    group_columns: tuple[str, ...] = ("plant_id", "machine_type_id", "criticality"),
    min_event_rows: int = 10,
) -> dict[str, list[dict]]:
    """Report conditional event-only RUL errors and censoring rates by subgroup."""
    frame = frame.reset_index(drop=True)
    actual_days = np.asarray(actual_days, dtype=float)
    predicted_days = np.asarray(predicted_days, dtype=float)
    event_observed = np.asarray(event_observed, dtype=bool)
    if not (len(frame) == len(actual_days) == len(predicted_days) == len(event_observed)):
        raise ValueError("frame and RUL arrays must have identical lengths.")
    report: dict[str, list[dict]] = {}

    for column in group_columns:
        if column not in frame.columns:
            continue
        rows = []
        groups = frame[column].fillna("UNKNOWN").astype(str)
        for group_value, positions in groups.groupby(groups).groups.items():
            idx = np.asarray(list(positions), dtype=int)
            event_mask = event_observed[idx]
            n_events = int(event_mask.sum())
            if n_events < min_event_rows:
                continue
            errors = predicted_days[idx][event_mask] - actual_days[idx][event_mask]
            rows.append({
                "group": str(group_value),
                "rows": int(len(idx)),
                "event_rows": n_events,
                "censored_rows": int(len(idx) - n_events),
                "event_rate": round(float(n_events / len(idx)), 6),
                "event_only_mae_days": round(float(mean_absolute_error(actual_days[idx][event_mask], predicted_days[idx][event_mask])), 4),
                "event_only_rmse_days": round(float(np.sqrt(mean_squared_error(actual_days[idx][event_mask], predicted_days[idx][event_mask]))), 4),
                "mean_error_days": round(float(errors.mean()), 4),
            })
        report[column] = rows
    return report
