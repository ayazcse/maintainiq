"""Shared, cached data-loading helpers for the MaintainIQ Streamlit app.
Every page reads from the same pre-computed reports/ CSVs and synthetic
parquet tables the CLI pipeline produces — the app never retrains models."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config.settings import PATHS  # noqa: E402


@st.cache_data(ttl=600)
def load_csv(name: str) -> pd.DataFrame:
    path = PATHS.reports / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(ttl=600)
def load_parquet(name: str, source: str = "synthetic") -> pd.DataFrame:
    base = PATHS.data_synthetic if source == "synthetic" else PATHS.data_processed
    path = base / f"{name}.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def pipeline_ready() -> bool:
    """Return true only when the complete 2.0 app artifact set is present."""
    required = [
        PATHS.data_synthetic / "dim_machine.parquet",
        PATHS.data_synthetic / "fact_failures.parquet",
        PATHS.data_processed / "features_daily.parquet",
        PATHS.data_processed / "anomalies_daily.parquet",
        PATHS.models / "failure_model.pkl",
        PATHS.models / "rul_model.pkl",
        PATHS.reports / "business_impact.csv",
        PATHS.reports / "maintenance_recommendations.csv",
        PATHS.reports / "optimized_schedule.csv",
        PATHS.reports / "drift_report.json",
        PATHS.reports / "scenario_economics.csv",
        PATHS.reports / "failure_model_card.json",
        PATHS.reports / "rul_model_card.json",
    ]
    return all(path.is_file() for path in required)
