"""
Root Cause Analysis — turns SHAP contributions + recent sensor trends into a
plain-English narrative a maintenance planner can act on, while being
explicit about the difference between statistical evidence and proven
causation (see docs/business_logic.md, "Correlation vs Causation").

Usage:
    python -m src.risk_engine.root_cause --machine M-0204
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS  # noqa: E402
from src.explainability.explain import explain_rows  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("risk_engine.root_cause")

FEATURE_LABELS = {
    "vibration_mm_s": "vibration", "temperature_c": "temperature", "pressure_bar": "pressure",
    "rotational_speed_rpm": "rotational speed", "acoustic_db": "acoustic level", "power_kw": "power draw",
}


def _humanize_feature(feature: str) -> str:
    for key, label in FEATURE_LABELS.items():
        if feature.startswith(key):
            suffix = feature[len(key):]
            if "drift_3v21" in suffix:
                return f"{label} short-term vs 21-day trend (drift)"
            if "roll3d" in suffix:
                return f"{label} (3-day average)"
            if "roll7d" in suffix:
                return f"{label} (7-day average)"
            if "roll21d" in suffix:
                return f"{label} (21-day average)"
            if "max" in suffix:
                return f"{label} (peak reading)"
            return label
    if feature.startswith("machine_type_id_"):
        return f"machine type ({feature.replace('machine_type_id_', '').replace('_', ' ')})"
    if feature == "days_since_last_maintenance":
        return "time since last maintenance"
    if feature == "n_failures_to_date":
        return "historical failure count"
    if feature == "machine_age_days":
        return "machine age"
    return feature.replace("_", " ")


def build_root_cause(machine_id: str, as_of_date: str | None = None) -> dict:
    df = pd.read_parquet(PATHS.data_processed / "features_daily.parquet")
    df = df[df["machine_id"] == machine_id]
    if df.empty:
        raise ValueError(f"Unknown machine_id: {machine_id}")
    row = df[df["date"] == pd.Timestamp(as_of_date)] if as_of_date else df.sort_values("date").tail(1)

    explanation = explain_rows(row).iloc[0]
    prob = explanation["failure_probability"]
    drivers = explanation["top_drivers"]

    evidence_lines = []
    for d in drivers:
        label = _humanize_feature(d["feature"])
        direction = "increasing risk" if d["shap_contribution"] > 0 else "reducing risk"
        evidence_lines.append(f"{label} — {direction} (SHAP contribution {d['shap_contribution']:+.3f})")

    r = row.iloc[0]
    context = {
        "machine_id": machine_id,
        "as_of_date": str(r["date"].date()),
        "machine_type": r["machine_type_id"],
        "plant": r["plant_id"],
        "criticality": r["criticality"],
        "days_since_last_maintenance": float(r["days_since_last_maintenance"]),
        "n_failures_to_date": float(r["n_failures_to_date"]),
    }

    top_signal = _humanize_feature(drivers[0]["feature"]) if drivers else "the listed signals"
    return {
        "context": context,
        "risk_score_pct": round(prob * 100, 1),
        "evidence": evidence_lines,
        "causal_disclaimer": (
            "These are statistical associations learned by the model (SHAP contributions), "
            f"not proven causal mechanisms. An elevated reading in '{top_signal}' is strong EVIDENCE "
            "worth investigating, but confirming the actual root cause requires physical inspection. "
            "Use this output to prioritize WHERE to look, not as a substitute for that inspection."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--machine", required=True)
    parser.add_argument("--date", default=None)
    args = parser.parse_args()

    result = build_root_cause(args.machine, args.date)
    print(f"\n=== Root Cause Analysis: {result['context']['machine_id']} "
          f"({result['context']['machine_type']}, {result['context']['plant']}) ===")
    print(f"As of: {result['context']['as_of_date']}")
    print(f"Failure risk (7-day horizon): {result['risk_score_pct']}%")
    print(f"Days since last maintenance: {result['context']['days_since_last_maintenance']:.0f}")
    print(f"Historical failure count: {result['context']['n_failures_to_date']:.0f}")
    print("\nTop contributing evidence:")
    for line in result["evidence"]:
        print(f"  - {line}")
    print(f"\n{result['causal_disclaimer']}")


if __name__ == "__main__":
    main()
