"""Deterministic synthetic telemetry producer for local demonstrations.

Example:
    python -m src.ingestion.telemetry_simulator --count 100 --seed 42 --process
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from config.settings import PATHS
from src.ingestion.telemetry import enqueue_event, process_pending_events


def generate_events(
    machine_ids: list[str],
    *,
    count: int = 100,
    seed: int = 42,
    start_at: datetime | None = None,
) -> list[dict]:
    if not machine_ids:
        raise ValueError("machine_ids must not be empty.")
    if count < 1 or count > 10000:
        raise ValueError("count must be between 1 and 10000.")
    rng = np.random.default_rng(seed)
    start = start_at or datetime(2025, 12, 31, 23, 59, tzinfo=timezone.utc)
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    else:
        start = start.astimezone(timezone.utc)

    events = []
    for index in range(count):
        readings = {
            "vibration_mm_s": max(0.1, float(rng.normal(2.6, 0.65))),
            "temperature_c": float(rng.normal(62.0, 7.0)),
            "pressure_bar": max(0.5, float(rng.normal(6.0, 0.7))),
            "rotational_speed_rpm": max(100.0, float(rng.normal(1800.0, 180.0))),
            "acoustic_db": float(rng.normal(70.0, 5.0)),
            "power_kw": max(0.1, float(rng.normal(30.0, 4.0))),
        }
        # Inject deterministic abnormal events to demonstrate alert handling.
        if index % 25 == 0:
            readings["vibration_mm_s"] = float(rng.uniform(7.5, 9.5))
        if index % 50 == 0:
            readings["temperature_c"] = float(rng.uniform(88.0, 100.0))
        events.append({
            "event_id": f"sim-{seed}-{index:06d}",
            "machine_id": str(machine_ids[int(rng.integers(0, len(machine_ids)))]),
            "timestamp": start + timedelta(seconds=index),
            "readings": readings,
        })
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic synthetic telemetry.")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--process", action="store_true", help="Process the queue after ingestion.")
    args = parser.parse_args()

    machine_path = PATHS.data_synthetic / "dim_machine.parquet"
    if not machine_path.is_file():
        raise SystemExit("Machine dimension not found. Run scripts/run_pipeline.py first.")
    machines = pd.read_parquet(machine_path)
    events = generate_events(
        machines["machine_id"].astype(str).tolist(),
        count=args.count,
        seed=args.seed,
    )
    inserted = sum(not enqueue_event(event)["duplicate"] for event in events)
    print(f"Enqueued {inserted} new synthetic telemetry events (seed={args.seed}).")
    if args.process:
        print(process_pending_events())
    print("Telemetry is simulated; threshold alerts are illustrative, not OEM-certified.")


if __name__ == "__main__":
    main()
