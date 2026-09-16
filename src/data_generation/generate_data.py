"""
CLI: generate the full MaintainIQ synthetic dataset and write it to
data/synthetic/ as Parquet (fast, typed, compact — see docs/data_generation.md).

Usage (from project root):
    python -m src.data_generation.generate_data
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import PATHS, SIM  # noqa: E402
from src.data_generation import simulate  # noqa: E402
from src.data_generation.engine import simulate_fleet  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

log = get_logger("data_generation.cli")


def main() -> None:
    t0 = time.time()
    PATHS.ensure()
    log.info("Generating MaintainIQ synthetic dataset | machines=%s plants=%s window=%s..%s seed=%s",
              SIM.n_machines, SIM.n_plants, SIM.start_date, SIM.end_date, SIM.random_seed)

    dim_plant = simulate.build_dim_plant()
    dim_machine_type = simulate.build_dim_machine_type()
    dim_product = simulate.build_dim_product()
    dim_failure_type = simulate.build_dim_failure_type()
    dim_maintenance_type = simulate.build_dim_maintenance_type()
    dim_date = simulate.build_dim_date(SIM.start_date, SIM.end_date)
    dim_machine = simulate.build_dim_machine()
    fact_environmental = simulate.build_dim_environmental_daily(dim_date)

    log.info("Dimensions built. Starting fleet simulation for %s machines across %s days...",
              len(dim_machine), len(dim_date))
    facts = simulate_fleet(dim_machine, dim_date, fact_environmental)

    tables = {
        "dim_plant": dim_plant,
        "dim_machine_type": dim_machine_type,
        "dim_product": dim_product,
        "dim_failure_type": dim_failure_type,
        "dim_maintenance_type": dim_maintenance_type,
        "dim_date": dim_date,
        "dim_machine": dim_machine,
        "fact_environmental": fact_environmental,
        **facts,
    }

    out_dir = PATHS.data_synthetic
    summary = []
    for name, df in tables.items():
        path = out_dir / f"{name}.parquet"
        df.to_parquet(path, index=False)
        summary.append((name, len(df), path.stat().st_size / 1024))

    log.info("Wrote %s tables to %s", len(tables), out_dir)
    print("\n=== MaintainIQ synthetic dataset summary ===")
    for name, n, kb in summary:
        print(f"  {name:<24} {n:>10,} rows   ({kb:>9,.1f} KB)")
    print(f"\nElapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
