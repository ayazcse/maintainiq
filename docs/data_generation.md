# How the Synthetic Data Is Built (and Calibrated)

## Why simulate rather than sample random numbers

A predictive maintenance dataset is only useful for demonstrating ML/analytics skill if failures
are *related* to something observable beforehand. Independent random numbers for every column
would produce a dataset where no model could ever legitimately beat chance — which would make
every downstream claim in this project either fake (if I reported good metrics anyway) or
pointless (if I honestly reported AUC ≈ 0.5 everywhere). So the simulator (`src/data_generation/`)
gives every machine a hidden, continuous **wear** state that mechanically drives everything else.

## The wear-state model

For each machine, each simulated day:

```
wear += wear_rate_base(machine_type) × WEAR_RATE_BASE_MULTIPLIER × (load/100) × 24
        × age_multiplier(age_years) + AGING_DAILY_INCREMENT + noise
```

- `wear_rate_base` differs by machine type (`src/data_generation/domain.py`) — e.g. hydraulic
  presses wear faster under load than conveyor systems.
- `age_multiplier = 1 + age_years × 0.025` — older machines degrade faster per unit of load.
- Sensor readings are generated as `base + load_effect×(load/100) + wear_effect×wear +
  ambient_effect + noise`, with **type-specific and even sign-specific** wear effects: vibration/
  temperature/acoustic/power rise with wear; rotational speed and (for hydraulic-type machines)
  pressure *fall* with wear — mirroring real degradation signatures (a slowing motor, a leaking
  seal losing pressure).
- **Maintenance partially resets wear.** Preventive service multiplies wear by U(0.25, 0.45) —
  imperfect, not a full reset (real PM programs don't restore equipment to as-new condition).
  A post-failure repair resets much further (U(0.03, 0.09)), except 10% of repairs are flagged
  `INCOMPLETE_REPAIR` and reset less (U(0.20, 0.32)) — modeling the real phenomenon of repeat
  failures shortly after a repair.
- **Failure hazard** is a logistic function of wear, plus a small wear-independent term:

  ```
  hazard = BASE_HAZARD_DAILY + HAZARD_SCALE_DAILY / (1 + exp(-STEEPNESS × (wear - THRESHOLD)))
  ```

  The base term (0.0006/day) represents genuinely unpredictable failures (operator error, a bad
  part, an external shock) that even a perfect maintenance program can't eliminate — this is
  also why no model in this project achieves near-perfect recall, which is realistic.

## Calibration (this was iterative, not guessed)

The constants above were **not** picked from intuition. I ran a fast Monte Carlo proxy of the
per-machine hazard process (300 machines × 730 days, pure NumPy, a few seconds per run) and swept
parameters until three things held simultaneously on the *actual full simulation*:

1. Fleet-wide failure count lands in a realistic band (target: ~1,000-1,500 over 2 years / 300
   machines ≈ one failure per machine every ~6-7 months) — **achieved: 1,092.**
2. Total maintenance volume clears 20,000 events (mostly preventive/inspection, not failure-driven)
   — **achieved: 20,651.**
3. Failures are **predominantly wear-driven, not random** — verified directly on the generated
   data (not the proxy): for bearing/vibration-related failure types, mean vibration in the 3 days
   before failure vs. the machine's own baseline 3 weeks earlier **increases 64% of the time**
   (`mean_delta = +0.53 mm/s`), and mean temperature vs. a 90-day trailing baseline increases 57%
   of the time. See the actual check in `src/data_generation/generate_data.py`'s development
   history / re-runnable in a Python shell against `fact_sensor_readings.parquet` +
   `fact_failures.parquet`.

The first calibration attempt produced only 2 failures fleet-wide (preventive maintenance was
resetting wear faster than it could accumulate). The second attempt hit the failure-count target
but the failures turned out to be dominated by the random base-hazard term (only 41% of bearing
failures showed rising vibration beforehand — barely better than a coin flip). Both problems and
the fixes are left in the module docstrings and constants comments in `src/data_generation/engine.py`
rather than only in this doc, since that's where someone extending the simulator will actually
look.

## What this means for the ML results downstream

Because a real (if noisy) fraction of failures are wear-independent by design, **no model in this
project should ever, or does, achieve near-perfect recall or PR-AUC** on the failure classifier —
see `docs/model_card.md`. A suspiciously perfect model on this dataset would indicate a leakage
bug, not skill. This is a deliberate design property, not an accident, and it's the reason the
RUL regressor's honest negative result (`docs/model_card.md`) is expected rather than alarming.

## Volumes (reference run, seed=42)

| Table | Target (brief) | Actual |
|---|---|---|
| Sensor readings | 500,000+ | 876,224 |
| Machine operating records | 100,000+ | 219,300 |
| Maintenance events | 20,000+ | 20,651 |
| Work orders | 10,000+ | 11,781 |
| Production records | 5,000+ | 112,455 |
| Failure events | ~1,000+ | 1,092 |
| Machines | 300+ | 300 |
| Plants | multiple | 4 |

Regenerate with a different seed or scale via `.env` (`RANDOM_SEED`, `N_MACHINES`,
`SIM_START_DATE`/`SIM_END_DATE`, `SENSOR_INTERVAL_HOURS`) and re-run
`python -m src.data_generation.generate_data`.
