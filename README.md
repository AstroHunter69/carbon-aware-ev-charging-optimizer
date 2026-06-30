# Carbon-Aware EV Charging Optimizer

This project predicts EV charging session demand and uses those predictions inside an optimisation controller to schedule charging in a way that lowers peak load, cost, and carbon emissions while still meeting driver needs before departure.

It is designed around the ACN-Data / Caltech Adaptive Charging Network schema used in smart charging research:

- `connectionTime`
- `disconnectTime`
- `doneChargingTime`
- `kWhDelivered`
- `stationID`
- `spaceID`

The repository runs out of the box with a realistic synthetic ACN-style dataset, and the same pipeline can ingest exported ACN session JSON/CSV.

## What It Builds

1. Session-level ML models:
   - predict delivered energy in kWh
   - predict parking duration
   - predict charging completion time
   - use plug-in-time features plus train-only historical station, space, user, and hour/day aggregates

2. Station/day demand forecasting:
   - aggregate predicted session energy by time window

3. Flexibility estimation:
   - estimate available charging time
   - estimate minimum required charging time
   - compute slack and deadline-risk indicators

4. Smart charging optimizer:
   - uses predicted demand and departure deadlines
   - respects charger power limits and site capacity
   - solves a linear-programming MPC-style control problem
   - includes an optional service guard for deadline-risk sessions
   - shifts flexible energy into low-carbon, low-price, low-load periods

5. Evaluation:
   - compares uncontrolled, FCFS, earliest-deadline-first, equal-share, oracle LP, and ML-MPC
   - benchmarks ML against a train-only historical-average predictor
   - reports delivered energy, unmet energy, peak kW, cost, and kgCO2
   - calibrates uncertainty-aware energy and departure buffers on the validation period
   - creates diagnostic plots
   - can use EPA eGRID annual carbon factors for transparent public emissions accounting

## Quick Start

```bash
cd outputs/carbon-aware-ev-charging-optimizer
PYTHONPATH=src /Users/emanuel/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 -m ev_charging_optimizer.cli --demo
```

By default, the ML-MPC controller uses validation-calibrated conformal guardrails: it adds a one-sided energy under-prediction buffer and advances predicted departure deadlines using a one-sided dwell-time over-prediction buffer. This avoids calibrating safety margins on the final test period and makes the controller more conservative about driver service.

Outputs are written to:

```text
reports/
```

Important generated files:

- `reports/metrics.csv`
- `reports/prediction_report.csv`
- `reports/model_benchmark.csv`
- `reports/uncertainty_report.csv`
- `reports/flexibility_report.csv`
- `reports/results_report.md`
- `reports/schedules/*.csv`
- `reports/figures/load_profiles.png`
- `reports/figures/energy_prediction.png`

Current controlled demo headline, using synthetic ACN-style sessions, a temporal train/validation/test split, an online receding-horizon ML-MPC simulation, and a 50 kW site limit:

- ML-MPC served `86.0%` of sessions.
- Peak demand fell by `37.5%` versus uncontrolled charging.
- Total charging emissions fell by `7.2%`.
- Average carbon intensity fell by `5.0%`.
- Total energy cost fell by `7.1%`.

Real ACN-Data headline, using cached Caltech sessions from `2019-01-01` to `2019-03-01`:

- The richer ML model achieved test `R2 = 0.65` for energy demand, compared with `R2 = 0.02` for the historical baseline.
- Phase 1 ML-MPC reduced peak demand by `51.3%`, total emissions by `10.8%`, and total cost by `15.6%`, but fully served only `79.7%` of sessions.
- Phase 2 service-guard ML-MPC fully served `96.9%` of sessions while still reducing peak demand by `51.3%`, total emissions by `1.7%`, and total cost by `4.6%`.
- Phase 3 uses the EPA eGRID2019 CAMX carbon factor (`205.6 gCO2/kWh`) for public-source emissions accounting. With the same service-guard controller, ML-MPC fully served `96.9%`, reduced peak demand by `51.3%`, reduced total emissions by `2.0%`, and reduced total cost by `4.6%`.

The oracle LP remains a non-deployable upper bound because it is allowed to use true future energy and departure information. ML-MPC only sees connected vehicles during each control step and applies one receding-horizon action at a time.

## Use Real ACN Data

Option A: place a CSV or JSON export in `data/raw/` and run:

```bash
python -m ev_charging_optimizer.cli --sessions data/raw/acn_sessions.csv
```

Expected columns can be ACN-style names (`connectionTime`, `disconnectTime`, `doneChargingTime`, `kWhDelivered`) or the normalized names used internally (`arrival_time`, `departure_time`, `done_charging_time`, `energy_kwh`).

Option B: fetch real sessions directly from ACN-Data. First install the optional ACN client and set your API token:

```bash
python -m pip install ".[acn]"
export ACN_API_TOKEN="your_acn_data_token"
```

Then run the pipeline for a real ACN site and date range:

```bash
PYTHONPATH=src python -m ev_charging_optimizer.cli \
  --acn-site caltech \
  --acn-start 2019-01-01 \
  --acn-end 2019-03-01 \
  --save-sessions data/raw/acn_caltech_2019_q1.csv
```

Common ACN site identifiers include `caltech`, `jpl`, and `office001`. The downloaded sessions are normalized into the same schema as the synthetic demo, so the ML, flexibility, baselines, and online ML-MPC evaluation path remain unchanged.

## Use Real Carbon and Price Signals

The demo includes a reproducible synthetic carbon/price profile, but the optimizer can also consume external grid data:

```bash
PYTHONPATH=src python -m ev_charging_optimizer.cli \
  --sessions data/raw/acn_sessions.csv \
  --carbon-price-profile data/raw/grid_signal.csv
```

The signal file can be CSV, JSON, or JSONL. It should include a timestamp, carbon intensity, and electricity price. Common aliases are accepted, including `datetime`, `carbon_intensity`, `co2_g_per_kwh`, `price`, `lmp`, and `lmp_usd_per_mwh`.

The project can also use EPA eGRID annual-average carbon factors:

```bash
PYTHONPATH=src python -m ev_charging_optimizer.cli \
  --sessions data/raw/acn_caltech_2019_q1.csv \
  --egrid-summary data/raw/egrid2019_summary_tables.xlsx \
  --egrid-subregion CAMX \
  --energy-safety-margin-kwh 20 \
  --departure-safety-margin-min 0 \
  --deadline-weight 25 \
  --service-guard
```

Important: eGRID is an annual average attributional factor, not an hourly marginal emissions signal. It is useful for transparent total-emissions accounting, but not for proving hour-by-hour carbon-aware shifting.

## Uncertainty-Aware Prediction

The default controller safety layer is conformal:

```bash
PYTHONPATH=src python -m ev_charging_optimizer.cli \
  --demo \
  --uncertainty-method conformal \
  --uncertainty-quantile 0.9
```

For comparison with the earlier version, the validation-MAE guardrail can still be used:

```bash
PYTHONPATH=src python -m ev_charging_optimizer.cli --demo --uncertainty-method mae
```

## Project Layout

```text
src/ev_charging_optimizer/
  cli.py          command-line demo and report generation
  data.py         ACN-style loading, normalization, synthetic data, carbon/price profiles
  features.py     plug-in-time and historical feature engineering
  models.py       supervised prediction and historical baseline benchmark
  optimizer.py    LP/MPC optimiser and dispatch baselines
  reporting.py    generated methodology/results report
  scheduler.py    legacy greedy carbon-aware charging scheduler
  evaluation.py   metrics and plots
tests/
paper.md          methodology and findings
```

## Tests

The project includes pytest-compatible tests plus a tiny fallback runner for environments where pytest is unavailable:

```bash
/Users/emanuel/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 tests/run_tests.py
```

## Research Context

ACN-Data and ACN-Sim were introduced for real-world EV charging research by Lee et al. (2020). ACN-Sim provides a simulator for charging-control algorithms, while ACN-Data provides real charging sessions from Caltech and related deployments. This project keeps the first version lightweight and reproducible, while leaving clear integration points for ACN-Sim, live carbon-intensity APIs, and reinforcement learning.

Research question:

> How much can real-world EV charging emissions and peak demand be reduced when session-level ML predictions are combined with carbon-aware model predictive control?

Good next extensions:

- plug in ACN-Sim as the environment for controller comparison
- replace synthetic carbon with WattTime, Electricity Maps, or grid operator data
- replace annual eGRID carbon with hourly marginal emissions when API access is available
- tune uncertainty calibration to improve real-data service quality
- train richer quantile models for departure and energy uncertainty
- train federated site-level models to avoid pooling raw session logs
