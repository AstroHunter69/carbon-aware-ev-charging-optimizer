# Phase 3 Completion Summary

## Objective

Move the project from a technical prototype toward a publication/portfolio-ready case study by adding transparent public grid-emissions accounting and clearer final reporting.

## Phase 3 Data Source

Phase 3 uses the EPA eGRID2019 summary workbook:

- eGRID subregion: CAMX
- Region: WECC California
- Total output CO2 rate: 453.209 lb/MWh
- Converted factor: 205.6 gCO2/kWh
- Local file: `data/raw/egrid2019_summary_tables.xlsx`

This is an annual attributional emissions factor. It is suitable for transparent total-emissions accounting, but it is not an hourly marginal emissions signal.

## Final Phase 3 Operating Point

Command pattern:

```bash
PYTHONPATH=src python -m ev_charging_optimizer.cli \
  --sessions data/raw/acn_caltech_2019_q1.csv \
  --egrid-summary data/raw/egrid2019_summary_tables.xlsx \
  --egrid-subregion CAMX \
  --egrid-metric CO2 \
  --energy-safety-margin-kwh 20 \
  --departure-safety-margin-min 0 \
  --deadline-weight 25 \
  --service-guard \
  --output-dir reports/acn_phase3_egrid_camx_service_guard
```

## Results

- Sessions: 1,916 real ACN Caltech sessions
- Energy prediction test R2: 0.65
- ML model energy MAE: 3.43 kWh
- Historical baseline energy MAE: 6.96 kWh
- ML-MPC sessions fully served: 96.9%
- ML-MPC peak reduction: 51.3%
- ML-MPC total emissions reduction: 2.0%
- ML-MPC total cost reduction: 4.6%
- ML-MPC mean unmet energy: 0.197 kWh/session

## Scientific Interpretation

The final Phase 3 result is credible for real-data prediction, driver-service reliability, peak reduction, and total-emissions accounting under an annual public carbon factor.

It should not be presented as proof of hourly marginal carbon shifting. Because the eGRID factor is constant over time, carbon-intensity reduction is zero by construction. The emissions reduction comes from the total delivered-energy difference after service-aware scheduling, not from moving charging into lower-carbon hours.

## Phase 3 Status

Phase 3 is complete for a portfolio/research-prototype milestone:

- real ACN data
- public EPA carbon factor
- service-reliable ML-MPC controller
- historical baseline comparison
- clear caveat about annual versus hourly emissions
- generated reports and documentation

The next research phase should add true hourly marginal emissions and real market price data.
