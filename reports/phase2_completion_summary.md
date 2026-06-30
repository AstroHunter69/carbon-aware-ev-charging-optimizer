# Phase 2 Completion Summary

## Objective

Improve real ACN-Data controller service reliability while keeping peak-demand, cost, and emissions reductions.

## Phase 1 Starting Point

Real ACN-Data, Caltech, 2019-01-01 to 2019-03-01:

- Sessions: 1,916
- Energy prediction test R2: 0.65
- ML-MPC peak reduction: 51.3%
- ML-MPC total carbon reduction: 10.8%
- ML-MPC total cost reduction: 15.6%
- ML-MPC sessions fully served: 79.7%

The Phase 1 prediction model was credible, but the controller was too aggressive and missed too many driver energy requests.

## Phase 2 Controller Changes

- Added direct optimizer weight controls in the CLI.
- Added deadline-urgency cost inside the LP objective.
- Added an optional service guard in online ML-MPC.
- The service guard reserves current-slot capacity for sessions close to becoming infeasible under their predicted deadlines.
- Added controller calibration support for energy-margin scales, departure-margin scales, and deadline-urgency weights.

## Completed Phase 2 Operating Point

Command pattern:

```bash
PYTHONPATH=src python -m ev_charging_optimizer.cli \
  --sessions data/raw/acn_caltech_2019_q1.csv \
  --energy-safety-margin-kwh 20 \
  --departure-safety-margin-min 0 \
  --deadline-weight 25 \
  --service-guard \
  --output-dir reports/acn_phase2_service_guard_energy20
```

Results:

- ML-MPC sessions fully served: 96.9%
- ML-MPC mean unmet energy: 0.197 kWh/session
- ML-MPC deadline violation rate: 3.1%
- ML-MPC peak reduction: 51.3%
- ML-MPC total carbon reduction: 1.7%
- ML-MPC total cost reduction: 4.6%

## Interpretation

Phase 2 is complete because the controller now reaches the service-reliability target on the real ACN test period while preserving a large peak-demand reduction and modest cost/emissions benefits.

This is a more deployment-relevant result than the Phase 1 aggressive controller. The trade-off is clear: serving drivers reliably reduces some of the carbon and cost savings, but it makes the smart-charging controller operationally credible.
