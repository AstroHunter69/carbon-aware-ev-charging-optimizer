# Carbon-Aware EV Charging Optimizer

This project builds a real-data ML and optimization pipeline for EV charging control using ACN-Data from Caltech.

The system predicts each charging session's energy demand and parking duration, then uses those predictions inside an online model predictive controller. The controller schedules charging under site-capacity limits while balancing driver service, peak demand, cost, and emissions.

## What Was Built

- Real ACN-Data ingestion through `acnportal`
- Temporal train/validation/test split
- Supervised session-level ML prediction
- Train-only historical station/user features
- Historical-average baseline comparison
- Validation-calibrated uncertainty margins
- Online LP-based ML-MPC controller
- Service guard for deadline-risk sessions
- EPA eGRID2019 California carbon-factor integration
- Generated reports, plots, schedules, and metrics

## Main Real-Data Result

Using 1,916 real Caltech ACN sessions from 2019-01-01 to 2019-03-01:

- ML energy prediction R2: 0.65
- Historical baseline energy R2: 0.02
- ML-MPC sessions fully served: 96.9%
- Peak demand reduction: 51.3%
- Total cost reduction: 4.6%
- Total emissions reduction under EPA eGRID CAMX factor: 2.0%

## Why It Matters

The project shows that EV charging optimization is not only an optimization problem. The quality of the demand prediction model and the controller's service-reliability logic matter just as much as the objective function.

The final controller is deliberately service-aware: it sacrifices some carbon/cost savings compared with the aggressive prototype, but it reaches a much more deployable service level for drivers.

## Important Caveat

The EPA eGRID factor is an annual average carbon factor, not an hourly marginal emissions signal. The project is ready for hourly emissions data, but conclusions about time-shifting into cleaner hours require WattTime, Electricity Maps, CAISO fuel-mix processing, or another time-resolved emissions dataset.
