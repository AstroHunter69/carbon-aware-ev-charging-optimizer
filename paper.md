# Carbon-Aware EV Charging Optimiser Using Charging-Session Prediction and MPC

## Abstract

This project studies whether session-level machine learning can improve EV charging control. The system predicts each vehicle's final energy demand, likely dwell time, charging duration, and flexibility window, then feeds those predictions into a carbon-aware optimisation controller. The controller schedules charging power to reduce peak demand, electricity cost, and CO2 emissions while preserving driver service quality.

## Research Question

How much can EV charging emissions and peak demand be reduced when session-level ML predictions are combined with carbon-aware model predictive control?

## Data

The pipeline is designed for ACN-Data-style charging sessions from the Caltech Adaptive Charging Network. The expected core fields are:

- `connectionTime`
- `disconnectTime`
- `doneChargingTime`
- `kWhDelivered`
- `sessionID`
- `siteID`
- `stationID`
- `spaceID`
- `userID`, if available

The current repository runs without private credentials by generating realistic synthetic workplace sessions with the same structure. Real ACN exports can be loaded from CSV or JSON, and the command-line interface can fetch ACN-Data directly when the optional `acnportal` package and an ACN API token are available.

Carbon intensity and electricity price are represented as a time-indexed forecast layer. The pipeline can use its reproducible synthetic profile, ingest external CSV/JSON grid signals with timestamp, carbon intensity, and electricity price columns, or build an EPA eGRID annual-average carbon profile. For the Caltech ACN case study, Phase 3 uses the EPA eGRID2019 CAMX subregion factor for WECC California: 453.209 lbCO2/MWh, equivalent to 205.6 gCO2/kWh. This is an annual attributional factor, not an hourly marginal emissions signal.

## Prediction Tasks

The supervised model predicts:

1. Final session energy, `kWhDelivered`.
2. Parking duration, `disconnectTime - connectionTime`.
3. Charging duration, `doneChargingTime - connectionTime`.

Features available at plug-in include arrival hour, day of week, month, weekend flag, station identity, space identity, user identity where available, and charger power. The richer real-data model also uses train-only historical aggregates: station/session counts, station mean energy, station mean dwell time, space-level averages, user-level averages, and hour-of-week demand profiles. These features are fitted on the training period only and then applied to validation/test sessions, so future target values from the evaluation periods are not used.

The default model is a multi-output histogram gradient boosting regressor. The evaluation reports MAE and R2 for each target.

## Prediction Baseline

The project includes a historical-average baseline trained only on the training period. It predicts each session from station-level averages, user-level averages where available, hour/day averages, and finally global means. This baseline is important because real charging data often has strong repeated-user and repeated-location structure; an ML model is only useful if it beats this simple operational benchmark.

## Uncertainty Calibration

The controller uses validation-calibrated uncertainty buffers before scheduling the test period. The default method is one-sided conformal calibration:

```text
energy_buffer = Q_alpha(max(actual_energy - predicted_energy, 0))
departure_buffer = -Q_alpha(max(predicted_parking_duration - actual_parking_duration, 0))
```

The energy buffer protects against under-predicted demand. The negative departure buffer protects against over-predicted dwell time by advancing the optimisation deadline. The default quantile is 0.90, and the legacy validation-MAE buffer remains available as an ablation.

## Flexibility Estimation

For each EV, the controller estimates:

```text
flexibility = available parking time - predicted energy / max charger power
```

The generated `flexibility_report.csv` includes available hours, minimum charging hours, slack hours, minimum average power, and a deadline-risk flag.

## Optimisation Controller

The main controller is an LP-based MPC-style optimiser. At each control horizon it chooses per-session, per-time-step energy delivery.

Decision variable:

```text
e[i,t] = energy delivered to vehicle i in time slot t
```

Objective:

```text
min carbon_weight * carbon_cost
  + price_weight * energy_price
  + peak_weight * peak_load
  + unmet_weight * unmet_energy
```

Constraints:

- no charging before arrival
- no charging after predicted departure
- per-session charging cannot exceed charger power
- total site charging power cannot exceed site capacity
- unmet energy is allowed but strongly penalised

The current ML-MPC simulation is implemented as a receding-horizon controller. At each 15-minute step, the optimiser sees only vehicles that are already connected, solves over a forward carbon/price horizon, applies the first control action, then rebuilds the optimisation problem at the next time step. Actual departures are used only by the simulator to decide whether a vehicle is still physically present.

## Baselines

The project compares:

- Uncontrolled charging: charge immediately at max power.
- First-come, first-served: allocate site capacity by arrival order.
- Earliest-deadline-first: prioritise vehicles leaving soonest.
- Equal share: split capacity across active vehicles.
- Oracle LP: optimiser with true energy and departure time.
- ML-MPC: optimiser using predicted energy and departure time.

The oracle is not deployable, but it provides a useful upper bound.

## Metrics

User service:

- percentage of sessions fully served
- mean unmet kWh
- deadline violation rate

Grid impact:

- peak kW
- peak reduction
- load factor

Cost:

- total energy cost
- average cost per delivered kWh

Emissions:

- total kgCO2
- average kgCO2 per delivered kWh
- carbon-intensity reduction

## Current Demo Findings

The latest synthetic ACN-style demo uses a temporal train/validation/test split, a 50 kW site capacity, validation-calibrated uncertainty margins, and an online receding-horizon ML-MPC controller. Compared with uncontrolled charging, online ML-MPC:

- reduced peak demand by 37.5%
- reduced total charging emissions by 7.2%
- reduced average carbon intensity by 5.0%
- reduced total energy cost by 7.1%
- fully served 86.0% of sessions

## Real ACN-Data Findings

The real-data experiment uses 1,916 Caltech ACN sessions from 2019-01-01 to 2019-03-01. The richer feature model substantially improves prediction quality compared with the earlier simple plug-in-time feature set:

- energy demand test R2 improved from -0.15 to 0.65
- parking-duration test R2 improved from -0.03 to 0.26
- charging-duration test R2 improved from 0.04 to 0.21

The model also beats the train-only historical baseline on the temporal test split:

- energy MAE: 3.43 kWh for ML versus 6.96 kWh for the historical baseline
- parking-duration MAE: 141.39 min for ML versus 217.00 min for the historical baseline
- charging-duration MAE: 97.79 min for ML versus 120.50 min for the historical baseline

With the Phase 1 controller calibration, ML-MPC reduced peak demand by 51.3%, total emissions by 10.8%, and total cost by 15.6%, but fully served only 79.7% of sessions. This indicated that the prediction model was credible, while the control policy needed stronger service-quality calibration.

The Phase 2 controller adds a service guard that reserves current-slot capacity for sessions close to becoming infeasible under their predicted deadlines. With a 20 kWh planning buffer, no artificial departure advancement, deadline urgency weight of 25, and the service guard enabled, ML-MPC fully serves 96.9% of sessions while still reducing peak demand by 51.3%, total emissions by 1.7%, and total cost by 4.6% under the synthetic time-varying carbon/price profile. This is a more deployment-relevant operating point: the environmental gains are smaller than the aggressive Phase 1 controller, but driver service quality is substantially improved.

Phase 3 repeats the service-guard operating point using the public EPA eGRID2019 CAMX annual carbon factor. Under this transparent emissions-accounting assumption, ML-MPC fully serves 96.9% of sessions, reduces peak demand by 51.3%, reduces total emissions by 2.0%, and reduces total cost by 4.6%. Because eGRID is constant over time, carbon-intensity reduction is zero by construction; the total-emissions reduction comes from reduced delivered energy relative to uncontrolled charging, not from verified hour-by-hour carbon shifting. Hourly marginal-emissions conclusions require WattTime, Electricity Maps, processed CAISO fuel-mix data, or another time-resolved emissions source.

The exact values may change if the random seed, site capacity, or data source changes. The important result is the evaluation structure: online ML-MPC is compared against operational baselines and a non-deployable oracle optimiser across service, peak, cost, and emissions metrics.

## Next Research Extensions

1. Replace annual eGRID carbon with hourly marginal-emissions data.
2. Add real CAISO price data through a robust OASIS node/date pipeline.
3. Add ACN `/ts` time-series fields for early-session prediction.
4. Compare conformal safety margins with direct quantile-regression models.
5. Sweep service-reliability targets to build a Pareto frontier.
6. Wrap the optimiser in ACN-Sim to test realistic infrastructure constraints.
