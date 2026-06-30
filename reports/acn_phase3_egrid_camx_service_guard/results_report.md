# Carbon-Aware EV Charging Optimizer Results

## Run Configuration

- Dataset: local sessions file: data/raw/acn_caltech_2019_q1.csv
- Sessions after normalization: 1916
- Carbon/price signal: EPA eGRID 2019 CAMX annual CO2 carbon factor with synthetic price profile
- Site capacity limit: 50.0 kW
- Uncertainty method: conformal
- Conformal calibration quantile: 0.90
- Energy safety margin: 20.00 kWh
- Departure safety margin: 0.0 min

## Prediction Performance

| Target | Validation MAE | Validation R2 | Test MAE | Test R2 |
|---|---:|---:|---:|---:|
| energy_kwh | 3.368 | 0.661 | 3.433 | 0.649 |
| parking_duration_min | 130.214 | 0.252 | 141.391 | 0.264 |
| charging_duration_min | 91.350 | 0.254 | 97.787 | 0.211 |

## Baseline Comparison

| Model | Split | Target | MAE | R2 |
|---|---|---|---:|---:|
| historical_baseline | test | charging_duration_min | 120.496 | -0.003 |
| ml_model | test | charging_duration_min | 97.787 | 0.211 |
| historical_baseline | test | energy_kwh | 6.961 | 0.019 |
| ml_model | test | energy_kwh | 3.433 | 0.649 |
| historical_baseline | test | parking_duration_min | 217.001 | -0.038 |
| ml_model | test | parking_duration_min | 141.391 | 0.264 |
| historical_baseline | validation | charging_duration_min | 111.730 | 0.075 |
| ml_model | validation | charging_duration_min | 91.350 | 0.254 |
| historical_baseline | validation | energy_kwh | 6.470 | 0.045 |
| ml_model | validation | energy_kwh | 3.368 | 0.661 |
| historical_baseline | validation | parking_duration_min | 205.527 | -0.119 |
| ml_model | validation | parking_duration_min | 130.214 | 0.252 |

## Schedule Results

| Strategy | Delivered kWh | Peak kW | Carbon kg | Cost | Fully served % |
|---|---:|---:|---:|---:|---:|
| uncontrolled | 4719.08 | 102.57 | 970.11 | 986.06 | 99.8 |
| fcfs | 4674.19 | 50.00 | 960.88 | 941.91 | 93.3 |
| earliest_deadline_first | 4703.43 | 50.00 | 966.89 | 947.03 | 95.0 |
| equal_share | 4653.92 | 50.00 | 956.72 | 938.98 | 93.3 |
| oracle_lp | 4704.27 | 49.55 | 967.07 | 943.09 | 95.2 |
| ml_mpc | 4626.33 | 50.00 | 951.04 | 941.00 | 96.9 |

## ML-MPC Headline

Compared with uncontrolled charging, ML-MPC reduced peak demand by 51.3%, total emissions by 2.0%, average carbon intensity by 0.0%, and total cost by 4.6% while fully serving 96.9% of sessions.

## Interpretation

The model is supervised: it learns session energy demand and dwell time from historical charging sessions, then the optimizer uses those predictions inside an online receding-horizon controller. The controller only sees vehicles that have already arrived, applies the first optimized charging action, and re-solves at the next time step.

The uncertainty layer is calibrated only on the validation period. This keeps the test period reserved for final evaluation and makes the reported smart charging results closer to a deployable setting.

The baseline comparison is included deliberately. On real ACN-Data, simple station/user historical averages can be difficult to beat, so the benchmark helps separate a working optimization pipeline from genuinely useful demand prediction.

## Carbon Signal Note

The eGRID profile uses an annual average attributional carbon factor. It is suitable for estimating total emissions with a transparent public factor, but it is not an hourly marginal emissions signal. Therefore, carbon-intensity reduction should not be interpreted as time-shifting into cleaner hours in this run; hourly marginal analysis requires a source such as WattTime, Electricity Maps, CAISO fuel-mix processing, or another time-resolved grid-emissions dataset.
