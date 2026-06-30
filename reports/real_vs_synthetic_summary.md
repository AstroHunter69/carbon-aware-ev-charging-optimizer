# Real vs Synthetic Experiment Summary

## Recommended Project Framing

Use the real ACN-Data experiment as the main evidence, and use the synthetic experiment as a controlled demonstration of the full optimization pipeline.

The synthetic dataset is useful because it verifies the workflow end to end: supervised demand prediction, uncertainty calibration, online ML-MPC scheduling, and comparison against operational baselines. The real ACN dataset is more important because it tests whether the same pipeline survives real user behavior.

## Controlled Synthetic Run

- Dataset: synthetic ACN-style workplace sessions
- Sessions: 1,200
- Energy prediction test R2: 0.51
- Parking-duration prediction test R2: 0.44
- Charging-duration prediction test R2: 0.65
- ML-MPC peak reduction: 37.5%
- ML-MPC total carbon reduction: 7.2%
- ML-MPC total cost reduction: 7.1%
- ML-MPC sessions fully served: 86.0%

## Real ACN-Data Run

- Dataset: Caltech ACN-Data
- Date range: 2019-01-01 to 2019-03-01
- Sessions: 1,916
- Energy prediction test R2: 0.65
- Parking-duration prediction test R2: 0.26
- Charging-duration prediction test R2: 0.21
- ML-MPC peak reduction: 51.3%
- ML-MPC total carbon reduction: 10.8%
- ML-MPC total cost reduction: 15.6%
- ML-MPC sessions fully served: 79.7%

## Baseline Comparison on Real ACN-Data

The richer ML model beats a train-only historical-average baseline on the temporal test split.

| Target | Historical Baseline MAE | ML MAE | Historical Baseline R2 | ML R2 |
|---|---:|---:|---:|---:|
| Energy demand | 6.96 kWh | 3.43 kWh | 0.02 | 0.65 |
| Parking duration | 217.00 min | 141.39 min | -0.04 | 0.26 |
| Charging duration | 120.50 min | 97.79 min | -0.00 | 0.21 |

## Interpretation

The real-data result is now credible on prediction, especially for energy demand. The remaining weakness is controller calibration: current conformal margins are conservative enough to shift load and reduce cost/emissions, but they reduce the percentage of fully served sessions. The next research step should tune service-quality constraints and uncertainty buffers rather than replacing the prediction model immediately.
