# MuJoCo sim-to-sim evaluation

**fallen=False** · Duration 33.00 s · 50 Hz

Samples are timestamped at the end of each control step. Velocity metrics use the deployer's filtered signals (0.25 s time constant). Contact requires more than 5 N per foot.

Metrics cover the final 3.5 s of each 5 s plateau and the final 2 s of Decel. Contact percentages use complete gait cycles from the first left-foot touchdown up to but excluding the last, or the full steady window if it contains fewer than two left-foot touchdowns. Joint RMSE pools all four angles. Mean r averages defined joint correlations. A dash indicates an unavailable result.

| Plateau | vx RMSE (m/s) | vx MAE (m/s) | wz RMS (rad/s) | Joint RMSE (°) | Mean r | Left duty (%) | Right duty (%) | Double support (%) | Flight (%) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Walk 0.8 | 0.012 | 0.010 | 0.014 | 4.00 | 0.976 | 66.3 | 66.3 | 32.6 | 0.0 |
| Walk 1.2 | 0.070 | 0.069 | 0.033 | 4.20 | 0.976 | 62.3 | 61.5 | 23.8 | 0.0 |
| Trans 1.35 | 0.085 | 0.085 | 0.021 | 4.00 | 0.973 | 59.3 | 58.7 | 18.0 | 0.0 |
| Run 1.8 | 0.104 | 0.104 | 0.021 | 4.51 | 0.969 | 53.1 | 53.1 | 6.2 | 0.0 |
| Decel 0.6 | 0.034 | 0.033 | 0.017 | 4.37 | 0.973 | 70.0 | 70.0 | 40.0 | 0.0 |
