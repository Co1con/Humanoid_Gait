# MuJoCo sim-to-sim evaluation

**fallen=False** · Duration 33.00 s · 50 Hz

Samples are timestamped at the end of each control step. Velocity metrics use the deployer's filtered signals (0.25 s time constant). Contact requires more than 5 N per foot.

Metrics cover the final 3.5 s of each 5 s plateau and the final 2 s of Decel. Contact percentages use complete gait cycles from the first left-foot touchdown up to but excluding the last, or the full steady window if it contains fewer than two left-foot touchdowns. Joint RMSE pools all four angles. Mean r averages defined joint correlations. A dash indicates an unavailable result.

| Plateau | vx RMSE (m/s) | vx MAE (m/s) | wz RMS (rad/s) | Joint RMSE (°) | Mean r | Left duty (%) | Right duty (%) | Double support (%) | Flight (%) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Walk 0.8 | 0.029 | 0.026 | 0.013 | 29.39 | -0.257 | 53.1 | 53.1 | 6.2 | 0.0 |
| Walk 1.2 | 0.009 | 0.008 | 0.022 | 26.83 | 0.408 | 51.8 | 50.9 | 4.4 | 1.8 |
| Trans 1.35 | 0.028 | 0.026 | 0.025 | 32.31 | -0.735 | 50.5 | 51.4 | 2.7 | 0.9 |
| Run 1.8 | 0.048 | 0.047 | 0.033 | 22.88 | 0.345 | 50.0 | 49.3 | 0.0 | 0.7 |
| Decel 0.6 | 0.033 | 0.030 | 0.011 | 28.60 | -0.437 | 53.2 | 53.2 | 6.4 | 0.0 |
