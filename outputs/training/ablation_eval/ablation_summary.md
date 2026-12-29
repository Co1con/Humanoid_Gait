# Steady-state MuJoCo ablation

Each row covers the final 12 s of a 16 s plateau. Means weight all five speeds equally.
Human LOSO compares each subject's mean cycle with the mean of the other 11 subjects.

## Human resemblance

| km/h | Method | Hip–knee RMSE (°) | Chamfer RMSE (°) | Ankle RMSE (°) |
|---:|:---|---:|---:|---:|
| 3 | Heuristic | 20.25 | 13.70 | 15.24 |
| 3 | SD-EPHS | 10.84 | 2.16 | 6.20 |
| 3 | Human LOSO | 4.88 | 4.10 | 4.03 |
| 4 | Heuristic | 20.59 | 14.47 | 15.38 |
| 4 | SD-EPHS | 10.71 | 2.28 | 5.58 |
| 4 | Human LOSO | 4.44 | 3.75 | 4.08 |
| 5 | Heuristic | 20.67 | 15.06 | 14.48 |
| 5 | SD-EPHS | 11.71 | 7.22 | 5.94 |
| 5 | Human LOSO | 4.77 | 3.90 | 3.81 |
| 6 | Heuristic | 14.81 | 10.47 | 11.52 |
| 6 | SD-EPHS | 8.16 | 2.64 | 10.43 |
| 6 | Human LOSO | 6.11 | 4.63 | 6.38 |
| 7 | Heuristic | 15.66 | 11.84 | 11.54 |
| 7 | SD-EPHS | 6.98 | 2.34 | 9.26 |
| 7 | Human LOSO | 5.75 | 4.79 | 6.17 |
| Mean | Heuristic | 18.40 | 13.11 | 13.63 |
| Mean | SD-EPHS | 9.68 | 3.33 | 7.48 |
| Mean | Human LOSO | 5.19 | 4.23 | 4.89 |

## Biomechanics and energy

| km/h | Method | Duty (%) | Flight (%) | Peak (BW) | Peak (N) | CoT+ | P+ (W) | P+ (W/kg) | Torque RMS (Nm) | Speed RMSE (m/s) |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | Heuristic | 52.08 | 0.00 | 2.82 | 921.9 | 0.176 | 46.3 | 1.39 | 8.09 | 0.046 |
| 3 | SD-EPHS | 65.98 | 0.00 | 1.78 | 583.5 | 0.259 | 70.6 | 2.12 | 8.51 | 0.031 |
| 4 | Heuristic | 51.30 | 0.00 | 3.13 | 1022.3 | 0.203 | 71.9 | 2.16 | 9.15 | 0.048 |
| 4 | SD-EPHS | 63.13 | 0.00 | 2.09 | 684.6 | 0.283 | 98.0 | 2.94 | 10.17 | 0.067 |
| 5 | Heuristic | 50.49 | 0.24 | 3.25 | 1064.0 | 0.231 | 103.0 | 3.09 | 10.26 | 0.050 |
| 5 | SD-EPHS | 58.62 | 0.00 | 2.25 | 735.7 | 0.265 | 108.8 | 3.26 | 10.52 | 0.142 |
| 6 | Heuristic | 49.49 | 1.35 | 3.35 | 1095.8 | 0.258 | 137.5 | 4.12 | 11.28 | 0.058 |
| 6 | SD-EPHS | 54.28 | 0.00 | 2.21 | 721.3 | 0.278 | 142.7 | 4.28 | 12.10 | 0.103 |
| 7 | Heuristic | 48.78 | 2.42 | 3.20 | 1048.0 | 0.282 | 174.2 | 5.22 | 12.23 | 0.077 |
| 7 | SD-EPHS | 51.21 | 0.00 | 2.52 | 823.7 | 0.288 | 169.9 | 5.10 | 12.75 | 0.144 |
| Mean | Heuristic | 50.43 | 0.80 | 3.15 | 1030.4 | 0.230 | 106.6 | 3.20 | 10.20 | 0.056 |
| Mean | SD-EPHS | 58.64 | 0.00 | 2.17 | 709.8 | 0.274 | 118.0 | 3.54 | 10.81 | 0.097 |
