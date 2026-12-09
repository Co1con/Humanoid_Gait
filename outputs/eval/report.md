# P1 Retargeting Evaluation Report (M1 vs M2 vs M3)

## 1. Data Integrity Audit
- Evaluated CSV files: `429` (missing: `0`, excluded corrupted: `3`)
- Excluded corrupted source trials: `S03_V04_D10.csv`
- `finite_ok` failures: `0`
- `monotonic_time_ok` failures: `0`
- `unit_quat_ok` failures: `0`
- `frame_match_ok` failures: `0`

### Worst Top-5 Trials by Key Metric

**Stance skating (m/s)**
| Method | Top-5 Worst Trials |
| :--- | :--- |
| M1 | `S04_V08_D00.csv` (0.480), `S04_V07_D00.csv` (0.371), `S03_V08_D00.csv` (0.371), `S06_V08_D00.csv` (0.360), `S11_V08_D00.csv` (0.345) |
| M2 | `S04_V08_D00.csv` (0.148), `S04_V07_D00.csv` (0.142), `S04_V06_D00.csv` (0.129), `S06_V06_D00.csv` (0.112), `S06_V07_D00.csv` (0.102) |
| M3 | `S04_V08_D00.csv` (0.287), `S06_V07_D00.csv` (0.241), `S06_V08_D00.csv` (0.229), `S04_V06_D00.csv` (0.225), `S04_V07_D00.csv` (0.220) |

**Peak penetration (mm)**
| Method | Top-5 Worst Trials |
| :--- | :--- |
| M1 | `S04_V05_D00.csv` (31.564), `S04_V05_D05.csv` (30.320), `S11_V05_D10.csv` (30.147), `S06_V05_D05.csv` (28.729), `S04_V04_D05.csv` (27.630) |
| M2 | `S11_V06_D00.csv` (12.665), `S11_V08_D00.csv` (6.480), `S06_V08_D00.csv` (5.618), `S04_V08_D00.csv` (4.725), `S11_V05_D10.csv` (4.463) |
| M3 | `S10_V04_D05.csv` (0.000), `S11_V03_D10.csv` (0.000), `S04_V05_D10.csv` (0.000), `S04_V05_D05.csv` (0.000), `S06_V03_D10.csv` (0.000) |

**Joint acc RMS (rad/s²)**
| Method | Top-5 Worst Trials |
| :--- | :--- |
| M1 | `S06_V08_D00.csv` (96.139), `S09_V08_D00.csv` (89.604), `S12_V07_D00.csv` (86.860), `S11_V08_D00.csv` (86.424), `S06_V07_D00.csv` (84.145) |
| M2 | `S06_V07_D00.csv` (240.706), `S06_V08_D00.csv` (230.546), `S01_V05_D00.csv` (223.025), `S06_V06_D00.csv` (217.965), `S01_V05_D10.csv` (216.647) |
| M3 | `S05_V08_D00.csv` (56.242), `S09_V08_D00.csv` (55.662), `S06_V08_D00.csv` (55.019), `S11_V08_D00.csv` (54.686), `S03_V08_D00.csv` (54.564) |

**Keypoint MPJPE (mm)**
| Method | Top-5 Worst Trials |
| :--- | :--- |
| M1 | `S03_V03_D10.csv` (22.387), `S01_V08_D00.csv` (22.254), `S01_V07_D00.csv` (21.322), `S01_V06_D00.csv` (21.104), `S01_V05_D10.csv` (19.735) |
| M2 | `S01_V08_D00.csv` (19.228), `S01_V05_D05.csv` (18.971), `S01_V05_D10.csv` (18.661), `S01_V05_D00.csv` (18.524), `S01_V07_D00.csv` (18.349) |
| M3 | `S01_V08_D00.csv` (19.537), `S01_V07_D00.csv` (18.241), `S01_V05_D05.csv` (18.123), `S01_V06_D00.csv` (18.050), `S03_V03_D10.csv` (17.863) |

## 2. Quantitative Comparison by Condition Group (`mean ± std`)

### Walk Flat (0%)
| Metric | M1 | M2 | M3 |
| :--- | :---: | :---: | :---: |
| Keypoint MPJPE (mm) | 9.969 ± 2.731 | 13.047 ± 2.036 | 9.711 ± 3.185 |
| Link direction err (deg) | 2.556 ± 0.928 | 3.730 ± 0.513 | 2.681 ± 0.890 |
| Foot orientation err (deg) | 1.813 ± 0.804 | 3.198 ± 0.613 | 2.462 ± 0.701 |
| Stance skating (m/s) | 0.188 ± 0.054 | 0.053 ± 0.011 | 0.130 ± 0.037 |
| Mean penetration (mm) | 1.633 ± 0.966 | 0.012 ± 0.011 | 0.000 ± 0.000 |
| Peak penetration (mm) | 16.159 ± 5.792 | 1.268 ± 0.715 | 0.000 ± 0.000 |
| Contact consistency F1 | 0.770 ± 0.012 | 0.771 ± 0.015 | 0.769 ± 0.014 |
| Self-collision (%) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| CoM to stance foot (m) | 0.179 ± 0.016 | 0.156 ± 0.014 | 0.177 ± 0.016 |
| Joint pos limit hits (%) | 0.802 ± 1.947 | 0.854 ± 1.981 | 0.797 ± 1.975 |
| Joint vel limit hits (%) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Joint acc RMS (rad/s²) | 43.654 ± 10.368 | 128.779 ± 28.810 | 30.010 ± 7.605 |
| Joint jerk RMS (rad/s³) | 2642.175 ± 790.372 | 24929.437 ± 5525.448 | 1183.986 ± 377.438 |
| Joint jerk peak (rad/s³) | 72178.849 ± 77240.196 | 428306.851 ± 120516.504 | 19921.578 ± 6726.547 |
| ROM hip_pitch (deg) | 42.749 ± 4.284 | 41.841 ± 4.552 | 42.404 ± 4.126 |
| ROM knee (deg) | 62.481 ± 3.911 | 62.434 ± 4.221 | 62.525 ± 4.370 |
| ROM ankle_pitch (deg) | 31.126 ± 4.360 | 29.735 ± 4.936 | 27.317 ± 4.211 |

### Walk Incline (5-10%)
| Metric | M1 | M2 | M3 |
| :--- | :---: | :---: | :---: |
| Keypoint MPJPE (mm) | 11.255 ± 3.349 | 13.358 ± 2.295 | 10.571 ± 3.174 |
| Link direction err (deg) | 2.724 ± 0.881 | 3.694 ± 0.587 | 2.803 ± 0.878 |
| Foot orientation err (deg) | 2.081 ± 1.032 | 3.445 ± 0.785 | 2.703 ± 0.962 |
| Stance skating (m/s) | 0.183 ± 0.048 | 0.054 ± 0.012 | 0.136 ± 0.037 |
| Mean penetration (mm) | 1.798 ± 1.038 | 0.011 ± 0.014 | 0.000 ± 0.000 |
| Peak penetration (mm) | 17.108 ± 6.159 | 1.282 ± 0.758 | 0.000 ± 0.000 |
| Contact consistency F1 | 0.769 ± 0.012 | 0.771 ± 0.012 | 0.771 ± 0.015 |
| Self-collision (%) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| CoM to stance foot (m) | 0.180 ± 0.015 | 0.160 ± 0.013 | 0.177 ± 0.015 |
| Joint pos limit hits (%) | 0.492 ± 1.146 | 0.525 ± 1.183 | 0.475 ± 1.187 |
| Joint vel limit hits (%) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Joint acc RMS (rad/s²) | 41.080 ± 10.051 | 137.539 ± 31.261 | 28.673 ± 7.040 |
| Joint jerk RMS (rad/s³) | 2515.690 ± 793.112 | 27017.203 ± 6191.104 | 1137.152 ± 370.272 |
| Joint jerk peak (rad/s³) | 72774.146 ± 90201.186 | 435535.274 ± 133868.579 | 18243.674 ± 5509.256 |
| ROM hip_pitch (deg) | 51.207 ± 6.270 | 50.275 ± 6.456 | 50.507 ± 6.086 |
| ROM knee (deg) | 58.649 ± 3.235 | 58.811 ± 4.030 | 58.856 ± 3.961 |
| ROM ankle_pitch (deg) | 34.645 ± 5.333 | 34.556 ± 5.345 | 30.864 ± 4.847 |

### Run (6-8 km/h)
| Metric | M1 | M2 | M3 |
| :--- | :---: | :---: | :---: |
| Keypoint MPJPE (mm) | 11.580 ± 3.772 | 12.825 ± 2.687 | 11.931 ± 3.097 |
| Link direction err (deg) | 2.924 ± 0.919 | 3.895 ± 0.476 | 3.133 ± 0.819 |
| Foot orientation err (deg) | 3.740 ± 1.517 | 4.378 ± 1.447 | 4.417 ± 1.407 |
| Stance skating (m/s) | 0.298 ± 0.051 | 0.076 ± 0.025 | 0.158 ± 0.042 |
| Mean penetration (mm) | 1.093 ± 0.777 | 0.012 ± 0.015 | 0.000 ± 0.000 |
| Peak penetration (mm) | 16.762 ± 5.140 | 2.066 ± 2.276 | 0.000 ± 0.000 |
| Contact consistency F1 | 0.674 ± 0.043 | 0.678 ± 0.043 | 0.669 ± 0.041 |
| Self-collision (%) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| CoM to stance foot (m) | 0.179 ± 0.014 | 0.156 ± 0.012 | 0.177 ± 0.014 |
| Joint pos limit hits (%) | 0.440 ± 0.738 | 0.384 ± 0.535 | 0.252 ± 0.408 |
| Joint vel limit hits (%) | 0.000 ± 0.000 | 0.002 ± 0.009 | 0.000 ± 0.000 |
| Joint acc RMS (rad/s²) | 76.323 ± 8.006 | 163.502 ± 28.522 | 49.600 ± 3.995 |
| Joint jerk RMS (rad/s³) | 4463.846 ± 1214.465 | 30080.340 ± 6387.569 | 1610.936 ± 230.044 |
| Joint jerk peak (rad/s³) | 162939.852 ± 250729.384 | 656727.229 ± 191383.150 | 25479.973 ± 9795.192 |
| ROM hip_pitch (deg) | 39.614 ± 5.304 | 40.279 ± 5.520 | 40.321 ± 5.177 |
| ROM knee (deg) | 64.892 ± 7.124 | 62.643 ± 7.191 | 59.083 ± 7.097 |
| ROM ankle_pitch (deg) | 45.825 ± 5.085 | 43.202 ± 5.181 | 38.822 ± 5.212 |

### Overall
| Metric | M1 | M2 | M3 |
| :--- | :---: | :---: | :---: |
| Keypoint MPJPE (mm) | 11.013 ± 3.356 | 13.146 ± 2.334 | 10.697 ± 3.236 |
| Link direction err (deg) | 2.732 ± 0.906 | 3.754 ± 0.546 | 2.855 ± 0.877 |
| Foot orientation err (deg) | 2.431 ± 1.358 | 3.618 ± 1.058 | 3.074 ± 1.299 |
| Stance skating (m/s) | 0.213 ± 0.070 | 0.060 ± 0.019 | 0.140 ± 0.040 |
| Mean penetration (mm) | 1.579 ± 0.997 | 0.011 ± 0.013 | 0.000 ± 0.000 |
| Peak penetration (mm) | 16.782 ± 5.800 | 1.476 ± 1.343 | 0.000 ± 0.000 |
| Contact consistency F1 | 0.745 ± 0.048 | 0.748 ± 0.047 | 0.745 ± 0.050 |
| Self-collision (%) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| CoM to stance foot (m) | 0.180 ± 0.015 | 0.158 ± 0.013 | 0.177 ± 0.015 |
| Joint pos limit hits (%) | 0.557 ± 1.318 | 0.572 ± 1.326 | 0.500 ± 1.318 |
| Joint vel limit hits (%) | 0.000 ± 0.000 | 0.001 ± 0.004 | 0.000 ± 0.000 |
| Joint acc RMS (rad/s²) | 50.600 ± 17.815 | 141.870 ± 32.532 | 34.278 ± 11.066 |
| Joint jerk RMS (rad/s³) | 3037.977 ± 1232.533 | 27262.751 ± 6316.625 | 1268.217 ± 394.851 |
| Joint jerk peak (rad/s³) | 95323.340 ± 150084.698 | 489400.219 ± 175889.580 | 20487.809 ± 7660.329 |
| ROM hip_pitch (deg) | 46.159 ± 7.576 | 45.635 ± 7.407 | 45.903 ± 7.118 |
| ROM knee (deg) | 61.185 ± 5.344 | 60.688 ± 5.352 | 59.837 ± 5.226 |
| ROM ankle_pitch (deg) | 36.574 ± 7.494 | 35.519 ± 7.114 | 31.975 ± 6.376 |

## 3. Cross-Subject Consistency (Lower = Better Morphology Normalization)
| Condition Group | M1 | M2 | M3 |
| :--- | :---: | :---: | :---: |
| Walk Flat (0%) | 4.42° | 4.46° | 4.38° |
| Walk Incline (5-10%) | 4.71° | 4.78° | 4.68° |
| Run (6-8 km/h) | 5.00° | 5.08° | 4.96° |
| Overall | 4.71° | 4.77° | 4.67° |
