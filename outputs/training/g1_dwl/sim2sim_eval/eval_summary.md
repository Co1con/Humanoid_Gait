# Clock-RL · MuJoCo evaluation

Run g1_dwl · 124 s · 500 Hz physics and PD · 50 Hz policy

Each column covers the final 8 s of a 12 s plateau. Means weight all nine speeds equally for mechanics and the five MoCap speeds equally for coordination.
Human curves weight all 12 subjects equally. Each 100-point cycle starts at ipsilateral touchdown. Contact transitions require 40 ms on the new side of 5 N.

CoT uses integrated forward speed. Peak GRF is the largest single-foot vertical force in the window. MoS uses both feet at touchdown and the reset pose CoM height of 0.7128 m.

| Metric | 3.0 km/h | 3.5 km/h | 4.0 km/h | 4.5 km/h | 5.0 km/h | 5.5 km/h | 6.0 km/h | 6.5 km/h | 7.0 km/h | Mean |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vx_rmse_mps | 0.0447084 | 0.0656766 | 0.0762525 | 0.0859605 | 0.0946476 | 0.0982209 | 0.104474 | 0.111871 | 0.112485 | 0.0882551 |
| cot_pos | 0.241056 | 0.252384 | 0.262921 | 0.27484 | 0.286577 | 0.295081 | 0.303245 | 0.30849 | 0.31414 | 0.282082 |
| power_pos_w | 63.5195 | 75.937 | 90.2416 | 105.997 | 122.686 | 139.412 | 156.409 | 172.463 | 190.049 | 124.079 |
| power_pos_w_per_kg | 1.90514 | 2.27758 | 2.70661 | 3.17916 | 3.67971 | 4.18138 | 4.69117 | 5.17269 | 5.70013 | 3.72151 |
| torque_rms_nm | 9.14685 | 9.80519 | 10.4685 | 11.1689 | 11.8169 | 12.3116 | 12.6539 | 12.889 | 13.0748 | 11.4817 |
| peak_grf_bw | 3.0093 | 3.11277 | 3.22236 | 3.27734 | 3.22594 | 3.26474 | 3.26308 | 3.26486 | 3.20075 | 3.20457 |
| peak_grf_n | 984.271 | 1018.11 | 1053.96 | 1071.94 | 1055.13 | 1067.82 | 1067.28 | 1067.86 | 1046.89 | 1048.14 |
| energy_recovery_pct | 0.39619 | 0.213263 | 0.492431 | 1.19583 | 3.32152 | 4.88069 | 7.16744 | 8.68496 | 8.07189 | 3.82491 |
| mos_ml_mean_norm | 0.143681 | 0.142716 | 0.143806 | 0.14604 | 0.148292 | 0.151357 | 0.154011 | 0.156275 | 0.156508 | 0.149187 |
| mos_ml_p05_norm | 0.141293 | 0.14084 | 0.140474 | 0.143383 | 0.14455 | 0.147854 | 0.14889 | 0.150834 | 0.150434 | 0.145395 |
| hip_knee_chamfer_deg | 17.5022 | — | 16.9545 | — | 16.601 | — | 11.6682 | — | 12.7617 | 15.0975 |
| hip_knee_ssd | 7.00739 | — | 8.28941 | — | 8.82761 | — | 10.8926 | — | 9.54407 | 8.91221 |
| crp_rmse_deg | 22.4935 | — | 41.7291 | — | 59.1343 | — | 56.881 | — | 55.4699 | 47.1416 |
| pcl_plane_angle_deg | 23.6484 | — | 23.1409 | — | 25.9106 | — | 26.2528 | — | 17.9489 | 23.3803 |
| ankle_rmse_deg | 19.9997 | — | 23.6058 | — | 26.1302 | — | 25.8072 | — | 24.518 | 24.0122 |
