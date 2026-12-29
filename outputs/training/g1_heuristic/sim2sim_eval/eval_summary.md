# AirTime-RL · MuJoCo evaluation

Run g1_heuristic · 124 s · 500 Hz physics and PD · 50 Hz policy

Each column covers the final 8 s of a 12 s plateau. Means weight all nine speeds equally for mechanics and the five MoCap speeds equally for coordination.
Human curves weight all 12 subjects equally. Each 100-point cycle starts at ipsilateral touchdown. Contact transitions require 40 ms on the new side of 5 N.

CoT uses integrated forward speed. Peak GRF is the largest single-foot vertical force in the window. MoS uses both feet at touchdown and the reset pose CoM height of 0.7128 m.

| Metric | 3.0 km/h | 3.5 km/h | 4.0 km/h | 4.5 km/h | 5.0 km/h | 5.5 km/h | 6.0 km/h | 6.5 km/h | 7.0 km/h | Mean |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vx_rmse_mps | 0.0489975 | 0.0474853 | 0.0520626 | 0.0555162 | 0.0510426 | 0.0567192 | 0.0632634 | 0.0681584 | 0.0816305 | 0.0583195 |
| cot_pos | 0.176924 | 0.1893 | 0.204978 | 0.218242 | 0.231898 | 0.24456 | 0.259548 | 0.269988 | 0.284127 | 0.231063 |
| power_pos_w | 46.2891 | 58.3381 | 72.2102 | 86.5755 | 103.126 | 119.39 | 137.818 | 155.299 | 174.794 | 105.982 |
| power_pos_w_per_kg | 1.38835 | 1.74973 | 2.1658 | 2.59666 | 3.09305 | 3.58087 | 4.13358 | 4.65789 | 5.2426 | 3.17873 |
| torque_rms_nm | 8.10844 | 8.60399 | 9.17318 | 9.69359 | 10.2477 | 10.753 | 11.2968 | 11.7695 | 12.2412 | 10.2097 |
| peak_grf_bw | 3.00633 | 3.16505 | 3.31085 | 3.40985 | 3.56136 | 3.57254 | 3.61106 | 3.50369 | 3.47667 | 3.40193 |
| peak_grf_n | 983.301 | 1035.21 | 1082.9 | 1115.28 | 1164.84 | 1168.5 | 1181.09 | 1145.98 | 1137.14 | 1112.69 |
| energy_recovery_pct | 16.0976 | 15.7752 | 16.0671 | 16.1024 | 16.3255 | 15.8709 | 13.5527 | 12.1447 | 9.93751 | 14.6526 |
| mos_ml_mean_norm | 0.142827 | 0.146946 | 0.14899 | 0.148926 | 0.150705 | 0.150764 | 0.150424 | 0.151568 | 0.152255 | 0.149267 |
| mos_ml_p05_norm | 0.139221 | 0.142967 | 0.146426 | 0.14691 | 0.145849 | 0.147873 | 0.147563 | 0.147599 | 0.14824 | 0.14585 |
| hip_knee_chamfer_deg | 13.6691 | — | 14.4649 | — | 15.0662 | — | 10.4758 | — | 11.862 | 13.1076 |
| hip_knee_ssd | 4.3253 | — | 4.1994 | — | 4.02871 | — | 6.48766 | — | 6.11045 | 5.0303 |
| crp_rmse_deg | 19.8644 | — | 18.5057 | — | 19.5001 | — | 40.3711 | — | 46.4012 | 28.9285 |
| pcl_plane_angle_deg | 3.37807 | — | 1.88451 | — | 4.32387 | — | 18.8668 | — | 20.9658 | 9.88381 |
| ankle_rmse_deg | 15.178 | — | 15.3453 | — | 14.4998 | — | 11.5158 | — | 11.5708 | 13.6219 |
