# G1 model comparison

Mechanics average 13 speeds from 3 to 9 km/h in 0.5 km/h steps. Coordination averages the 6 integer speeds from 3 to 8 km/h with Human data.

| Metric | AirTime-RL | Clock-RL | SD-EPHS-RL |
|:---|---:|---:|---:|
| Run | g1_heuristic | g1_dwl | g1_sdephs |
| iterations | 5000 | 5000 | 5000 |
| duration_h | 1.42778 | 1.41444 | 1.83306 |
| mean_fps | 191395 | 193236 | 149037 |
| first_2p5mps_iter | 3024 | 1289 | 1444 |
| sustained_90pct_reward_iter | 3848 | 1948 | 2388 |
| tail_mean_reward | 22.9297 | 47.8461 | 49.5806 |
| vx_rmse_mps | 0.0859599 | 0.0769002 | 0.113872 |
| cot_pos | 0.270817 | 0.279696 | 0.266839 |
| power_pos_w | 149.481 | 152.548 | 140.17 |
| power_pos_w_per_kg | 4.48337 | 4.57536 | 4.20412 |
| torque_rms_nm | 11.2001 | 12.1265 | 11.84 |
| peak_grf_bw | 3.09542 | 3.00566 | 2.67767 |
| peak_grf_n | 1012.44 | 983.082 | 875.802 |
| energy_recovery_pct | 18.5543 | 6.92169 | 15.3316 |
| mos_ml_mean_norm | 0.155682 | 0.158775 | 0.175573 |
| mos_ml_p05_norm | 0.152321 | 0.151887 | 0.171978 |
| hip_knee_chamfer_deg | 14.2875 | 12.9028 | 2.69064 |
| hip_knee_ssd | 5.52468 | 8.09262 | 5.12017 |
| crp_rmse_deg | 35.1014 | 45.0233 | 28.1879 |
| pcl_plane_angle_deg | 13.0022 | 22.4089 | 8.5871 |
| ankle_rmse_deg | 13.2407 | 21.231 | 8.10217 |
