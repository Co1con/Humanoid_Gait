# G1 model comparison

Mechanics average nine speeds from 3 to 7 km/h in 0.5 km/h steps. Coordination averages the five integer speeds with Human data.

| Metric | AirTime-RL | Clock-RL | SD-EPHS-RL |
|:---|---:|---:|---:|
| Run | g1_heuristic | g1_dwl | g1_sdephs_w05_sgm005 |
| iterations | 10000 | 10000 | 10000 |
| duration_h | 2.82 | 2.84278 | 3.62556 |
| mean_fps | 193814 | 192198 | 150684 |
| first_2mps_iter | 2010 | 888 | 884 |
| sustained_90pct_reward_iter | 4537 | 2024 | 2210 |
| tail_mean_reward | 29.1902 | 52.5555 | 54.7989 |
| vx_rmse_mps | 0.0583195 | 0.0882551 | 0.0925195 |
| cot_pos | 0.231063 | 0.282082 | 0.27498 |
| power_pos_w | 105.982 | 124.079 | 118.314 |
| power_pos_w_per_kg | 3.17873 | 3.72151 | 3.5486 |
| torque_rms_nm | 10.2097 | 11.4817 | 10.8774 |
| peak_grf_bw | 3.40193 | 3.20457 | 2.28741 |
| peak_grf_n | 1112.69 | 1048.14 | 748.157 |
| energy_recovery_pct | 14.6526 | 3.82491 | 15.1289 |
| mos_ml_mean_norm | 0.149267 | 0.149187 | 0.188306 |
| mos_ml_p05_norm | 0.14585 | 0.145395 | 0.184641 |
| hip_knee_chamfer_deg | 13.1076 | 15.0975 | 3.30586 |
| hip_knee_ssd | 5.0303 | 8.91221 | 5.43185 |
| crp_rmse_deg | 28.9285 | 47.1416 | 27.3325 |
| pcl_plane_angle_deg | 9.88381 | 23.3803 | 11.0986 |
| ankle_rmse_deg | 13.6219 | 24.0122 | 7.51848 |
