# SD-EPHS-RL · MuJoCo evaluation

Run g1_sdephs_w05_sgm005 · 124 s · 500 Hz physics and PD · 50 Hz policy

Each column covers the final 8 s of a 12 s plateau. Means weight all nine speeds equally for mechanics and the five MoCap speeds equally for coordination.
Human curves weight all 12 subjects equally. Each 100-point cycle starts at ipsilateral touchdown. Contact transitions require 40 ms on the new side of 5 N.

CoT uses integrated forward speed. Peak GRF is the largest single-foot vertical force in the window. MoS uses both feet at touchdown and the reset pose CoM height of 0.7128 m.

| Metric | 3.0 km/h | 3.5 km/h | 4.0 km/h | 4.5 km/h | 5.0 km/h | 5.5 km/h | 6.0 km/h | 6.5 km/h | 7.0 km/h | Mean |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vx_rmse_mps | 0.0302797 | 0.0450033 | 0.0676569 | 0.10832 | 0.141444 | 0.0814008 | 0.100477 | 0.113663 | 0.144432 | 0.0925195 |
| cot_pos | 0.26046 | 0.270435 | 0.284645 | 0.26932 | 0.265417 | 0.271801 | 0.27883 | 0.286689 | 0.287221 | 0.27498 |
| power_pos_w | 70.9108 | 83.6342 | 98.4572 | 101.161 | 108.991 | 129.378 | 143.495 | 159.228 | 169.576 | 118.314 |
| power_pos_w_per_kg | 2.12683 | 2.50844 | 2.95302 | 3.03411 | 3.26895 | 3.88043 | 4.30384 | 4.77571 | 5.08608 | 3.5486 |
| torque_rms_nm | 8.47399 | 9.3831 | 10.1721 | 10.3491 | 10.5056 | 11.57 | 12.0943 | 12.6064 | 12.7424 | 10.8774 |
| peak_grf_bw | 1.85171 | 1.9455 | 2.1568 | 2.38203 | 2.37015 | 2.24877 | 2.43822 | 2.48936 | 2.70414 | 2.28741 |
| peak_grf_n | 605.65 | 636.326 | 705.438 | 779.105 | 775.22 | 735.521 | 797.483 | 814.213 | 884.46 | 748.157 |
| energy_recovery_pct | 6.66301 | 6.47144 | 5.6228 | 7.31462 | 21.195 | 21.0214 | 22.9865 | 23.0025 | 21.8832 | 15.1289 |
| mos_ml_mean_norm | 0.185588 | 0.188095 | 0.189613 | 0.186266 | 0.183495 | 0.191305 | 0.190299 | 0.191491 | 0.188603 | 0.188306 |
| mos_ml_p05_norm | 0.184399 | 0.185738 | 0.188108 | 0.182549 | 0.180019 | 0.184972 | 0.184771 | 0.186863 | 0.184353 | 0.184641 |
| hip_knee_chamfer_deg | 2.13237 | — | 2.27743 | — | 7.21465 | — | 2.60463 | — | 2.30022 | 3.30586 |
| hip_knee_ssd | 6.58966 | — | 6.15661 | — | 5.1196 | — | 5.17483 | — | 4.11852 | 5.43185 |
| crp_rmse_deg | 16.885 | — | 15.6577 | — | 27.7998 | — | 39.0643 | — | 37.2557 | 27.3325 |
| pcl_plane_angle_deg | 9.20901 | — | 7.59232 | — | 3.2657 | — | 17.5901 | — | 17.8361 | 11.0986 |
| ankle_rmse_deg | 6.24016 | — | 5.6079 | — | 5.93714 | — | 10.4976 | — | 9.30964 | 7.51848 |
