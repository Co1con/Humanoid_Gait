# Training summary

- Run directory `E:\Fudan\BSRL\Humanoid_Gait\outputs\training\g1_dwl`
- Total iterations 5,000
- Training duration 1.41 h
- Mean FPS 193,235.7

## Curriculum milestones

| Forward velocity (m/s) | First iteration |
| ---: | ---: |
| 1.4 | 1143 |
| 1.7 | 1153 |
| 2.5 | 1289 |

## Diagnostics over the last 5% of iterations

- Episodes reached the time limit at a mean rate of 99.86%.
- Mean planar velocity error was 0.193 m/s and yaw error was 0.3769 rad/s.
- The mean weighted tracking reward gap (planar minus yaw) was +0.2511.
- The largest mean penalties were `action_rate` (-0.3138), `joint_vel` (-0.1408), `joint_deviation_arms` (-0.1247).
- Policy standard deviation changed from 0.3098 to 0.3058 within the window (spread 0.00185).

## Statistics over the last 5% of iterations

Raw samples from iteration 4,750 onward, using population standard deviations.

| Scalar | Mean ± std | Final |
| :--- | ---: | ---: |
| `Curriculum/forward_velocity` | 2.5 ± 0 | 2.5 |
| `Episode_Termination/bad_orientation` | 0.0013857 ± 0.0005028 | 0.001709 |
| `Episode_Termination/base_height` | 6.9031e-05 ± 8.527e-05 | 0.00019328 |
| `Episode_Termination/time_out` | 0.99856 ± 0.0005186 | 0.99822 |
| `Loss/entropy` | 4.0843 ± 0.202 | 3.8065 |
| `Loss/learning_rate` | 0.00014737 ± 3.64e-05 | 0.00011391 |
| `Loss/surrogate` | 0.0010729 ± 0.0007908 | 0.00099085 |
| `Loss/symmetry` | 0.00010137 ± 9.161e-06 | 0.00011035 |
| `Loss/value` | 0.0076488 ± 0.0006682 | 0.0081624 |
| `Metrics/base_velocity/error_vel_xy` | 0.193 ± 0.003465 | 0.19199 |
| `Metrics/base_velocity/error_vel_yaw` | 0.37689 ± 0.004222 | 0.36882 |
| `Metrics/success_rate` | 0.89406 ± 0.04483 | 0.94092 |
| `Perf/collection_time` | 0.68901 ± 0.002344 | 0.68679 |
| `Perf/learning_time` | 0.3162 ± 0.001319 | 0.32164 |
| `Perf/total_fps` | 1.9559e+05 ± 504.4 | 1.9496e+05 |
| `Policy/mean_std` | 0.30807 ± 0.001848 | 0.30577 |
| `Train/mean_episode_length` | 999.39 ± 1.722 | 1000 |
| `Train/mean_reward` | 47.846 ± 0.4162 | 48.672 |
| `Episode_Reward/action_rate` | -0.31381 ± 0.003903 | -0.31138 |
| `Episode_Reward/alive` | 0.14992 ± 0.0001995 | 0.15 |
| `Episode_Reward/base_angular_velocity` | -0.042809 ± 0.0003918 | -0.043742 |
| `Episode_Reward/base_height` | -0.014028 ± 0.0008403 | -0.015154 |
| `Episode_Reward/base_linear_velocity` | -0.027778 ± 0.0007639 | -0.02728 |
| `Episode_Reward/dof_pos_limits` | -0.0019004 ± 0.0001847 | -0.0016934 |
| `Episode_Reward/energy` | -0.0059791 ± 0.0001521 | -0.0061173 |
| `Episode_Reward/feet_slide` | -0.033007 ± 0.001493 | -0.03469 |
| `Episode_Reward/flat_orientation_l2` | -0.011095 ± 0.000371 | -0.010611 |
| `Episode_Reward/joint_acc` | -0.089427 ± 0.00115 | -0.088101 |
| `Episode_Reward/joint_deviation_arms` | -0.12469 ± 0.0007158 | -0.12508 |
| `Episode_Reward/joint_deviation_legs` | -0.096843 ± 0.001437 | -0.093417 |
| `Episode_Reward/joint_deviation_waists` | -0.041445 ± 0.0008585 | -0.043125 |
| `Episode_Reward/joint_vel` | -0.1408 ± 0.002644 | -0.14089 |
| `Episode_Reward/periodic_foot_contact` | 1.1544 ± 0.001989 | 1.1565 |
| `Episode_Reward/periodic_swing_height` | 0.30399 ± 0.003318 | 0.29818 |
| `Episode_Reward/shoulder_hip_coordination` | 0.27155 ± 0.003772 | 0.27032 |
| `Episode_Reward/track_ang_vel_z` | 0.60282 ± 0.004273 | 0.61101 |
| `Episode_Reward/track_lin_vel_xy` | 0.85395 ± 0.003484 | 0.85603 |
| `Episode_Reward/undesired_contacts` | -2.1111e-07 ± 2.676e-06 | 0 |
