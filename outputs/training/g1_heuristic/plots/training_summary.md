# Training summary

- Run directory `E:\Fudan\BSRL\Humanoid_Gait\outputs\training\g1_heuristic`
- Total iterations 5,000
- Training duration 1.43 h
- Mean FPS 191,395.3

## Curriculum milestones

| Forward velocity (m/s) | First iteration |
| ---: | ---: |
| 1.4 | 2849 |
| 1.7 | 2850 |
| 2.5 | 3024 |

## Diagnostics over the last 5% of iterations

- Episodes reached the time limit at a mean rate of 99.41%.
- Mean planar velocity error was 0.1875 m/s and yaw error was 0.3446 rad/s.
- The mean weighted tracking reward gap (planar minus yaw) was +0.2241.
- The largest mean penalties were `action_rate` (-0.2843), `joint_vel` (-0.1347), `joint_deviation_arms` (-0.1165).
- Policy standard deviation changed from 0.293 to 0.2907 within the window (spread 0.000925).

## Statistics over the last 5% of iterations

Raw samples from iteration 4,750 onward, using population standard deviations.

| Scalar | Mean ± std | Final |
| :--- | ---: | ---: |
| `Curriculum/forward_velocity` | 2.5 ± 0 | 2.5 |
| `Episode_Termination/bad_orientation` | 0.0058693 ± 0.001003 | 0.0047862 |
| `Episode_Termination/base_height` | 0 ± 0 | 0 |
| `Episode_Termination/time_out` | 0.99413 ± 0.001003 | 0.99521 |
| `Loss/entropy` | 2.2805 ± 0.09285 | 2.1448 |
| `Loss/learning_rate` | 0.00016856 ± 4.667e-05 | 0.00017086 |
| `Loss/surrogate` | 0.00057383 ± 0.0008807 | -0.0010665 |
| `Loss/symmetry` | 7.9552e-05 ± 9.399e-06 | 8.237e-05 |
| `Loss/value` | 0.0060948 ± 0.0005662 | 0.0056567 |
| `Metrics/base_velocity/error_vel_xy` | 0.1875 ± 0.003749 | 0.18583 |
| `Metrics/base_velocity/error_vel_yaw` | 0.34464 ± 0.002605 | 0.33996 |
| `Metrics/success_rate` | 0.99612 ± 0.004847 | 1 |
| `Perf/collection_time` | 0.67941 ± 0.004835 | 0.67967 |
| `Perf/learning_time` | 0.31611 ± 0.001306 | 0.31607 |
| `Perf/total_fps` | 1.975e+05 ± 1065 | 1.9745e+05 |
| `Policy/mean_std` | 0.29205 ± 0.0009255 | 0.29071 |
| `Train/mean_episode_length` | 997.39 ± 3.773 | 993.4 |
| `Train/mean_reward` | 22.93 ± 0.2959 | 23.176 |
| `Episode_Reward/action_rate` | -0.28433 ± 0.00216 | -0.28193 |
| `Episode_Reward/alive` | 0.1496 ± 0.0004461 | 0.1496 |
| `Episode_Reward/base_angular_velocity` | -0.039933 ± 0.0005662 | -0.039706 |
| `Episode_Reward/base_height` | -0.012406 ± 0.0009576 | -0.015205 |
| `Episode_Reward/base_linear_velocity` | -0.025916 ± 0.001009 | -0.024805 |
| `Episode_Reward/dof_pos_limits` | -0.0024384 ± 0.0001496 | -0.0024681 |
| `Episode_Reward/energy` | -0.0057928 ± 0.0001722 | -0.0059778 |
| `Episode_Reward/feet_air_time` | 0.10079 ± 0.001921 | 0.10476 |
| `Episode_Reward/feet_slide` | -0.037523 ± 0.001701 | -0.038267 |
| `Episode_Reward/flat_orientation_l2` | -0.012258 ± 0.0003612 | -0.012137 |
| `Episode_Reward/joint_acc` | -0.078774 ± 0.0006027 | -0.078619 |
| `Episode_Reward/joint_deviation_arms` | -0.11651 ± 0.001129 | -0.11859 |
| `Episode_Reward/joint_deviation_legs` | -0.083761 ± 0.0007821 | -0.083161 |
| `Episode_Reward/joint_deviation_waists` | -0.037644 ± 0.0004693 | -0.039586 |
| `Episode_Reward/joint_vel` | -0.13468 ± 0.002545 | -0.1364 |
| `Episode_Reward/shoulder_hip_coordination` | 0.27232 ± 0.003841 | 0.27788 |
| `Episode_Reward/track_ang_vel_z` | 0.6353 ± 0.003383 | 0.64022 |
| `Episode_Reward/track_lin_vel_xy` | 0.85942 ± 0.003877 | 0.8592 |
| `Episode_Reward/undesired_contacts` | -4.5455e-08 ± 7.173e-07 | 0 |
