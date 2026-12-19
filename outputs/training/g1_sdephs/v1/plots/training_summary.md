# Training summary

- Run directory `E:\Fudan\BSRL\Humanoid_Gait\outputs\training\g1_sdephs\v1`
- Total iterations 10,000
- Training duration 3.75 h
- Mean FPS 145,761.3

## Curriculum milestones

| Forward velocity (m/s) | First iteration |
| ---: | ---: |
| 1.2 | 1155 |
| 1.45 | 1494 |
| 2.0 | 1513 |

## Diagnostics over the last 5% of iterations

- Episodes reached the time limit at a mean rate of 99.97%.
- Mean planar velocity error was 0.191 m/s and yaw error was 0.4747 rad/s.
- The mean weighted tracking reward gap (planar minus yaw) was +0.3391.
- The largest mean penalties were `action_rate` (-0.4094), `joint_vel` (-0.1444), `joint_deviation_arms` (-0.1352).
- Policy standard deviation changed from 0.3687 to 0.3689 within the window (spread 0.00146).

## Statistics over the last 5% of iterations

Raw samples from iteration 9,500 onward, using population standard deviations.

| Scalar | Mean ± std | Final |
| :--- | ---: | ---: |
| `Curriculum/forward_velocity` | 2 ± 0 | 2 |
| `Episode_Termination/bad_orientation` | 0.00034847 ± 0.0002644 | 0.00048828 |
| `Episode_Termination/base_height` | 0 ± 0 | 0 |
| `Episode_Termination/time_out` | 0.99965 ± 0.0002644 | 0.99951 |
| `Loss/entropy` | 9.8077 ± 0.1251 | 9.8975 |
| `Loss/learning_rate` | 0.00036526 ± 8.055e-05 | 0.00026012 |
| `Loss/surrogate` | -0.0037186 ± 0.0005651 | -0.0040508 |
| `Loss/symmetry` | 7.2868e-05 ± 1.205e-05 | 8.1709e-05 |
| `Loss/value` | 0.012104 ± 0.001484 | 0.011007 |
| `Metrics/base_velocity/error_vel_xy` | 0.191 ± 0.003007 | 0.18858 |
| `Metrics/base_velocity/error_vel_yaw` | 0.47474 ± 0.003857 | 0.48014 |
| `Metrics/success_rate` | 0 ± 0 | 0 |
| `Perf/collection_time` | 1.0193 ± 0.01125 | 1.0048 |
| `Perf/learning_time` | 0.31934 ± 0.0013 | 0.318 |
| `Perf/total_fps` | 1.4688e+05 ± 1245 | 1.4862e+05 |
| `Policy/mean_std` | 0.36769 ± 0.001465 | 0.36885 |
| `Train/mean_episode_length` | 999.83 ± 1.051 | 1000 |
| `Train/mean_reward` | 52.608 ± 0.4955 | 53.017 |
| `Episode_Reward/action_rate` | -0.4094 ± 0.002863 | -0.4141 |
| `Episode_Reward/alive` | 0.14998 ± 0.0001092 | 0.15 |
| `Episode_Reward/base_angular_velocity` | -0.054652 ± 0.0008713 | -0.054991 |
| `Episode_Reward/base_height` | -0.0012177 ± 7.588e-05 | -0.0013142 |
| `Episode_Reward/base_linear_velocity` | -0.023394 ± 0.0008491 | -0.0237 |
| `Episode_Reward/dof_pos_limits` | -0.0027115 ± 0.0002061 | -0.0022648 |
| `Episode_Reward/energy` | -0.0053299 ± 0.000116 | -0.0054245 |
| `Episode_Reward/feet_clearance` | 0.96751 ± 0.0008421 | 0.96808 |
| `Episode_Reward/feet_slide` | -0.044068 ± 0.001968 | -0.043779 |
| `Episode_Reward/flat_orientation_l2` | -0.011387 ± 0.000354 | -0.011488 |
| `Episode_Reward/joint_acc` | -0.11464 ± 0.0009433 | -0.11509 |
| `Episode_Reward/joint_deviation_arms` | -0.13518 ± 0.001457 | -0.1331 |
| `Episode_Reward/joint_deviation_legs` | -0.10245 ± 0.001827 | -0.10321 |
| `Episode_Reward/joint_deviation_waists` | -0.046395 ± 0.001574 | -0.045753 |
| `Episode_Reward/joint_vel` | -0.14443 ± 0.001703 | -0.14481 |
| `Episode_Reward/planner_tracking` | 0.97659 ± 0.01462 | 0.96643 |
| `Episode_Reward/shoulder_hip_coordination` | 0.26845 ± 0.003912 | 0.26526 |
| `Episode_Reward/track_ang_vel_z` | 0.51194 ± 0.003052 | 0.50764 |
| `Episode_Reward/track_lin_vel_xy` | 0.85106 ± 0.003333 | 0.85393 |
| `Episode_Reward/undesired_contacts` | -4.5536e-07 ± 4.945e-06 | 0 |
