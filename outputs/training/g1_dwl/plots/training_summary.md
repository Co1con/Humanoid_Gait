# Training summary

- Run directory `E:\Fudan\BSRL\Humanoid_Gait\outputs\training\g1_dwl`
- Total iterations 10,000
- Training duration 2.84 h
- Mean FPS 192,198.0

## Curriculum milestones

| Forward velocity (m/s) | First iteration |
| ---: | ---: |
| 1.2 | 878 |
| 1.45 | 881 |
| 2.0 | 888 |

## Diagnostics over the last 5% of iterations

- Episodes reached the time limit at a mean rate of 99.70%.
- Mean planar velocity error was 0.1645 m/s and yaw error was 0.3334 rad/s.
- The mean weighted tracking reward gap (planar minus yaw) was +0.2323.
- The largest mean penalties were `action_rate` (-0.2747), `joint_vel` (-0.1153), `joint_deviation_arms` (-0.1151).
- Policy standard deviation changed from 0.2893 to 0.294 within the window (spread 0.00244).

## Statistics over the last 5% of iterations

Raw samples from iteration 9,500 onward, using population standard deviations.

| Scalar | Mean ± std | Final |
| :--- | ---: | ---: |
| `Curriculum/forward_velocity` | 2 ± 0 | 2 |
| `Episode_Termination/bad_orientation` | 0.0030152 ± 0.0007579 | 0.0029195 |
| `Episode_Termination/base_height` | 0 ± 0 | 0 |
| `Episode_Termination/time_out` | 0.99698 ± 0.0007579 | 0.99708 |
| `Loss/entropy` | 2.1477 ± 0.2602 | 2.5577 |
| `Loss/learning_rate` | 0.00014134 ± 3.87e-05 | 0.00011561 |
| `Loss/surrogate` | 8.1314e-05 ± 0.0008087 | 3.0038e-05 |
| `Loss/symmetry` | 6.3368e-05 ± 7.143e-06 | 6.3935e-05 |
| `Loss/value` | 0.0067369 ± 0.0008077 | 0.0076874 |
| `Metrics/base_velocity/error_vel_xy` | 0.16451 ± 0.00261 | 0.16858 |
| `Metrics/base_velocity/error_vel_yaw` | 0.3334 ± 0.003225 | 0.33967 |
| `Metrics/success_rate` | 0.99903 ± 0.002414 | 1 |
| `Perf/collection_time` | 0.70866 ± 0.0092 | 0.70886 |
| `Perf/learning_time` | 0.31704 ± 0.001673 | 0.31604 |
| `Perf/total_fps` | 1.917e+05 ± 1860 | 1.9183e+05 |
| `Policy/mean_std` | 0.29031 ± 0.002435 | 0.294 |
| `Train/mean_episode_length` | 998.77 ± 2.478 | 998.04 |
| `Train/mean_reward` | 52.555 ± 0.3652 | 51.949 |
| `Episode_Reward/action_rate` | -0.27475 ± 0.002695 | -0.28024 |
| `Episode_Reward/alive` | 0.14981 ± 0.0003015 | 0.14992 |
| `Episode_Reward/base_angular_velocity` | -0.037056 ± 0.0005616 | -0.037209 |
| `Episode_Reward/base_height` | -0.013132 ± 0.0009568 | -0.013782 |
| `Episode_Reward/base_linear_velocity` | -0.020527 ± 0.0008772 | -0.021016 |
| `Episode_Reward/dof_pos_limits` | -0.0010577 ± 8.321e-05 | -0.0010753 |
| `Episode_Reward/energy` | -0.0048583 ± 0.000117 | -0.0048981 |
| `Episode_Reward/feet_slide` | -0.020527 ± 0.0009802 | -0.020166 |
| `Episode_Reward/flat_orientation_l2` | -0.0089667 ± 0.0002777 | -0.0086655 |
| `Episode_Reward/joint_acc` | -0.078819 ± 0.001093 | -0.080775 |
| `Episode_Reward/joint_deviation_arms` | -0.11512 ± 0.001433 | -0.11614 |
| `Episode_Reward/joint_deviation_legs` | -0.085241 ± 0.00136 | -0.087019 |
| `Episode_Reward/joint_deviation_waists` | -0.038059 ± 0.0006505 | -0.039538 |
| `Episode_Reward/joint_vel` | -0.11531 ± 0.001677 | -0.11607 |
| `Episode_Reward/periodic_foot_contact` | 1.1661 ± 0.002575 | 1.167 |
| `Episode_Reward/periodic_swing_height` | 0.32934 ± 0.00357 | 0.32958 |
| `Episode_Reward/shoulder_hip_coordination` | 0.26945 ± 0.004088 | 0.27095 |
| `Episode_Reward/track_ang_vel_z` | 0.64704 ± 0.003951 | 0.64057 |
| `Episode_Reward/track_lin_vel_xy` | 0.87936 ± 0.003207 | 0.87427 |
| `Episode_Reward/undesired_contacts` | -6.25e-08 ± 1.396e-06 | 0 |
