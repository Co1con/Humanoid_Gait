# Training summary

- Run directory `E:\Fudan\BSRL\Humanoid_Gait\outputs\training\g1_sdephs_w05_sgm005`
- Total iterations 10,000
- Training duration 3.63 h
- Mean FPS 150,683.8

## Curriculum milestones

| Forward velocity (m/s) | First iteration |
| ---: | ---: |
| 1.2 | 865 |
| 1.45 | 871 |
| 2.0 | 884 |

## Diagnostics over the last 5% of iterations

- Episodes reached the time limit at a mean rate of 99.83%.
- Mean planar velocity error was 0.2114 m/s and yaw error was 0.6816 rad/s.
- The mean weighted tracking reward gap (planar minus yaw) was +0.4393.
- The largest mean penalties were `action_rate` (-0.5757), `joint_vel` (-0.2138), `joint_deviation_arms` (-0.1706).
- Policy standard deviation changed from 0.4547 to 0.455 within the window (spread 0.00168).

## Statistics over the last 5% of iterations

Raw samples from iteration 9,500 onward, using population standard deviations.

| Scalar | Mean ± std | Final |
| :--- | ---: | ---: |
| `Curriculum/forward_velocity` | 2 ± 0 | 2 |
| `Episode_Termination/bad_orientation` | 0.0017074 ± 0.0005758 | 0.0029704 |
| `Episode_Termination/base_height` | 2.0345e-05 ± 4.521e-05 | 0 |
| `Episode_Termination/time_out` | 0.99828 ± 0.0005775 | 0.99703 |
| `Loss/entropy` | 16.158 ± 0.12 | 16.313 |
| `Loss/learning_rate` | 0.00022807 ± 4.939e-05 | 0.00025629 |
| `Loss/surrogate` | -0.0029617 ± 0.0004502 | -0.0029221 |
| `Loss/symmetry` | 0.0001414 ± 1.766e-05 | 0.00014934 |
| `Loss/value` | 0.023888 ± 0.003201 | 0.027429 |
| `Metrics/base_velocity/error_vel_xy` | 0.21142 ± 0.002556 | 0.20924 |
| `Metrics/base_velocity/error_vel_yaw` | 0.68159 ± 0.005369 | 0.67789 |
| `Metrics/success_rate` | 0 ± 0 | 0 |
| `Perf/collection_time` | 0.99494 ± 0.01484 | 1.012 |
| `Perf/learning_time` | 0.30783 ± 0.001924 | 0.30803 |
| `Perf/total_fps` | 1.5094e+05 ± 1749 | 1.4894e+05 |
| `Policy/mean_std` | 0.45219 ± 0.001681 | 0.45496 |
| `Train/mean_episode_length` | 999.35 ± 1.773 | 992.91 |
| `Train/mean_reward` | 54.799 ± 0.7509 | 55.244 |
| `Episode_Reward/action_rate` | -0.57568 ± 0.00369 | -0.57271 |
| `Episode_Reward/alive` | 0.14989 ± 0.0002308 | 0.1496 |
| `Episode_Reward/base_angular_velocity` | -0.078684 ± 0.001457 | -0.076056 |
| `Episode_Reward/base_height` | -0.00097949 ± 3.911e-05 | -0.00093434 |
| `Episode_Reward/base_linear_velocity` | -0.032206 ± 0.0007079 | -0.031639 |
| `Episode_Reward/dof_pos_limits` | -0.01128 ± 0.0006129 | -0.010297 |
| `Episode_Reward/energy` | -0.0072626 ± 0.0001238 | -0.0071729 |
| `Episode_Reward/feet_clearance` | 0.96013 ± 0.001715 | 0.95879 |
| `Episode_Reward/feet_slide` | -0.040055 ± 0.001553 | -0.039008 |
| `Episode_Reward/flat_orientation_l2` | -0.017572 ± 0.0005857 | -0.017463 |
| `Episode_Reward/joint_acc` | -0.16695 ± 0.001032 | -0.16605 |
| `Episode_Reward/joint_deviation_arms` | -0.17057 ± 0.001005 | -0.17079 |
| `Episode_Reward/joint_deviation_legs` | -0.13181 ± 0.001461 | -0.13193 |
| `Episode_Reward/joint_deviation_waists` | -0.064938 ± 0.001667 | -0.061593 |
| `Episode_Reward/joint_vel` | -0.21378 ± 0.002025 | -0.21129 |
| `Episode_Reward/planner_tracking` | 1.6728 ± 0.02465 | 1.6784 |
| `Episode_Reward/shoulder_hip_coordination` | 0.26103 ± 0.003814 | 0.26185 |
| `Episode_Reward/track_ang_vel_z` | 0.38425 ± 0.00261 | 0.38536 |
| `Episode_Reward/track_lin_vel_xy` | 0.82354 ± 0.003084 | 0.82364 |
| `Episode_Reward/undesired_contacts` | -6.4847e-07 ± 3.778e-06 | 0 |
