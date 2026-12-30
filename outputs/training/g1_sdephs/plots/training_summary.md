# Training summary

- Run directory `E:\Fudan\BSRL\Humanoid_Gait\outputs\training\g1_sdephs`
- Total iterations 5,000
- Training duration 1.83 h
- Mean FPS 149,037.3

## Curriculum milestones

| Forward velocity (m/s) | First iteration |
| ---: | ---: |
| 1.4 | 960 |
| 1.7 | 964 |
| 2.5 | 1444 |

## Diagnostics over the last 5% of iterations

- Episodes reached the time limit at a mean rate of 99.71%.
- Mean planar velocity error was 0.264 m/s and yaw error was 0.7701 rad/s.
- The mean weighted tracking reward gap (planar minus yaw) was +0.4174.
- The largest mean penalties were `action_rate` (-0.6207), `joint_vel` (-0.2368), `joint_deviation_arms` (-0.1853).
- Policy standard deviation changed from 0.468 to 0.4675 within the window (spread 0.00112).

## Statistics over the last 5% of iterations

Raw samples from iteration 4,750 onward, using population standard deviations.

| Scalar | Mean ± std | Final |
| :--- | ---: | ---: |
| `Curriculum/forward_velocity` | 2.5 ± 0 | 2.5 |
| `Episode_Termination/bad_orientation` | 0.0027799 ± 0.0003812 | 0.002477 |
| `Episode_Termination/base_height` | 0.00015387 ± 0.0001033 | 0.00036621 |
| `Episode_Termination/time_out` | 0.99711 ± 0.0003524 | 0.99716 |
| `Loss/entropy` | 17.237 ± 0.07949 | 17.221 |
| `Loss/learning_rate` | 0.00022462 ± 5.062e-05 | 0.00017086 |
| `Loss/surrogate` | -0.0011668 ± 0.0005967 | -0.001049 |
| `Loss/symmetry` | 0.00022228 ± 2.389e-05 | 0.00020874 |
| `Loss/value` | 0.025609 ± 0.002822 | 0.02942 |
| `Metrics/base_velocity/error_vel_xy` | 0.26404 ± 0.004244 | 0.25838 |
| `Metrics/base_velocity/error_vel_yaw` | 0.77006 ± 0.004232 | 0.76625 |
| `Metrics/success_rate` | 0 ± 0 | 0 |
| `Perf/collection_time` | 0.99121 ± 0.006043 | 0.99709 |
| `Perf/learning_time` | 0.30959 ± 0.001536 | 0.31033 |
| `Perf/total_fps` | 1.5115e+05 ± 721.3 | 1.5038e+05 |
| `Policy/mean_std` | 0.46735 ± 0.001121 | 0.46755 |
| `Train/mean_episode_length` | 998.89 ± 2.522 | 1000 |
| `Train/mean_reward` | 49.581 ± 0.7083 | 50.375 |
| `Episode_Reward/action_rate` | -0.62072 ± 0.003704 | -0.6189 |
| `Episode_Reward/alive` | 0.14982 ± 0.000312 | 0.15 |
| `Episode_Reward/base_angular_velocity` | -0.08975 ± 0.001027 | -0.08947 |
| `Episode_Reward/base_height` | -0.001374 ± 5.127e-05 | -0.0013499 |
| `Episode_Reward/base_linear_velocity` | -0.038963 ± 0.0009437 | -0.039157 |
| `Episode_Reward/dof_pos_limits` | -0.018776 ± 0.001222 | -0.019215 |
| `Episode_Reward/energy` | -0.0081307 ± 0.0001526 | -0.0081723 |
| `Episode_Reward/feet_clearance` | 0.95549 ± 0.00211 | 0.95703 |
| `Episode_Reward/feet_slide` | -0.056947 ± 0.002097 | -0.058427 |
| `Episode_Reward/flat_orientation_l2` | -0.02051 ± 0.0004283 | -0.020368 |
| `Episode_Reward/joint_acc` | -0.18189 ± 0.00085 | -0.18168 |
| `Episode_Reward/joint_deviation_arms` | -0.18531 ± 0.002031 | -0.18343 |
| `Episode_Reward/joint_deviation_legs` | -0.15243 ± 0.001497 | -0.15086 |
| `Episode_Reward/joint_deviation_waists` | -0.074308 ± 0.001368 | -0.07449 |
| `Episode_Reward/joint_vel` | -0.23682 ± 0.002488 | -0.23696 |
| `Episode_Reward/planner_tracking` | 1.6888 ± 0.02383 | 1.697 |
| `Episode_Reward/shoulder_hip_coordination` | 0.26087 ± 0.003624 | 0.26189 |
| `Episode_Reward/track_ang_vel_z` | 0.34616 ± 0.001986 | 0.3484 |
| `Episode_Reward/track_lin_vel_xy` | 0.76358 ± 0.004905 | 0.77058 |
| `Episode_Reward/undesired_contacts` | -4.213e-07 ± 3.58e-06 | 0 |
