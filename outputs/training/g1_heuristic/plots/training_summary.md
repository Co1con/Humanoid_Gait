# Training summary

- Run directory `E:\Fudan\BSRL\Humanoid_Gait\outputs\training\g1_heuristic`
- Total iterations 10,000
- Training duration 2.82 h
- Mean FPS 193,813.9

## Curriculum milestones

| Forward velocity (m/s) | First iteration |
| ---: | ---: |
| 1.2 | 1904 |
| 1.45 | 1962 |
| 2.0 | 2010 |

## Diagnostics over the last 5% of iterations

- Episodes reached the time limit at a mean rate of 99.92%.
- Mean planar velocity error was 0.1554 m/s and yaw error was 0.2759 rad/s.
- The mean weighted tracking reward gap (planar minus yaw) was +0.1743.
- The largest mean penalties were `action_rate` (-0.2257), `joint_deviation_arms` (-0.1005), `joint_vel` (-0.09744).
- Policy standard deviation changed from 0.2548 to 0.2557 within the window (spread 0.000923).

## Statistics over the last 5% of iterations

Raw samples from iteration 9,500 onward, using population standard deviations.

| Scalar | Mean ± std | Final |
| :--- | ---: | ---: |
| `Curriculum/forward_velocity` | 2 ± 0 | 2 |
| `Episode_Termination/bad_orientation` | 0.00080042 ± 0.0003459 | 0.00073242 |
| `Episode_Termination/base_height` | 0 ± 0 | 0 |
| `Episode_Termination/time_out` | 0.9992 ± 0.0003459 | 0.99927 |
| `Loss/entropy` | -1.9709 ± 0.1106 | -1.9919 |
| `Loss/learning_rate` | 0.00014379 ± 4.024e-05 | 0.00011391 |
| `Loss/surrogate` | -7.3868e-05 ± 0.0009564 | -0.0013005 |
| `Loss/symmetry` | 4.3578e-05 ± 6.193e-06 | 3.7058e-05 |
| `Loss/value` | 0.004276 ± 0.0003349 | 0.0037442 |
| `Metrics/base_velocity/error_vel_xy` | 0.15537 ± 0.002298 | 0.15427 |
| `Metrics/base_velocity/error_vel_yaw` | 0.27586 ± 0.001346 | 0.27623 |
| `Metrics/success_rate` | 0.99986 ± 0.000881 | 1 |
| `Perf/collection_time` | 0.68103 ± 0.008031 | 0.67271 |
| `Perf/learning_time` | 0.31975 ± 0.001856 | 0.31845 |
| `Perf/total_fps` | 1.9647e+05 ± 1717 | 1.9836e+05 |
| `Policy/mean_std` | 0.25594 ± 0.0009231 | 0.25565 |
| `Train/mean_episode_length` | 999.64 ± 1.374 | 1000 |
| `Train/mean_reward` | 29.19 ± 0.221 | 29.332 |
| `Episode_Reward/action_rate` | -0.22575 ± 0.001442 | -0.22502 |
| `Episode_Reward/alive` | 0.14994 ± 0.0001672 | 0.15 |
| `Episode_Reward/base_angular_velocity` | -0.030599 ± 0.0005437 | -0.031155 |
| `Episode_Reward/base_height` | -0.0089354 ± 0.0005711 | -0.0090835 |
| `Episode_Reward/base_linear_velocity` | -0.019557 ± 0.0007544 | -0.020394 |
| `Episode_Reward/dof_pos_limits` | -0.0013806 ± 0.0001389 | -0.0013164 |
| `Episode_Reward/energy` | -0.0042115 ± 0.0001068 | -0.0042221 |
| `Episode_Reward/feet_air_time` | 0.12193 ± 0.001818 | 0.12532 |
| `Episode_Reward/feet_slide` | -0.021808 ± 0.001038 | -0.021303 |
| `Episode_Reward/flat_orientation_l2` | -0.010063 ± 0.0003758 | -0.010691 |
| `Episode_Reward/joint_acc` | -0.061462 ± 0.0004555 | -0.06133 |
| `Episode_Reward/joint_deviation_arms` | -0.10051 ± 0.0007657 | -0.099888 |
| `Episode_Reward/joint_deviation_legs` | -0.07288 ± 0.000841 | -0.073473 |
| `Episode_Reward/joint_deviation_waists` | -0.036139 ± 0.000773 | -0.035162 |
| `Episode_Reward/joint_vel` | -0.09744 ± 0.001483 | -0.096402 |
| `Episode_Reward/shoulder_hip_coordination` | 0.27105 ± 0.004174 | 0.27046 |
| `Episode_Reward/track_ang_vel_z` | 0.71638 ± 0.001813 | 0.71616 |
| `Episode_Reward/track_lin_vel_xy` | 0.89068 ± 0.002429 | 0.89154 |
| `Episode_Reward/undesired_contacts` | 0 ± 0 | 0 |
