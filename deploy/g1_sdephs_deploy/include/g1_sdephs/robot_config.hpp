#ifndef G1_SDEPHS_ROBOT_CONFIG_HPP_
#define G1_SDEPHS_ROBOT_CONFIG_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace g1_sdephs {

inline constexpr std::size_t kJointCount = 29;
inline constexpr std::size_t kObservationSize = 129;
inline constexpr std::size_t kActionSize = 29;
inline constexpr std::size_t kReferenceSize = 4;

inline constexpr float kControlDt = 0.002f;
inline constexpr float kPolicyDt = 0.02f;
inline constexpr float kActionScale = 0.25f;
inline constexpr float kActionClip = 5.0f;
inline constexpr float kAngVelScale = 0.2f;
inline constexpr float kJointVelScale = 0.05f;
inline constexpr float kJointEffortScale = 0.01f;
inline constexpr float kOfficialDampingKd = 8.0f;
inline constexpr float kMoveToDefaultSeconds = 5.0f;
inline constexpr float kPolicyBlendSeconds = 1.0f;
inline constexpr float kMaxYawCommand = 0.5f;

using JointVector = std::array<float, kJointCount>;

// Newton MJWarp depth-first order from src/deploy/mujoco_sim.py.
inline constexpr std::array<const char*, kJointCount> kJointNames = {
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint"};

// Unitree G1 PR mode uses the same joint order.
inline constexpr std::array<std::size_t, kJointCount> kPolicyToDds = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14,
    15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28};

// Rows correspond to left leg, right leg, waist, left arm and right arm.
// clang-format off
inline constexpr JointVector kDefaultQ = {
    -0.1f, 0, 0, 0.3f, -0.2f, 0,
    -0.1f, 0, 0, 0.3f, -0.2f, 0,
    0, 0, 0,
    0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0};

inline constexpr JointVector kTrainingKp = {
    100, 100, 100, 200, 20, 20,
    100, 100, 100, 200, 20, 20,
    200, 200, 200,
    40, 40, 40, 40, 40, 40, 40,
    40, 40, 40, 40, 40, 40, 40};

inline constexpr JointVector kTrainingKd = {
    2.5f, 2.5f, 2.5f, 5, 0.2f, 0.1f,
    2.5f, 2.5f, 2.5f, 5, 0.2f, 0.1f,
    5, 5, 5,
    1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1};

inline constexpr JointVector kTrainingEffortLimit = {
    88, 88, 88, 139, 50, 50,
    88, 88, 88, 139, 50, 50,
    88, 50, 50,
    300, 300, 300, 300, 300, 300, 300,
    300, 300, 300, 300, 300, 300, 300};
// clang-format on

// Rotate world gravity into the body frame. Accumulate in double so that
// squaring a finite float cannot overflow.
inline std::array<float, 3> ProjectedGravity(
    const std::array<float, 4>& quat_wxyz) {
  double squared_norm = 0.0;
  for (double component : quat_wxyz) squared_norm += component * component;
  const double norm = std::sqrt(squared_norm);
  if (!std::isfinite(norm) || norm < 1e-6f) {
    throw std::invalid_argument("Invalid quaternion norm");
  }
  auto [w, x, y, z] = quat_wxyz;
  w /= norm;
  x /= norm;
  y /= norm;
  z /= norm;
  return {2 * (w * y - x * z), -2 * (w * x + y * z), 2 * (x * x + y * y) - 1};
}

inline float QuinticSmoothStep(float t) {
  const double u = std::clamp(t, 0.0f, 1.0f);
  return static_cast<float>(u * u * u * (10 + u * (6 * u - 15)));
}

}  // namespace g1_sdephs

#endif  // G1_SDEPHS_ROBOT_CONFIG_HPP_
