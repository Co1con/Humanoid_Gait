#include "g1_sdephs/controller_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "g1_sdephs/robot_config.hpp"

namespace g1_sdephs {
namespace {

constexpr std::size_t kPositionOffset = 9;  // Gyro, gravity, command.
constexpr std::size_t kVelocityOffset = kPositionOffset + kJointCount;
constexpr std::size_t kEffortOffset = kVelocityOffset + kJointCount;
constexpr std::size_t kActionOffset = kEffortOffset + kJointCount;
constexpr std::size_t kReferenceOffset = kActionOffset + kActionSize;
static_assert(kReferenceOffset + kReferenceSize == kObservationSize);
static_assert(kJointCount == kActionSize);

template <std::size_t N>
void CheckFinite(const std::array<float, N>& values, const char* message) {
  for (float value : values) {
    if (!std::isfinite(value)) throw std::invalid_argument(message);
  }
}

void CheckTime(double now_s) {
  if (!std::isfinite(now_s)) throw std::invalid_argument("Invalid timestamp");
}

void CheckStart(OutputState state, double now_s) {
  CheckTime(now_s);
  if (state == OutputState::kEmergencyZeroTorque) {
    throw std::logic_error("Recover from emergency stop before starting");
  }
}

float ClampEffort(double effort, std::size_t joint) {
  const double limit = kTrainingEffortLimit[joint];
  return static_cast<float>(std::clamp(effort, -limit, limit));
}

JointVector Blend(const JointVector& from, const JointVector& to,
                  double progress) {
  if (progress <= 0.0) return from;
  if (progress >= 1.0) return to;
  const float weight = QuinticSmoothStep(static_cast<float>(progress));
  JointVector result;
  for (std::size_t i = 0; i < kJointCount; ++i) {
    result[i] = from[i] + weight * (to[i] - from[i]);
  }
  return result;
}

}  // namespace

const char* OutputStateName(OutputState state) {
  switch (state) {
    case OutputState::kWaitArm:
      return "WAIT_ARM";
    case OutputState::kDamping:
      return "DAMPING";
    case OutputState::kMoveToDefault:
      return "MOVE_TO_DEFAULT";
    case OutputState::kHoldDefault:
      return "HOLD_DEFAULT";
    case OutputState::kPolicyControl:
      return "POLICY_CONTROL";
    case OutputState::kEmergencyZeroTorque:
      return "EMERGENCY_ZERO_TORQUE";
  }
  return "UNKNOWN";
}

ControllerCore::ControllerCore(const std::string& weights_path, float max_vx,
                               EffortSource effort_source)
    : planner_(weights_path), max_vx_(max_vx), effort_source_(effort_source) {
  if (!std::isfinite(max_vx_) || max_vx_ < 0.0f) {
    throw std::invalid_argument("Invalid maximum forward speed");
  }
  if (effort_source_ != EffortSource::kVirtualPd &&
      effort_source_ != EffortSource::kMeasuredTauEst) {
    throw std::invalid_argument("Invalid effort source");
  }
  Reset();
}

void ControllerCore::Reset(bool immediate_policy) {
  planner_.Reset();
  start_s_ = 0.0;
  start_q_ = {};
  last_action_ = {};
  action_clipped_ = {};
  policy_q_des_ = {};
  reference_ = {};
  virtual_pd_tau_ = {};
  immediate_policy_ = immediate_policy;
  state_ =
      immediate_policy ? OutputState::kPolicyControl : OutputState::kWaitArm;
}

void ControllerCore::StartMoveToDefault(double now_s,
                                        const JointVector& q_policy) {
  CheckStart(state_, now_s);
  CheckFinite(q_policy, "Non-finite starting position");
  start_s_ = now_s;
  start_q_ = q_policy;
  state_ = OutputState::kMoveToDefault;
}

void ControllerCore::StartPolicy(double now_s) {
  CheckStart(state_, now_s);
  start_s_ = now_s;
  immediate_policy_ = false;
  state_ = OutputState::kPolicyControl;
}

void ControllerCore::TriggerEstop() {
  state_ = OutputState::kEmergencyZeroTorque;
  virtual_pd_tau_ = {};
}

void ControllerCore::RecoverToDamping() {
  Reset();
  state_ = OutputState::kDamping;
}

void ControllerCore::SetVirtualPdTorque(const JointVector& tau_policy) {
  CheckFinite(tau_policy, "Non-finite virtual torque");
  virtual_pd_tau_ = tau_policy;
}

std::array<float, kObservationSize> ControllerCore::PrePolicyStep(
    const RobotFeedback& fb, float dt, bool advance_planner) {
  CheckFinite(fb.command, "Non-finite command");
  CheckFinite(fb.gyro_body, "Non-finite gyro");
  CheckFinite(fb.q_dds, "Non-finite position");
  CheckFinite(fb.dq_dds, "Non-finite velocity");
  CheckFinite(fb.tau_est_dds, "Non-finite measured torque");
  if (!std::isfinite(dt) || dt < 0.0f) {
    throw std::invalid_argument("Invalid policy time step");
  }
  const auto gravity = ProjectedGravity(fb.quat_wxyz);
  const std::array<float, 3> cmd = {
      std::clamp(fb.command[0], 0.0f, max_vx_), 0.0f,
      std::clamp(fb.command[2], -kMaxYawCommand, kMaxYawCommand)};
  if (advance_planner) reference_ = planner_.Step(cmd[0], cmd[2], dt);

  std::array<float, kObservationSize> obs;
  for (std::size_t i = 0; i < 3; ++i) {
    obs[i] = fb.gyro_body[i] * kAngVelScale;
    obs[3 + i] = gravity[i];
    obs[6 + i] = cmd[i];
  }
  for (std::size_t i = 0; i < kJointCount; ++i) {
    const auto dds = kPolicyToDds[i];
    const float effort = effort_source_ == EffortSource::kMeasuredTauEst
                             ? fb.tau_est_dds[dds]
                             : virtual_pd_tau_[i];
    obs[kPositionOffset + i] = fb.q_dds[dds] - kDefaultQ[i];
    obs[kVelocityOffset + i] = fb.dq_dds[dds] * kJointVelScale;
    obs[kEffortOffset + i] = ClampEffort(effort, i) * kJointEffortScale;
    obs[kActionOffset + i] = last_action_[i];
  }
  std::copy(reference_.begin(), reference_.end(),
            obs.begin() + kReferenceOffset);
  CheckFinite(obs, "Non-finite observation");
  return obs;
}

void ControllerCore::PostPolicyStep(
    const std::array<float, kActionSize>& raw_action, bool update_last_action) {
  CheckFinite(raw_action, "Non-finite policy action");
  for (std::size_t i = 0; i < kActionSize; ++i) {
    action_clipped_[i] = std::clamp(raw_action[i], -kActionClip, kActionClip);
    policy_q_des_[i] = kDefaultQ[i] + kActionScale * action_clipped_[i];
  }
  if (update_last_action) last_action_ = action_clipped_;
}

ControlTarget ControllerCore::ComputeControlTarget(
    double now_s, const JointVector& q_policy, const JointVector& dq_policy) {
  CheckTime(now_s);
  CheckFinite(q_policy, "Non-finite position");
  CheckFinite(dq_policy, "Non-finite velocity");

  const double elapsed = now_s - start_s_;
  if (state_ == OutputState::kMoveToDefault &&
      elapsed >= kMoveToDefaultSeconds) {
    state_ = OutputState::kHoldDefault;
  }

  ControlTarget target;
  target.state = state_;
  switch (state_) {
    case OutputState::kWaitArm:
    case OutputState::kEmergencyZeroTorque:
      virtual_pd_tau_ = {};
      return target;
    case OutputState::kDamping:
      target.kd.fill(kOfficialDampingKd);
      break;
    case OutputState::kMoveToDefault:
      target.q_des =
          Blend(start_q_, kDefaultQ, elapsed / kMoveToDefaultSeconds);
      break;
    case OutputState::kHoldDefault:
      target.q_des = kDefaultQ;
      break;
    case OutputState::kPolicyControl:
      target.q_des = immediate_policy_ ? policy_q_des_
                                       : Blend(kDefaultQ, policy_q_des_,
                                               elapsed / kPolicyBlendSeconds);
      break;
  }
  if (state_ != OutputState::kDamping) {
    target.kp = kTrainingKp;
    target.kd = kTrainingKd;
  }
  // Keep both terms finite until saturation even for extreme float inputs.
  for (std::size_t i = 0; i < kJointCount; ++i) {
    const double error = static_cast<double>(target.q_des[i]) - q_policy[i];
    const double tau =
        target.kp[i] * error - static_cast<double>(target.kd[i]) * dq_policy[i];
    target.tau_pd_sim[i] = ClampEffort(tau, i);
  }
  virtual_pd_tau_ = target.tau_pd_sim;
  return target;
}

}  // namespace g1_sdephs
