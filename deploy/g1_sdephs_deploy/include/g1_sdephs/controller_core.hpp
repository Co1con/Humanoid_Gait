#ifndef G1_SDEPHS_CONTROLLER_CORE_HPP_
#define G1_SDEPHS_CONTROLLER_CORE_HPP_

#include <array>
#include <string>

#include "g1_sdephs/robot_config.hpp"
#include "g1_sdephs/sd_ephs_planner.hpp"

namespace g1_sdephs {

enum class EffortSource : int { kVirtualPd = 0, kMeasuredTauEst = 1 };

enum class OutputState : int {
  kWaitArm = 0,
  kDamping = 1,
  kMoveToDefault = 2,
  kHoldDefault = 3,
  kPolicyControl = 4,
  kEmergencyZeroTorque = 5,
};

const char* OutputStateName(OutputState state);

struct RobotFeedback {
  JointVector q_dds{};
  JointVector dq_dds{};
  JointVector tau_est_dds{};
  std::array<float, 4> quat_wxyz{};
  std::array<float, 3> gyro_body{};
  std::array<float, 3> command{};
};

// All joint vectors in the target are in policy order.
struct ControlTarget {
  OutputState state = OutputState::kWaitArm;
  JointVector q_des{};
  JointVector kp{};
  JointVector kd{};
  JointVector tau_pd_sim{};
};

// One controller per robot. Use a common monotonic clock for all timestamps.
class ControllerCore {
 public:
  explicit ControllerCore(
      const std::string& weights_path, float max_vx = 2.0f,
      EffortSource effort_source = EffortSource::kVirtualPd);

  // Immediate policy mode skips both the move to default and the policy blend.
  void Reset(bool immediate_policy = false);

  // After an emergency stop, recover to damping or reset before starting.
  void StartMoveToDefault(double now_s, const JointVector& q_policy);
  void StartPolicy(double now_s);
  void TriggerEstop();
  void RecoverToDamping();
  OutputState State() const { return state_; }

  // Override the simulated effort with the last saturated physics substep.
  void SetVirtualPdTorque(const JointVector& tau_policy);

  std::array<float, kObservationSize> PrePolicyStep(const RobotFeedback& fb,
                                                    float dt,
                                                    bool advance_planner);
  void PostPolicyStep(const std::array<float, kActionSize>& raw_action,
                      bool update_last_action);
  ControlTarget ComputeControlTarget(double now_s, const JointVector& q_policy,
                                     const JointVector& dq_policy);

  const std::array<float, kReferenceSize>& reference() const {
    return reference_;
  }
  const std::array<float, kActionSize>& last_action() const {
    return last_action_;
  }
  const std::array<float, kActionSize>& action_clipped() const {
    return action_clipped_;
  }
  const JointVector& policy_q_des() const { return policy_q_des_; }

 private:
  SDEPHSPlanner planner_;
  float max_vx_;
  EffortSource effort_source_;
  OutputState state_ = OutputState::kWaitArm;
  bool immediate_policy_ = false;
  double start_s_ = 0.0;
  JointVector start_q_{};
  std::array<float, kActionSize> last_action_{};
  std::array<float, kActionSize> action_clipped_{};
  JointVector policy_q_des_{};
  std::array<float, kReferenceSize> reference_{};
  JointVector virtual_pd_tau_{};
};

}  // namespace g1_sdephs

#endif  // G1_SDEPHS_CONTROLLER_CORE_HPP_
