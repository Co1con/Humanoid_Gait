#ifndef G1_SDEPHS_SD_EPHS_PLANNER_HPP_
#define G1_SDEPHS_SD_EPHS_PLANNER_HPP_

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace g1_sdephs {

// Single bilateral oscillator. All inference storage is allocated at load time.
class SDEPHSPlanner {
 public:
  // Throws std::runtime_error for unreadable or malformed version 1 weights.
  explicit SDEPHSPlanner(const std::string& bin_path);

  // Defer orbit selection to the next command.
  void Reset();

  // Advance by dt seconds. Yaw does not affect the sagittal reference.
  // Returns left hip, left knee, right hip, right knee in radians.
  std::array<float, 4> Step(float lin_vel_x, float ang_vel_z, float dt);

  // While pending, return the previous command's orbit start without advancing.
  std::array<float, 4> CurrentReference() const;

 private:
  using Vec2 = std::array<float, 2>;
  using State = std::array<Vec2, 2>;
  using Prior = std::array<std::array<float, 3>, 2>;

  struct Control {
    float normalized_speed;
    float gait;
    Vec2 center;
    float factor;
  };

  struct EnergyGradient {
    float energy;
    Vec2 grad;
  };

  struct Network {
    std::vector<std::array<float, 4>> input_weights;
    std::vector<float> input_bias;
    std::vector<float> output_weights;
    float output_bias;
  };

  float BranchPeriod(float speed, int branch) const;
  Control Controls(float speed, float gait) const;
  Vec2 EllipseCoordinates(const Vec2& x) const;
  float Phase(const Vec2& x) const;
  float EvaluatePhase(float phase, std::size_t row, float weight) const;
  EnergyGradient Residual(const Vec2& x, float speed, float branch);
  EnergyGradient EnergyAndGrad(const Vec2& x, const Control& control);
  float Rhythm(const Vec2& x, const Control& control) const;
  Vec2 Velocity(const Vec2& x, const Control& control, float coupling);

  float v_min_;
  float v_max_;
  float scale_deg_;
  float rotation_sign_;
  float gamma_;
  float damping_eps_;
  float k_cpl_;
  Vec2 offsets_;
  std::array<float, 4> joint_signs_;
  Prior intercepts_;
  Prior slopes_;
  Vec2 axes_;
  std::array<Vec2, 2> rotation_;
  std::array<Vec2, 2> j_signed_;
  std::vector<std::array<float, 3>> period_table_;
  Network energy_;
  std::vector<float> hidden_weights_;
  std::vector<float> hidden_bias_;
  Network rhythm_;
  std::size_t bins_;
  std::vector<float> phase_tables_;
  std::vector<State> phase_starts_;

  // Reused by the residual network's forward and reverse passes.
  std::vector<float> hidden_;
  std::vector<float> hidden_derivative_;
  std::vector<float> hidden_grad_;

  State state_{};
  State initial_{};
  Vec2 center_{};
  bool pending_ = true;
};

}  // namespace g1_sdephs

#endif  // G1_SDEPHS_SD_EPHS_PLANNER_HPP_
