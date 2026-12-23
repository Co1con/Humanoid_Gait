#include "g1_sdephs/sd_ephs_planner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace g1_sdephs {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTau = 2.0f * kPi;

// Decode little-endian words independently of the host byte order.
class WeightReader {
 public:
  explicit WeightReader(const std::string& path)
      : stream_(path, std::ios::binary | std::ios::ate) {
    if (!stream_) {
      throw std::runtime_error("Cannot open SD-EPHS weights: " + path);
    }
    end_ = stream_.tellg();
    stream_.seekg(0);
    std::array<char, 8> magic;
    stream_.read(magic.data(), magic.size());
    if (!stream_ || std::memcmp(magic.data(), "SDEPHS01", magic.size()) != 0) {
      throw std::runtime_error("Invalid SD-EPHS magic");
    }
    if (ReadUint32() != 1) {
      throw std::runtime_error("Unsupported SD-EPHS version");
    }
  }

  std::uint32_t ReadUint32() {
    std::array<unsigned char, 4> bytes;
    if (!stream_.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) {
      throw std::runtime_error("Unexpected EOF in SD-EPHS weights");
    }
    return bytes[0] | (std::uint32_t{bytes[1]} << 8) |
           (std::uint32_t{bytes[2]} << 16) | (std::uint32_t{bytes[3]} << 24);
  }

  void Read(float& value) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const auto bits = ReadUint32();
    std::memcpy(&value, &bits, sizeof(value));
    if (!std::isfinite(value)) {
      throw std::runtime_error("Non-finite SD-EPHS weight");
    }
  }

  template <typename T, std::size_t N>
  void Read(std::array<T, N>& values) {
    for (auto& value : values) Read(value);
  }

  template <typename T>
  void Read(std::vector<T>& values, std::uint64_t count) {
    // Check untrusted dimensions before allocating, without multiplying count.
    const auto remaining = end_ - stream_.tellg();
    if (remaining < 0 ||
        count > static_cast<std::uint64_t>(remaining) / sizeof(T)) {
      throw std::runtime_error("Truncated SD-EPHS array");
    }
    values.resize(count);
    for (auto& value : values) Read(value);
  }

  void CheckEnd() {
    if (stream_.tellg() != end_) {
      throw std::runtime_error("Trailing data in SD-EPHS weights");
    }
  }

 private:
  std::ifstream stream_;
  std::streampos end_;
};

float UnitClamp(float x) { return std::clamp(x, 0.0f, 1.0f); }

float Lerp(float a, float b, float t) {
  return t < 0.5f ? a + t * (b - a) : b - (1.0f - t) * (b - a);
}

std::pair<float, float> SpeedAndGait(float vx) {
  const float walk = UnitClamp(vx / 1.20f);
  const float gait = UnitClamp((vx - 1.20f) / 0.25f);
  const float run = UnitClamp((vx - 1.45f) / 0.55f);
  return {3.0f + 2.0f * walk + gait + 2.0f * run, gait};
}

// Return the quintic smooth step and its derivative with respect to t.
std::pair<float, float> SmoothStep(float t) {
  t = UnitClamp(t);
  const float s = t * (1.0f - t);
  return {t * t * t * (10.0f - 15.0f * t + 6.0f * (t * t)), 30.0f * s * s};
}

float Silu(float z, float* derivative = nullptr) {
  const float sigmoid = 1.0f / (1.0f + std::exp(-z));
  if (derivative != nullptr) {
    *derivative = sigmoid * (1.0f + z * (1.0f - sigmoid));
  }
  return z * sigmoid;
}

template <std::size_t N>
float Dot(const std::array<float, N>& a, const std::array<float, N>& b) {
  return std::inner_product(a.begin(), a.end(), b.begin(), 0.0f);
}

}  // namespace

SDEPHSPlanner::SDEPHSPlanner(const std::string& bin_path) {
  WeightReader reader(bin_path);
  const std::uint64_t hidden = reader.ReadUint32();
  const auto periods = reader.ReadUint32();
  const std::uint64_t rows = reader.ReadUint32();
  const std::uint64_t bins = reader.ReadUint32();
  if (hidden == 0 || rows < 2 || bins == 0) {
    throw std::runtime_error("Invalid SD-EPHS dimensions");
  }
  bins_ = bins;

  reader.Read(v_min_);
  reader.Read(v_max_);
  reader.Read(scale_deg_);
  reader.Read(rotation_sign_);
  reader.Read(gamma_);
  reader.Read(damping_eps_);
  reader.Read(k_cpl_);
  reader.Read(offsets_);
  reader.Read(joint_signs_);
  reader.Read(intercepts_);
  reader.Read(slopes_);
  reader.Read(axes_);
  reader.Read(rotation_);
  reader.Read(j_signed_);
  if (v_max_ < v_min_ || damping_eps_ <= 0.0f || axes_[0] <= 0.0f ||
      axes_[1] <= 0.0f) {
    throw std::runtime_error("Invalid SD-EPHS model parameters");
  }
  reader.Read(period_table_, periods);
  reader.Read(energy_.input_weights, hidden);
  reader.Read(energy_.input_bias, hidden);
  reader.Read(hidden_weights_, hidden * hidden);
  reader.Read(hidden_bias_, hidden);
  reader.Read(energy_.output_weights, hidden);
  reader.Read(energy_.output_bias);
  reader.Read(rhythm_.input_weights, hidden);
  reader.Read(rhythm_.input_bias, hidden);
  reader.Read(rhythm_.output_weights, hidden);
  reader.Read(rhythm_.output_bias);
  reader.Read(phase_tables_, rows * (bins + 1));
  reader.Read(phase_starts_, rows);
  reader.CheckEnd();

  hidden_.resize(hidden);
  hidden_derivative_.resize(hidden);
  hidden_grad_.resize(hidden);
}

float SDEPHSPlanner::BranchPeriod(float speed, int branch) const {
  using Knot = std::array<float, 3>;
  const bool use_all =
      std::none_of(period_table_.begin(), period_table_.end(),
                   [branch](const Knot& knot) { return knot[1] == branch; });
  const Knot* left = nullptr;
  const Knot* right = nullptr;
  for (const auto& knot : period_table_) {
    if (!use_all && knot[1] != branch) continue;
    if (knot[0] <= speed && (!left || knot[0] > (*left)[0])) left = &knot;
    if (knot[0] >= speed && (!right || knot[0] < (*right)[0])) right = &knot;
  }
  if (!left) return (*right)[2];
  if (!right) return (*left)[2];
  const float span = std::max((*right)[0] - (*left)[0], 1e-8f);
  return Lerp((*left)[2], (*right)[2], UnitClamp((speed - (*left)[0]) / span));
}

SDEPHSPlanner::Control SDEPHSPlanner::Controls(float speed, float gait) const {
  speed = std::clamp(speed, v_min_, v_max_);
  const float normalized = (speed - v_min_) / std::max(v_max_ - v_min_, 1e-8f);
  std::array<float, 3> prior;
  for (std::size_t i = 0; i < prior.size(); ++i) {
    const float walk = intercepts_[0][i] + speed * slopes_[0][i];
    const float run = intercepts_[1][i] + speed * slopes_[1][i];
    prior[i] = walk + gait * (run - walk);
  }
  const float freq = std::max(prior[2], 0.20f);
  const float z = period_table_.empty() ? kPi * (axes_[0] * axes_[1])
                                        : Lerp(BranchPeriod(speed, 0),
                                               BranchPeriod(speed, 1), gait);
  return {normalized, gait, {prior[0], prior[1]}, freq * z};
}

SDEPHSPlanner::Vec2 SDEPHSPlanner::EllipseCoordinates(const Vec2& x) const {
  return {Dot(rotation_[0], x) / axes_[0], Dot(rotation_[1], x) / axes_[1]};
}

float SDEPHSPlanner::Phase(const Vec2& x) const {
  const Vec2 u = EllipseCoordinates(x);
  return rotation_sign_ * std::atan2(u[1], u[0]);
}

float SDEPHSPlanner::EvaluatePhase(float phase, std::size_t row,
                                   float weight) const {
  if (!std::isfinite(phase)) {
    throw std::runtime_error("Non-finite SD-EPHS phase");
  }
  float wrapped = std::fmod(phase, kTau);
  if (wrapped < 0.0f) wrapped += kTau;
  const float pos = wrapped * (bins_ / kTau);
  const auto col = std::min(static_cast<std::size_t>(pos), bins_ - 1);
  const auto sample = [&](std::size_t r) {
    const auto index = r * (bins_ + 1) + col;
    return Lerp(phase_tables_[index], phase_tables_[index + 1], pos - col);
  };
  return Lerp(sample(row), sample(row + 1), weight);
}

SDEPHSPlanner::EnergyGradient SDEPHSPlanner::Residual(const Vec2& x,
                                                      float speed,
                                                      float branch) {
  const std::array<float, 4> input = {x[0], x[1], speed, branch};
  const auto size = hidden_.size();
  for (std::size_t i = 0; i < size; ++i) {
    const float z =
        Dot(energy_.input_weights[i], input) + energy_.input_bias[i];
    hidden_[i] = Silu(z, &hidden_derivative_[i]);
    hidden_grad_[i] = energy_.output_weights[i];  // Identity skip path.
  }

  // Accumulate each row's contribution to both the output and dE/dh0.
  float value = 0.0f;
  for (std::size_t i = 0; i < size; ++i) {
    const auto row = hidden_weights_.begin() + i * size;
    const float z =
        std::inner_product(hidden_.begin(), hidden_.end(), row, 0.0f) +
        hidden_bias_[i];
    float derivative;
    const float h1 = hidden_[i] + Silu(z, &derivative);
    value += energy_.output_weights[i] * h1;
    const float dz = energy_.output_weights[i] * derivative;
    for (std::size_t j = 0; j < size; ++j) {
      hidden_grad_[j] += dz * row[j];
    }
  }

  Vec2 grad{};
  for (std::size_t i = 0; i < size; ++i) {
    const float dz = hidden_grad_[i] * hidden_derivative_[i];
    grad[0] += dz * energy_.input_weights[i][0];
    grad[1] += dz * energy_.input_weights[i][1];
  }
  return {value + energy_.output_bias, grad};
}

SDEPHSPlanner::EnergyGradient SDEPHSPlanner::EnergyAndGrad(
    const Vec2& x, const Control& control) {
  const Vec2 u = EllipseCoordinates(x);
  const float quadratic = Dot(u, u);
  const float radius = std::sqrt(std::max(quadratic, 1e-12f));
  const auto [inner, d_inner] = SmoothStep((radius - 0.05f) / 0.11f);
  const auto [outer, d_outer] = SmoothStep((2.2f - radius) / 0.45f);
  const float window = inner * outer;
  const float d_window = d_inner * outer / 0.11f - inner * d_outer / 0.45f;

  const float gait = control.gait;
  EnergyGradient walk{};
  EnergyGradient run{};
  if (gait < 1.0f) walk = Residual(x, control.normalized_speed, 0.0f);
  if (gait > 0.0f) run = Residual(x, control.normalized_speed, 1.0f);
  const float delta = (1.0f - gait) * walk.energy + gait * run.energy;
  Vec2 grad;
  for (std::size_t i = 0; i < grad.size(); ++i) {
    const float d_quad = (2.0f * u[0] / axes_[0]) * rotation_[0][i] +
                         (2.0f * u[1] / axes_[1]) * rotation_[1][i];
    // The window is flat wherever the radius floor is active.
    const float d_gate = d_window * d_quad / (2.0f * radius);
    const float d_delta = (1.0f - gait) * walk.grad[i] + gait * run.grad[i];
    grad[i] = d_quad + d_gate * delta + window * d_delta;
  }
  return {quadratic + window * delta, grad};
}

float SDEPHSPlanner::Rhythm(const Vec2& x, const Control& control) const {
  const auto predict = [&](float branch) {
    const std::array<float, 4> input = {x[0], x[1], control.normalized_speed,
                                        branch};
    float z = 0.0f;
    for (std::size_t i = 0; i < rhythm_.input_weights.size(); ++i) {
      const float h =
          Dot(rhythm_.input_weights[i], input) + rhythm_.input_bias[i];
      z += rhythm_.output_weights[i] * Silu(h);
    }
    z += rhythm_.output_bias;
    const float softplus = z > 20.0f ? z : std::log1p(std::exp(z));
    return 0.1f + softplus;
  };
  if (control.gait == 0.0f) return predict(0.0f);
  if (control.gait == 1.0f) return predict(1.0f);
  return (1.0f - control.gait) * predict(0.0f) + control.gait * predict(1.0f);
}

SDEPHSPlanner::Vec2 SDEPHSPlanner::Velocity(const Vec2& x,
                                            const Control& control,
                                            float coupling) {
  const auto [energy, grad] = EnergyAndGrad(x, control);
  const float omega = control.factor * Rhythm(x, control) * coupling;
  const float damping = gamma_ / (Dot(grad, grad) + damping_eps_);
  const float radial = damping * (energy - 1.0f);
  return {omega * Dot(j_signed_[0], grad) - radial * grad[0],
          omega * Dot(j_signed_[1], grad) - radial * grad[1]};
}

void SDEPHSPlanner::Reset() {
  pending_ = true;
  state_ = {};
}

std::array<float, 4> SDEPHSPlanner::Step(float lin_vel_x, float /*ang_vel_z*/,
                                         float dt) {
  if (!std::isfinite(lin_vel_x) || !std::isfinite(dt) || dt < 0.0f) {
    throw std::invalid_argument("Invalid SD-EPHS speed or time step");
  }
  const auto [speed, gait] = SpeedAndGait(lin_vel_x);
  const Control control = Controls(speed, gait);
  const float pos = (speed - 3.0f) * ((phase_starts_.size() - 1) / 5.0f);
  const auto row =
      std::min(static_cast<std::size_t>(pos), phase_starts_.size() - 2);
  const float weight = pos - row;
  center_ = control.center;
  for (std::size_t leg = 0; leg < 2; ++leg) {
    for (std::size_t joint = 0; joint < 2; ++joint) {
      initial_[leg][joint] = Lerp(phase_starts_[row][leg][joint],
                                  phase_starts_[row + 1][leg][joint], weight);
    }
  }
  if (pending_) state_ = initial_;

  // Recompute both phases at every RK4 stage before advancing either leg.
  const auto velocity = [&](const State& x) {
    const float left = EvaluatePhase(Phase(x[0]), row, weight);
    const float right = EvaluatePhase(Phase(x[1]), row, weight);
    const float corr = k_cpl_ * std::sin(left - right);
    return State{
        Velocity(x[0], control, std::clamp(1.0f + corr, 0.25f, 1.75f)),
        Velocity(x[1], control, std::clamp(1.0f - corr, 0.25f, 1.75f))};
  };
  const auto advance = [&](const State& slope, float step) {
    State result = state_;
    for (std::size_t leg = 0; leg < 2; ++leg) {
      for (std::size_t joint = 0; joint < 2; ++joint) {
        result[leg][joint] += step * slope[leg][joint];
      }
    }
    return result;
  };
  const State k1 = velocity(state_);
  const State k2 = velocity(advance(k1, 0.5f * dt));
  const State k3 = velocity(advance(k2, 0.5f * dt));
  const State k4 = velocity(advance(k3, dt));
  for (std::size_t leg = 0; leg < 2; ++leg) {
    for (std::size_t joint = 0; joint < 2; ++joint) {
      state_[leg][joint] +=
          (dt / 6.0f) * (k1[leg][joint] + 2.0f * k2[leg][joint] +
                         2.0f * k3[leg][joint] + k4[leg][joint]);
    }
  }
  pending_ = false;
  return CurrentReference();
}

std::array<float, 4> SDEPHSPlanner::CurrentReference() const {
  const State& x = pending_ ? initial_ : state_;
  std::array<float, 4> angles;
  for (std::size_t i = 0; i < angles.size(); ++i) {
    const auto joint = i % 2;
    const float degrees = center_[joint] + scale_deg_ * x[i / 2][joint];
    angles[i] = degrees * (kPi / 180.0f) * joint_signs_[i] + offsets_[joint];
    if (!std::isfinite(angles[i])) {
      throw std::runtime_error("Non-finite SD-EPHS reference");
    }
  }
  return angles;
}

}  // namespace g1_sdephs
