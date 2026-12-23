#include "g1_sdephs/deploy_logger.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace g1_sdephs {
namespace {

constexpr int kWidth = 80;
constexpr double kDegreesPerRadian = 180.0 / 3.141592653589793;

std::string Number(double value, int precision = 2) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(precision) << value;
  return out.str();
}

std::string Pair(double first, double second, int precision = 2) {
  return "(" + Number(first, precision) + ", " + Number(second, precision) +
         ")";
}

std::string Tilt(const RobotFeedback& feedback) {
  // A card must still be printable before the first valid IMU sample.
  try {
    const float gz = ProjectedGravity(feedback.quat_wxyz)[2];
    const double radians = std::acos(std::clamp(-gz, -1.0f, 1.0f));
    return Number(radians * kDegreesPerRadian, 1) + "  gz=" + Number(gz, 3);
  } catch (const std::invalid_argument&) {
    return "N/A  gz=N/A";
  }
}

std::string Buttons(std::uint16_t buttons) {
  std::ostringstream out;
  out << "[START=" << bool(buttons & kStart) << " A=" << bool(buttons & kA)
      << " SELECT=" << bool(buttons & kSelect) << " B=" << bool(buttons & kB)
      << "]";
  return out.str();
}

std::string Bar(const std::string& title, char fill) {
  const int padding = std::max(0, kWidth - static_cast<int>(title.size()) - 2);
  return std::string(padding / 2, fill) + " " + title + " " +
         std::string(padding - padding / 2, fill) + "\n";
}

std::string Field(std::string_view label, const std::string& value) {
  std::ostringstream out;
  out << std::setw(20) << label << ": " << value;
  return out.str();
}

std::string Row(const std::string& left, const std::string& right) {
  std::ostringstream out;
  out << std::left << std::setw(38) << left << " | " << right << '\n';
  return out.str();
}

std::string MotorFaults(const DeployState& state) {
  std::string faults;
  for (std::size_t i = 0; i < kJointCount; ++i) {
    const auto code = state.errors[kPolicyToDds[i]];
    if (!code) continue;
    if (!faults.empty()) faults += "\n";
    faults += Field("Motor faults",
                    std::string(kJointNames[i]) + "=" + std::to_string(code));
  }
  return faults.empty() ? Field("Motor faults", "NONE") : faults;
}

}  // namespace

JointVector PolicyOrder(const JointVector& dds) {
  JointVector result{};
  for (std::size_t i = 0; i < result.size(); ++i) {
    result[i] = dds[kPolicyToDds[i]];
  }
  return result;
}

std::string FormatStatusCard(const StatusSnapshot& s) {
  const auto& state = s.state;
  const auto& fb = state.fb;
  const auto& remote = state.remote;
  const auto& p = s.prediction;
  const auto& ref = p.reference;
  const auto& target = s.target;
  float max_action = 0;
  float max_error = 0;
  float max_tau = 0;
  for (std::size_t i = 0; i < kJointCount; ++i) {
    max_action = std::max(max_action, std::abs(p.clipped[i]));
    const float error = target.q_des[i] - fb.q_dds[kPolicyToDds[i]];
    max_error = std::max(max_error, std::abs(error));
    max_tau = std::max(max_tau, std::abs(target.tau_pd_sim[i]));
  }

  std::ostringstream out;
  out << Bar(std::string(s.title) + "  [" + OutputStateName(target.state) +
                 "]  t=" + Number(s.time_s) + " s",
             '=')
      << Bar("Loop & Health", '-')
      << Row(Field("Control rate (Hz)",
                   s.control_hz > 0 ? Number(s.control_hz, 1) : "N/A"),
             Field("State age (ms)",
                   s.state_age_ms >= 0 ? Number(s.state_age_ms) : "N/A"))
      << Row(Field("CRC errors", std::to_string(state.crc_errors)),
             Field("Mode PR/Mach", std::to_string(state.mode_pr) + "/" +
                                       std::to_string(state.mode_machine)))
      << Row(Field("Planner time (ms)", Number(p.planner_ms, 3)),
             Field("Policy time (ms)", Number(p.policy_ms, 3)))
      << Bar("Command & SD-EPHS Reference", '-')
      << Row(Field("Cmd (vx, wz)", Pair(fb.command[0], fb.command[2])),
             Field("Tilt (deg)", Tilt(fb)))
      << Row(Field("Left ref (h, k) deg", Pair(ref[0] * kDegreesPerRadian,
                                               ref[1] * kDegreesPerRadian, 1)),
             Field("Right ref (h, k) deg", Pair(ref[2] * kDegreesPerRadian,
                                                ref[3] * kDegreesPerRadian, 1)))
      << Bar("Actuation & Safety", '-')
      << Row(Field("Max |action|", Number(max_action, 3)),
             Field("Max |q_err| (rad)", Number(max_error, 3)))
      << Row(Field("Max |tau_pd| (Nm)", Number(max_tau)),
             Field("Effort src", s.effort == EffortSource::kVirtualPd
                                     ? "virtual_pd"
                                     : "tau_est"))
      << Row(Field("Max vx cap (m/s)", Number(s.max_vx)),
             Field("Tick", std::to_string(state.tick)))
      << MotorFaults(state) << '\n'
      << Bar("Remote", '-') << "  " << Buttons(remote.buttons) << '\n'
      << Row(Field("Left stick (lx, ly)", Pair(remote.lx, remote.ly)),
             Field("Right stick (rx, ry)", Pair(remote.rx, remote.ry)));
  if (!s.blocked_reason.empty()) {
    out << "  BLOCKED: " << s.blocked_reason << '\n';
  }
  out << std::string(kWidth, '=') << '\n';
  return out.str();
}

void PrintStatusCard(const StatusSnapshot& s) {
  std::cout << FormatStatusCard(s) << std::flush;
}

void PrintEventBanner(std::string_view message) {
  std::cerr << Bar(std::string(message), '=');
}

DeployCsvLogger::DeployCsvLogger(const std::filesystem::path& path) {
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }
  out_.exceptions(std::ios::failbit | std::ios::badbit);
  out_.open(path);
  out_ << "time_s,state_age_ms,planner_ms,trt_ms,output_state,mode_pr,"
          "mode_machine,tick,crc_errors,buttons,lx,ly,rx,ry,vx,vy,wz,"
          "inference_valid";
  Header("motor_error_dds", kJointCount);
  Header("q", kJointCount);
  Header("dq", kJointCount);
  Header("tau_est", kJointCount);
  Header("reference", kReferenceSize);
  Header("obs", kObservationSize);
  Header("action_raw", kActionSize);
  Header("action_clipped", kActionSize);
  Header("q_des", kJointCount);
  Header("tau_pd_sim", kJointCount);
  out_ << '\n' << std::setprecision(9);
}

void DeployCsvLogger::Write(const StatusSnapshot& snapshot) {
  const auto& s = snapshot.state;
  const auto& p = snapshot.prediction;
  const auto& target = snapshot.target;
  const auto& r = s.remote;
  out_ << snapshot.time_s << ',' << snapshot.state_age_ms << ',' << p.planner_ms
       << ',' << p.policy_ms << ',' << OutputStateName(target.state) << ','
       << +s.mode_pr << ',' << +s.mode_machine << ',' << s.tick << ','
       << s.crc_errors << ',' << r.buttons << ',' << r.lx << ',' << r.ly << ','
       << r.rx << ',' << r.ry;
  Values(s.fb.command);
  out_ << ',' << p.valid;
  Values(s.errors);
  Values(PolicyOrder(s.fb.q_dds));
  Values(PolicyOrder(s.fb.dq_dds));
  Values(PolicyOrder(s.fb.tau_est_dds));
  Values(p.reference);
  Values(p.obs);
  Values(p.raw);
  Values(p.clipped);
  Values(target.q_des);
  Values(target.tau_pd_sim);
  out_ << '\n';
  if (++rows_ % 50 == 0) out_.flush();
}

void DeployCsvLogger::Header(const char* name, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) out_ << ',' << name << '_' << i;
}

template <typename Array>
void DeployCsvLogger::Values(const Array& values) {
  for (auto v : values) out_ << ',' << v;
}

void DeployCsvLogger::Close() { out_.close(); }

}  // namespace g1_sdephs
