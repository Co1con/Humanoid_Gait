#ifndef G1_SDEPHS_DEPLOY_LOGGER_HPP_
#define G1_SDEPHS_DEPLOY_LOGGER_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

#include "g1_sdephs/controller_core.hpp"
#include "g1_sdephs/robot_config.hpp"

namespace g1_sdephs {

inline constexpr std::uint16_t kStart = 1U << 2;
inline constexpr std::uint16_t kSelect = 1U << 3;
inline constexpr std::uint16_t kA = 1U << 8;
inline constexpr std::uint16_t kB = 1U << 9;

// Unitree gamepad.hpp wire layout on the little-endian G1.
struct Remote {
  std::uint8_t head[2];
  std::uint16_t buttons;
  float lx;
  float rx;
  float ry;
  float l2;
  float ly;
  std::uint8_t reserved[16];
};
static_assert(sizeof(Remote) == 40 && offsetof(Remote, ly) == 20);

struct DeployState {
  RobotFeedback fb{};
  Remote remote{};
  std::array<std::uint32_t, kJointCount> errors{};  // DDS order.
  std::uint8_t mode_pr = 0;
  std::uint8_t mode_machine = 0;
  std::uint32_t tick = 0;
  std::uint64_t crc_errors = 0;
};

struct Prediction {
  std::array<float, kObservationSize> obs{};
  std::array<float, kActionSize> raw{};
  std::array<float, kActionSize> clipped{};
  std::array<float, kReferenceSize> reference{};
  double planner_ms = 0;
  double policy_ms = 0;
  bool valid = false;
};

// One control tick with the latest policy prediction.
struct StatusSnapshot {
  DeployState state;
  Prediction prediction;
  ControlTarget target;
  double time_s = 0;
  double state_age_ms = 0;
  double control_hz = 0;
  EffortSource effort = EffortSource::kVirtualPd;
  float max_vx = 2.0f;
  std::string_view title = "G1 SD-EPHS DEPLOY";
  std::string blocked_reason;
};

JointVector PolicyOrder(const JointVector& dds);
std::string FormatStatusCard(const StatusSnapshot& s);
void PrintStatusCard(const StatusSnapshot& s);
void PrintEventBanner(std::string_view message);

// Replaces the supplied CSV and creates missing parent directories.
class DeployCsvLogger {
 public:
  explicit DeployCsvLogger(const std::filesystem::path& path);
  void Write(const StatusSnapshot& snapshot);
  void Close();

 private:
  void Header(const char* name, std::size_t count);
  template <typename Array>
  void Values(const Array& values);

  std::ofstream out_;
  std::uint64_t rows_ = 0;
};

}  // namespace g1_sdephs

#endif  // G1_SDEPHS_DEPLOY_LOGGER_HPP_
