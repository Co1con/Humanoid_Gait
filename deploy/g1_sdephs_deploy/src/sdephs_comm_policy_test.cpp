// Shared receive and inference code. The deployment entrypoint includes
// this translation unit with the read-only main disabled. All transmit-side
// dependencies live exclusively in sdephs_robot_deploy.cpp.
#include "g1_sdephs/controller_core.hpp"
#include "g1_sdephs/deploy_logger.hpp"

#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace g1_sdephs;
using Clock = std::chrono::steady_clock;
using LowState = unitree_hg::msg::dds_::LowState_;
using Observation = std::array<float, kObservationSize>;
using Action = std::array<float, kActionSize>;
using namespace std::chrono_literals;

constexpr auto kStateTimeout = 100ms;
constexpr std::uint8_t kRequiredModePr = 0;

double Seconds(Clock::duration delta) {
  return std::chrono::duration<double>(delta).count();
}

void SleepToNext(Clock::time_point& next, Clock::duration period) {
  next += period;
  const auto now = Clock::now();
  if (next > now) std::this_thread::sleep_until(next);
  else next = now;  // Never burst through missed ticks after a blocking call.
}

// Same word order and final CRC field exclusion as the Unitree HG example.
template <class Message>
std::uint32_t Crc32(const Message& message) {
  static_assert(sizeof(Message) % 4 == 0);
  const auto* bytes = reinterpret_cast<const unsigned char*>(&message);
  std::uint32_t crc = 0xffffffffU;
  for (std::size_t i = 0; i < sizeof(Message) - 4; i += 4) {
    std::uint32_t word;
    std::memcpy(&word, bytes + i, sizeof(word));
    crc ^= word;
    for (int bit = 0; bit < 32; ++bit) {
      crc = (crc << 1) ^ ((crc & 0x80000000U) ? 0x04c11db7U : 0U);
    }
  }
  return crc;
}

struct Snapshot : DeployState {
  Clock::time_point received{};
  std::uint64_t frames = 0;
  std::uint64_t trips = 0;
  const char* fault = nullptr;
  const char* last_trip = nullptr;

  const char* HealthFault(Clock::time_point now) const {
    if (fault) return fault;
    if (!frames) return "waiting for rt/lowstate";
    if (now - received > kStateTimeout) return "LowState timeout";
    return nullptr;
  }
};

template <class Values>
bool Finite(const Values& values) {
  return std::all_of(values.begin(), values.end(),
                     [](float v) { return std::isfinite(v); });
}

const char* Validate(const Snapshot& s) {
  if (s.mode_pr != kRequiredModePr) return "mode_pr != 0";
  for (auto error : s.errors) {
    if (error) return "motor fault";
  }
  const auto& fb = s.fb;
  if (!Finite(fb.q_dds) || !Finite(fb.dq_dds) || !Finite(fb.tau_est_dds) ||
      !Finite(fb.gyro_body) || !Finite(fb.quat_wxyz)) return "non-finite feedback";
  double norm2 = 0;
  for (double v : fb.quat_wxyz) norm2 += v * v;
  if (norm2 < 1e-12) return "invalid IMU quaternion";
  const auto& r = s.remote;
  if (!std::isfinite(r.lx) || !std::isfinite(r.ly) ||
      !std::isfinite(r.rx) || !std::isfinite(r.ry)) return "non-finite stick";
  return nullptr;
}

std::mutex state_mutex;
Snapshot latest;

Snapshot ReadState() {
  std::lock_guard<std::mutex> lock(state_mutex);
  return latest;
}

void LowStateHandler(const void* message) {
  if (!message) return;
  const auto& state = *static_cast<const LowState*>(message);
  const auto now = Clock::now();
  const bool valid_crc = state.crc() == Crc32(state);
  std::lock_guard<std::mutex> lock(state_mutex);
  auto& s = latest;
  if (!valid_crc) {
    ++s.crc_errors;
    ++s.trips;
    s.last_trip = s.fault = "LowState CRC error";
    return;  // Never refresh the timestamp or trust fields from this frame.
  }

  const bool gap = s.frames && now - s.received > kStateTimeout;
  ++s.frames;
  s.received = now;
  s.tick = state.tick();
  s.mode_pr = state.mode_pr();
  s.mode_machine = state.mode_machine();
  for (std::size_t i = 0; i < kJointCount; ++i) {
    const auto& motor = state.motor_state()[i];
    s.fb.q_dds[i] = motor.q();
    s.fb.dq_dds[i] = motor.dq();
    s.fb.tau_est_dds[i] = motor.tau_est();
    s.errors[i] = motor.motorstate();
  }
  s.fb.quat_wxyz = state.imu_state().quaternion();
  s.fb.gyro_body = state.imu_state().gyroscope();
  const auto& bytes = state.wireless_remote();
  static_assert(sizeof(bytes) >= sizeof(Remote));
  std::memcpy(&s.remote, bytes.data(), sizeof(Remote));
  s.fault = Validate(s);
  // Preserve even a single fault or SELECT between reads, including during
  // MotionSwitcher calls and GPU synchronization.
  if (s.fault || gap || (s.remote.buttons & kSelect)) {
    ++s.trips;
    s.last_trip = s.fault ? s.fault : (gap ? "LowState gap" : "SELECT");
  }
}

class Logger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kWARNING) std::cerr << "[TensorRT] " << message << '\n';
  }
};

void CheckCuda(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

class TensorRTPolicy {
 public:
  explicit TensorRTPolicy(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = file.tellg();
    if (size <= 0) throw std::runtime_error("Missing or empty engine: " + path);
    std::vector<char> data(static_cast<std::size_t>(size));
    file.seekg(0);
    if (!file.read(data.data(), size)) throw std::runtime_error("Cannot read engine");
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_) throw std::runtime_error("Cannot create TensorRT runtime");
    engine_.reset(runtime_->deserializeCudaEngine(data.data(), data.size()));
    if (!engine_) throw std::runtime_error("Cannot load TensorRT engine");
    context_.reset(engine_->createExecutionContext());
    if (!context_) throw std::runtime_error("Cannot create TensorRT context");

    try {
      Bind("obs", kObservationSize, true, input_);
      Bind("actions", kActionSize, false, output_);
      CheckCuda(cudaStreamCreate(&stream_));
    } catch (...) {
      Release();
      throw;
    }
  }

  ~TensorRTPolicy() { Release(); }

  Action Infer(const Observation& obs) {
    Action action{};
    CheckCuda(cudaMemcpyAsync(input_, obs.data(), obs.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream_));
#if NV_TENSORRT_MAJOR >= 10
    const bool ok = context_->enqueueV3(stream_);
#else
    const bool ok = context_->enqueueV2(bindings_.data(), stream_, nullptr);
#endif
    if (!ok) throw std::runtime_error("TensorRT inference failed");
    CheckCuda(cudaMemcpyAsync(action.data(), output_, action.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, stream_));
    CheckCuda(cudaStreamSynchronize(stream_));
    return action;
  }

 private:
  void Bind(const char* name, int width, bool input, void*& ptr) {
    using namespace nvinfer1;
    const std::runtime_error mismatch(std::string("Expected linear FP32 ") +
                                      name + "[1," + std::to_string(width) + "]");
#if NV_TENSORRT_MAJOR >= 10
    if (engine_->getNbIOTensors() != 2 ||
        engine_->getTensorIOMode(name) !=
            (input ? TensorIOMode::kINPUT : TensorIOMode::kOUTPUT) ||
        engine_->getTensorDataType(name) != DataType::kFLOAT ||
        engine_->getTensorFormat(name) != TensorFormat::kLINEAR) throw mismatch;
    const auto dims = engine_->getTensorShape(name);
#else
    const int index = engine_->getBindingIndex(name);
    if (engine_->getNbBindings() != 2 || index < 0 || index >= 2 ||
        engine_->bindingIsInput(index) != input ||
        engine_->getBindingDataType(index) != DataType::kFLOAT ||
        engine_->getBindingFormat(index) != TensorFormat::kLINEAR) throw mismatch;
    const auto dims = engine_->getBindingDimensions(index);
#endif
    if (dims.nbDims != 2 || dims.d[0] != 1 || dims.d[1] != width) throw mismatch;
    CheckCuda(cudaMalloc(&ptr, width * sizeof(float)));
#if NV_TENSORRT_MAJOR >= 10
    if (!context_->setTensorAddress(name, ptr)) throw mismatch;
#else
    bindings_[index] = ptr;
#endif
  }

  void Release() noexcept {
    if (stream_) cudaStreamDestroy(stream_);
    if (input_) cudaFree(input_);
    if (output_) cudaFree(output_);
  }

  Logger logger_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  void* input_ = nullptr;
  void* output_ = nullptr;
  cudaStream_t stream_ = nullptr;
#if NV_TENSORRT_MAJOR < 10
  std::array<void*, 2> bindings_{};
#endif
};

Prediction Step(ControllerCore& core, TensorRTPolicy& policy, const RobotFeedback& fb,
                bool advance_planner, bool update_last_action) {
  Prediction p;
  const auto start = Clock::now();
  p.obs = core.PrePolicyStep(fb, kPolicyDt, advance_planner);
  const auto ready = Clock::now();
  p.raw = policy.Infer(p.obs);
  const auto done = Clock::now();
  core.PostPolicyStep(p.raw, update_last_action);
  p.clipped = core.action_clipped();
  p.reference = core.reference();
  p.valid = true;
  p.planner_ms = Seconds(ready - start) * 1000;
  p.policy_ms = Seconds(done - ready) * 1000;
  return p;
}

class LoopRate {
 public:
  double Update(Clock::time_point now) {
    if (cycles_ == 0) start_ = now;
    if (now - start_ >= 500ms) {
      hz_ = cycles_ / Seconds(now - start_);
      start_ = now;
      cycles_ = 0;
    }
    ++cycles_;
    return hz_;
  }

 private:
  Clock::time_point start_{};
  int cycles_ = 0;
  double hz_ = 0;
};

StatusSnapshot MakeStatus(const Snapshot& s, const Prediction& prediction,
                          const ControlTarget& target, Clock::time_point now,
                          double time_s, double control_hz) {
  StatusSnapshot status;
  status.state = s;
  status.prediction = prediction;
  status.target = target;
  status.time_s = time_s;
  status.state_age_ms = s.frames ? 1000 * Seconds(now - s.received) : -1;
  status.control_hz = control_hz;
  if (const auto* fault = s.HealthFault(now)) status.blocked_reason = fault;
  return status;
}
}  // namespace

#ifndef G1_SDEPHS_SHARED_ONLY
namespace {
volatile std::sig_atomic_t stopped = 0;
void Stop(int) { stopped = 1; }
}  // namespace

int main(int argc, char* argv[]) {
  if (argc < 4 || argc > 5) {
    std::cerr << "Usage: " << argv[0]
              << " <network_interface> <engine_path> <weights_bin_path> [log_path]\n";
    return 1;
  }
  try {
    std::signal(SIGINT, Stop);
    std::signal(SIGTERM, Stop);
    TensorRTPolicy policy(argv[2]);
    ControllerCore core(argv[3], 2.0f, EffortSource::kVirtualPd);
    DeployCsvLogger log(argc == 5 ? argv[4]
                                  : "logs/sdephs_comm_policy_test.csv");
    unitree::robot::ChannelFactory::Instance()->Init(0, argv[1]);
    unitree::robot::ChannelSubscriber<LowState> subscriber("rt/lowstate");
    subscriber.InitChannel(LowStateHandler, 1);
    std::cout << "Read-only zero-command inference. Ctrl+C to exit.\n";

    const auto start = Clock::now();
    auto next = start, report = start;
    LoopRate rate;
    std::uint16_t buttons = 0;
    while (!stopped) {
      const auto s = ReadState();
      const auto now = Clock::now();
      Prediction p;
      ControlTarget preview;
      if (!s.HealthFault(now)) {
        // No output is applied. Leave both last_action and virtual torque zero.
        p = Step(core, policy, s.fb, /*advance_planner=*/true,
                 /*update_last_action=*/false);
        preview.q_des = core.policy_q_des();
      }
      auto status = MakeStatus(s, p, preview, now, Seconds(now - start),
                               rate.Update(now));
      if (p.valid) log.Write(status);
      if (now >= report || buttons != s.remote.buttons) {
        status.title = "G1 SD-EPHS READ-ONLY";
        PrintStatusCard(status);
        buttons = s.remote.buttons;
        report = now + 500ms;
      }
      SleepToNext(next, 20ms);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Read-only test failed: " << e.what() << '\n';
    return 1;
  }
}
#endif
