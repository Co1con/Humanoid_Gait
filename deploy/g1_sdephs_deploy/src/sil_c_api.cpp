#include "g1_sdephs/sil_c_api.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <optional>
#include <stdexcept>

#include "g1_sdephs/controller_core.hpp"
#include "g1_sdephs/deploy_logger.hpp"
#include "g1_sdephs/robot_config.hpp"

struct G1SdephsHandle {
  G1SdephsHandle(const char* path, float max_vx, int source)
      : core(path, max_vx, static_cast<g1_sdephs::EffortSource>(source)) {
    status.title = "G1 SD-EPHS SIL";
    status.max_vx = max_vx;
    status.effort = static_cast<g1_sdephs::EffortSource>(source);
  }

  g1_sdephs::ControllerCore core;
  g1_sdephs::StatusSnapshot status;
  std::optional<g1_sdephs::DeployCsvLogger> log;
  std::optional<std::chrono::steady_clock::time_point> policy_start;
};

namespace {

using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

// Reporting an exception must not allocate or throw across the C boundary.
thread_local char last_error[512];

template <typename Function>
int Guard(Function function) noexcept {
  last_error[0] = '\0';
  try {
    function();
    return 0;
  } catch (const std::exception& error) {
    std::snprintf(last_error, sizeof(last_error), "%s", error.what());
  } catch (...) {
    std::snprintf(last_error, sizeof(last_error), "Unknown controller error");
  }
  return -1;
}

G1SdephsHandle& Handle(G1SdephsHandle* handle) {
  if (!handle) throw std::invalid_argument("Null controller handle");
  return *handle;
}

g1_sdephs::StatusSnapshot& LastStatus(G1SdephsHandle* handle) {
  auto& status = Handle(handle).status;
  if (!status.prediction.valid) throw std::logic_error("No completed SIL step");
  return status;
}

template <std::size_t N>
std::array<float, N> Read(const float* data) {
  if (!data) throw std::invalid_argument("Null input buffer");
  std::array<float, N> result;
  std::copy_n(data, N, result.begin());
  return result;
}

template <std::size_t N>
void Write(const std::array<float, N>& values, float* data) {
  std::copy(values.begin(), values.end(), data);
}

}  // namespace

extern "C" {

const char* g1_sdephs_last_error(void) { return last_error; }

G1SdephsHandle* g1_sdephs_create(const char* weights_path, float max_vx,
                                 int effort_source) {
  G1SdephsHandle* handle = nullptr;
  Guard([&] {
    if (!weights_path || !*weights_path) {
      throw std::invalid_argument("Missing weights path");
    }
    handle = new G1SdephsHandle(weights_path, max_vx, effort_source);
  });
  return handle;
}

void g1_sdephs_destroy(G1SdephsHandle* handle) { delete handle; }

int g1_sdephs_reset(G1SdephsHandle* handle, int immediate_policy) {
  return Guard([&] {
    Handle(handle).core.Reset(immediate_policy != 0);
    handle->status.state.tick = 0;
    handle->status.prediction.valid = false;
    handle->policy_start.reset();
  });
}

int g1_sdephs_set_virtual_tau(G1SdephsHandle* handle, const float* tau_29) {
  return Guard([&] {
    Handle(handle).core.SetVirtualPdTorque(
        Read<g1_sdephs::kJointCount>(tau_29));
  });
}

int g1_sdephs_start_move_to_default(G1SdephsHandle* handle, double now_s,
                                    const float* q_29) {
  return Guard([&] {
    Handle(handle).core.StartMoveToDefault(now_s,
                                           Read<g1_sdephs::kJointCount>(q_29));
  });
}

int g1_sdephs_start_policy(G1SdephsHandle* handle, double now_s) {
  return Guard([&] { Handle(handle).core.StartPolicy(now_s); });
}

int g1_sdephs_trigger_estop(G1SdephsHandle* handle) {
  return Guard([&] { Handle(handle).core.TriggerEstop(); });
}

int g1_sdephs_recover_damping(G1SdephsHandle* handle) {
  return Guard([&] { Handle(handle).core.RecoverToDamping(); });
}

int g1_sdephs_log_open(G1SdephsHandle* handle, const char* path) {
  return Guard([&] {
    auto& log = Handle(handle).log;
    if (!path || !*path) throw std::invalid_argument("Missing CSV path");
    if (log) throw std::logic_error("CSV already open");
    log.emplace(std::filesystem::u8path(path));
  });
}

int g1_sdephs_log_write(G1SdephsHandle* handle) {
  return Guard([&] {
    auto& log = Handle(handle).log;
    if (!log) throw std::logic_error("CSV is not open");
    log->Write(LastStatus(handle));
  });
}

int g1_sdephs_log_close(G1SdephsHandle* handle) {
  return Guard([&] {
    auto& log = Handle(handle).log;
    if (log) log->Close();
    log.reset();
  });
}

int g1_sdephs_print_status_card(G1SdephsHandle* handle, double control_hz) {
  return Guard([&] {
    auto& status = LastStatus(handle);
    status.control_hz = control_hz;
    g1_sdephs::PrintStatusCard(status);
  });
}

int g1_sdephs_pre_step(G1SdephsHandle* handle, const float* q_29,
                       const float* dq_29, const float* tau_est_29,
                       const float* quat_wxyz_4, const float* gyro_3,
                       const float* cmd_3, float dt, int advance_planner,
                       float* out_obs_129, float* out_ref_4) {
  return Guard([&] {
    auto& core = Handle(handle).core;
    auto& status = handle->status;
    status.prediction.valid = false;
    handle->policy_start.reset();
    if (!out_obs_129 || !out_ref_4) {
      throw std::invalid_argument("Null pre-step output buffer");
    }
    const g1_sdephs::RobotFeedback feedback{
        Read<g1_sdephs::kJointCount>(q_29),
        Read<g1_sdephs::kJointCount>(dq_29),
        Read<g1_sdephs::kJointCount>(tau_est_29),
        Read<4>(quat_wxyz_4),
        Read<3>(gyro_3),
        Read<3>(cmd_3)};
    status.state.fb = feedback;
    auto& prediction = status.prediction;
    const auto start = Clock::now();
    prediction.obs = core.PrePolicyStep(feedback, dt, advance_planner != 0);
    prediction.planner_ms = Milliseconds(Clock::now() - start).count();
    prediction.reference = core.reference();
    Write(prediction.obs, out_obs_129);
    Write(prediction.reference, out_ref_4);
    // The Python caller runs TorchScript between these two API calls.
    handle->policy_start = Clock::now();
  });
}

int g1_sdephs_post_step(G1SdephsHandle* handle, const float* raw_action_29,
                        int update_last_action, double now_s, const float* q_29,
                        const float* dq_29, float* out_q_des_29,
                        float* out_kp_29, float* out_kd_29, int* out_state) {
  return Guard([&] {
    const auto done = Clock::now();
    auto& core = Handle(handle).core;
    if (!out_q_des_29 || !out_kp_29 || !out_kd_29 || !out_state) {
      throw std::invalid_argument("Null post-step output buffer");
    }
    const auto q = Read<g1_sdephs::kJointCount>(q_29);
    const auto dq = Read<g1_sdephs::kJointCount>(dq_29);
    // Reject invalid feedback before committing action history.
    if (!std::isfinite(now_s)) throw std::invalid_argument("Invalid timestamp");
    for (std::size_t i = 0; i < q.size(); ++i) {
      if (!std::isfinite(q[i]) || !std::isfinite(dq[i])) {
        throw std::invalid_argument("Non-finite joint feedback");
      }
    }
    const auto raw = Read<g1_sdephs::kActionSize>(raw_action_29);
    core.PostPolicyStep(raw, update_last_action != 0);
    const auto target = core.ComputeControlTarget(now_s, q, dq);
    if (handle->policy_start) {
      auto& status = handle->status;
      status.time_s = now_s;
      ++status.state.tick;
      status.target = target;
      status.prediction.raw = raw;
      status.prediction.clipped = core.action_clipped();
      status.prediction.policy_ms =
          Milliseconds(done - *handle->policy_start).count();
      status.prediction.valid = true;
      handle->policy_start.reset();
    }
    Write(target.q_des, out_q_des_29);
    Write(target.kp, out_kp_29);
    Write(target.kd, out_kd_29);
    *out_state = static_cast<int>(target.state);
  });
}

}  // extern "C"
