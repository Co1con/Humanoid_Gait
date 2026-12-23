// Reuse the exact same state checks, engine loader and log format in both tools.
#define G1_SDEPHS_SHARED_ONLY
#include "sdephs_comm_policy_test.cpp"
#undef G1_SDEPHS_SHARED_ONLY

#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>

#include "g1_sdephs/deploy_logger.hpp"

namespace {
using LowCmd = unitree_hg::msg::dds_::LowCmd_;
using Publisher = unitree::robot::ChannelPublisher<LowCmd>;
constexpr int kPolicyDecimation = 10;
constexpr auto kControlPeriod = 2ms;
static_assert(kControlDt == 0.002f && kPolicyDt == 0.02f);

struct Options {
  float max_vx = 1.0f;
  EffortSource effort = EffortSource::kVirtualPd;
  std::string log = "logs/sdephs_robot_deploy.csv";
};

Options ParseOptions(int argc, char* argv[]) {
  if (argc < 5 || std::string(argv[4]) != "--enable-sdephs-control") {
    throw std::invalid_argument(
        "Usage: sdephs_robot_deploy <network_interface> <engine_path> "
        "<weights_bin_path> --enable-sdephs-control [--max-vx <float>] "
        "[--effort-source virtual_pd|tau_est] [log_path]");
  }
  Options options;
  bool have_speed = false, have_effort = false;
  for (int i = 5; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--max-vx" && !have_speed && i + 1 < argc) {
      const std::string value = argv[++i];
      std::size_t end = 0;
      options.max_vx = std::stof(value, &end);
      if (end != value.size() || !std::isfinite(options.max_vx) ||
          options.max_vx <= 0 || options.max_vx > 2.0f) {
        throw std::invalid_argument("--max-vx must be in (0, 2] m/s");
      }
      have_speed = true;
    } else if (arg == "--effort-source" && !have_effort && i + 1 < argc) {
      const std::string value = argv[++i];
      if (value == "tau_est") options.effort = EffortSource::kMeasuredTauEst;
      else if (value != "virtual_pd") {
        throw std::invalid_argument("Expected virtual_pd or tau_est");
      }
      have_effort = true;
    } else if (i == argc - 1 && !arg.empty() && arg[0] != '-') {
      options.log = arg;
    } else {
      throw std::invalid_argument("Invalid or repeated argument: " + arg);
    }
  }
  return options;
}

volatile std::sig_atomic_t stop_requested = 0;
volatile std::sig_atomic_t exit_requested = 0;

void SignalHandler(int) {
  if (stop_requested) exit_requested = 1;
  stop_requested = 1;
}

bool ReleaseMotionService(std::uint64_t trips) {
  unitree::robot::b2::MotionSwitcherClient client;
  client.SetTimeout(5.0f);
  client.Init();
  std::string form, name;
  if (client.CheckMode(form, name) != 0) return false;
  if (name.empty()) return true;
  const auto s = ReadState();
  if (stop_requested || s.trips != trips || s.HealthFault(Clock::now())) return false;
  if (client.ReleaseMode() != 0) return false;
  std::this_thread::sleep_for(1s);
  return client.CheckMode(form, name) == 0 && name.empty();
}

std::array<float, 3> WalkingCommand(const Remote& r, float max_vx) {
  if (r.ly <= 0.05f || std::abs(r.lx) > 0.15f || std::abs(r.ry) > 0.15f) return {};
  const float vx = std::clamp(r.ly * max_vx, 0.0f, max_vx);
  const float wz = std::clamp(-r.rx * kMaxYawCommand, -kMaxYawCommand, kMaxYawCommand);
  return {vx, 0.0f, wz};
}

ControlTarget SafeTarget(OutputState state) {
  ControlTarget target;
  target.state = state;
  if (state == OutputState::kDamping) target.kd.fill(kOfficialDampingKd);
  return target;
}

void Publish(Publisher& publisher, std::uint8_t mode_machine, const ControlTarget& target) {
  LowCmd cmd{};
  cmd.mode_pr() = kRequiredModePr;
  cmd.mode_machine() = mode_machine;
  for (auto& motor : cmd.motor_cmd()) {
    motor.mode() = 1;
    motor.q() = 0;
    motor.dq() = 0;
    motor.kp() = 0;
    motor.kd() = target.state == OutputState::kDamping ? kOfficialDampingKd : 0;
    motor.tau() = 0;
  }
  for (std::size_t i = 0; i < kJointCount; ++i) {
    auto& motor = cmd.motor_cmd()[kPolicyToDds[i]];
    motor.q() = target.q_des[i];
    motor.kp() = target.kp[i];
    motor.kd() = target.kd[i];
  }
  cmd.crc() = Crc32(cmd);
  if (!publisher.Write(cmd)) throw std::runtime_error("LowCmd write failed");
}

// Construct after the subscriber, publisher and core so they remain live during
// unwinding. A fault during the damping stream forces zero for the rest of it.
struct SafeOutputExitGuard {
  Publisher& publisher;
  const ControllerCore& core;
  const bool& armed;
  const std::uint64_t& handled_trips;

  ~SafeOutputExitGuard() noexcept {
    if (!armed) return;
    bool damping = core.State() == OutputState::kDamping;
    bool failed = false;
    auto next = Clock::now();
    const auto end = next + 2s;
    do {
      try {
        const auto s = ReadState();
        damping = damping && !stop_requested && s.trips == handled_trips &&
                  !s.HealthFault(Clock::now());
        Publish(publisher, s.mode_machine, SafeTarget(
            damping ? OutputState::kDamping : OutputState::kEmergencyZeroTorque));
      } catch (...) {
        damping = false;
        failed = true;
      }
      SleepToNext(next, kControlPeriod);
    } while (Clock::now() < end);
    if (failed) std::cerr << "WARNING: safe output delivery failed during exit\n";
  }
};

void Run(const Options& options, ControllerCore& core, TensorRTPolicy& policy,
         DeployCsvLogger& log, Publisher& publisher) {
  bool armed = false;
  std::uint64_t handled_trips = 0;
  SafeOutputExitGuard guard{publisher, core, armed, handled_trips};
  std::string stop_reason;
  const auto latch = [&](const char* reason) {
    stop_requested = 1;
    if (core.State() == OutputState::kEmergencyZeroTorque) return;
    core.TriggerEstop();
    stop_reason = reason;  // Defer terminal I/O until after safe output.
  };
  const auto start = Clock::now();
  auto next = start, report = start, tilt_warning = start;
  LoopRate rate;
  double policy_start_s = 0;
  std::uint16_t previous = 0xffff;  // Held buttons at startup are not new presses.
  int phase = 0;
  Prediction prediction;
  auto previous_state = core.State();
  std::cout << "WAIT_ARM: no output. START prepares, A enables policy, SELECT stops,"
               " B recovers. Ctrl+C to latch, again to exit.\n"
            << "max_vx=" << options.max_vx << " effort_source="
            << (options.effort == EffortSource::kVirtualPd ? "virtual_pd" : "tau_est")
            << " log=" << options.log << '\n';

  while (!exit_requested) {
    auto s = ReadState();
    auto now = Clock::now();
    const auto* fault = s.HealthFault(now);
    const auto pressed = s.remote.buttons & ~previous;
    if (s.frames) previous = s.remote.buttons;

    // Faults and level-sensitive SELECT outrank all recovery/enable edges.
    if (s.trips != handled_trips || (s.frames && fault)) {
      latch(fault ? fault : s.last_trip);
    } else if (stop_requested && core.State() != OutputState::kEmergencyZeroTorque) {
      latch("signal");
    } else if (!fault && !(s.remote.buttons & kSelect)) {
      if (core.State() == OutputState::kEmergencyZeroTorque) {
        if ((pressed & kB) && !exit_requested) {
          stop_requested = 0;
          if (armed) core.RecoverToDamping();
          else core.Reset();  // No control authority before successful START.
          prediction = {};
        }
      } else if ((pressed & kStart) &&
                 (core.State() == OutputState::kWaitArm ||
                  core.State() == OutputState::kDamping)) {
        if (!armed) {
          if (!ReleaseMotionService(s.trips)) {
            throw std::runtime_error("START refused: cannot confirm motion service release");
          }
          armed = true;
          s = ReadState();
          now = next = Clock::now();
          previous = s.remote.buttons;
          if (stop_requested || s.trips != handled_trips || s.HealthFault(now)) {
            latch("interrupted or unhealthy during motion service release");
          }
        }
        if (!stop_requested) {
          core.StartMoveToDefault(Seconds(now - start), PolicyOrder(s.fb.q_dds));
        }
      } else if ((pressed & kA) && core.State() == OutputState::kHoldDefault) {
        policy_start_s = Seconds(now - start);
        core.StartPolicy(policy_start_s);
        phase = 0;  // First policy target must come from this activation.
      }
    }
    handled_trips = s.trips;

    const double now_s = Seconds(now - start);
    const bool update = phase == 0;
    phase = (phase + 1) % kPolicyDecimation;
    ControlTarget target = SafeTarget(core.State());
    if (update) prediction = {};
    if (!s.HealthFault(now) && core.State() != OutputState::kEmergencyZeroTorque) {
      try {
        const bool in_policy_control = core.State() == OutputState::kPolicyControl;
        if (in_policy_control && now_s - policy_start_s >= kPolicyBlendSeconds) {
          s.fb.command = WalkingCommand(s.remote, options.max_vx);
        }
        if (update) {
          const bool advance_planner = in_policy_control;
          prediction = Step(core, policy, s.fb, advance_planner, in_policy_control);
        }
        const auto q_policy = PolicyOrder(s.fb.q_dds);
        const auto dq_policy = PolicyOrder(s.fb.dq_dds);
        target = core.ComputeControlTarget(now_s, q_policy, dq_policy);
        if (!Finite(target.q_des) || !Finite(target.kp) || !Finite(target.kd) ||
            !Finite(target.tau_pd_sim)) throw std::runtime_error("non-finite target");
        if (armed && target.state != OutputState::kDamping && now >= tilt_warning) {
          const float z = ProjectedGravity(s.fb.quat_wxyz)[2];
          if (z > -0.75f) {
            float speed = 0;
            for (float v : dq_policy) speed = std::max(speed, std::abs(v));
            std::cerr << "Tilt warning: gravity_z=" << z << " max|dq|=" << speed
                      << " rad/s. Press SELECT if unsafe.\n";
            tilt_warning = now + 1s;
          }
        }
      } catch (const std::exception& e) {
        latch(e.what());
      }
    }

    if (armed) {
      // A sample can age out or a stop can arrive while inference is in flight.
      const auto check = ReadState();
      const auto send_time = Clock::now();
      if (core.State() != OutputState::kEmergencyZeroTorque &&
          (stop_requested || exit_requested || check.trips != handled_trips ||
           check.HealthFault(send_time) || s.HealthFault(send_time))) {
        latch(check.trips != handled_trips ? check.last_trip
                                           : "signal or stale state before publish");
      }
      if (core.State() == OutputState::kEmergencyZeroTorque) {
        target = SafeTarget(core.State());
        s.fb.command = {};
      }
      Publish(publisher, check.mode_machine, target);
    }
    if (!stop_reason.empty()) {
      PrintEventBanner("EMERGENCY_ZERO_TORQUE: " + stop_reason);
      std::cerr << "Release SELECT, check feedback and press B.\n";
      stop_reason.clear();
    }
    const double control_hz = rate.Update(now);
    const bool show_card = now >= report || previous_state != core.State();
    if ((update && s.frames) || show_card) {
      auto status = MakeStatus(s, prediction, target, now, now_s, control_hz);
      if (update && s.frames) log.Write(status);
      if (show_card) {
        status.effort = options.effort;
        status.max_vx = options.max_vx;
        status.target.state = core.State();
        PrintStatusCard(status);
        previous_state = core.State();
        report = now + 500ms;
      }
    }
    SleepToNext(next, kControlPeriod);
  }
}
}  // namespace

int main(int argc, char* argv[]) {
  try {
    const auto options = ParseOptions(argc, argv);
    std::signal(SIGINT, SignalHandler);
    std::signal(SIGTERM, SignalHandler);
    ControllerCore core(argv[3], options.max_vx, options.effort);
    TensorRTPolicy policy(argv[2]);
    DeployCsvLogger log(options.log);
    unitree::robot::ChannelFactory::Instance()->Init(0, argv[1]);
    unitree::robot::ChannelSubscriber<LowState> subscriber("rt/lowstate");
    subscriber.InitChannel(LowStateHandler, 1);
    Publisher publisher("rt/lowcmd");
    publisher.InitChannel();
    Run(options, core, policy, log, publisher);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Deployment failed: " << e.what() << '\n';
    return 1;
  }
}
