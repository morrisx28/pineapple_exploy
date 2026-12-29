// pineapple_exploy_controller: run an exploy-exported policy on Pineapple V3.
//
// Talks to pineapple_hardware_interface (or pineapple_mujoco) over unitree_sdk2
// DDS. A single fixed-rate loop reads rt/lowstate, applies the operator's mode
// request, runs the exploy controller in POLICY (inference every 20 ms), checks
// safety and republishes rt/lowcmd every tick.

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <exploy/controller.hpp>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "pineapple_exploy/config.hpp"
#include "pineapple_exploy/csv_logger.hpp"
#include "pineapple_exploy/dds_link.hpp"
#include "pineapple_exploy/modes.hpp"
#include "pineapple_exploy/policy.hpp"
#include "pineapple_exploy/robot_state.hpp"
#include "pineapple_exploy/safety.hpp"
#include "pineapple_exploy/teleop.hpp"

#ifndef PINEAPPLE_EXPLOY_ROOT
#define PINEAPPLE_EXPLOY_ROOT "."
#endif

namespace pe = pineapple_exploy;
namespace ex = exploy::control;

namespace {

std::atomic<bool> g_stop{false};
void onSignal(int /*signal*/) { g_stop = true; }

struct Args {
  std::string root{PINEAPPLE_EXPLOY_ROOT};
  std::string config;
  std::optional<std::string> policy;
  std::optional<std::string> interface;
  std::optional<double> stale_ms;
  double duration_s{0.0};
  int bench_steps{0};
  bool terminal{true};
  std::string log_path;
  std::optional<Eigen::Vector3d> twist;
  std::optional<double> height;
  /// Scripted mode sequence: (mode, seconds) pairs, then quit.
  std::vector<std::pair<pe::ModeRequest, double>> sequence;
};

void usage() {
  std::cout <<
      R"(Usage: pineapple_exploy_controller [options]
  --config PATH        controller YAML (default: <root>/controller/config/pineapple_v3.yaml)
  --root PATH          pineapple_exploy checkout; relative policy paths resolve here
  --policy PATH        exploy ONNX (overrides the config)
  --interface NAME     DDS network interface (overrides the config): eth0, lo, wlan0
  --stale-ms MS        stale rt/lowstate limit (overrides the config; e.g. 200 over Wi-Fi)
  --duration S         quit after S seconds (default: run until 'q' or Ctrl-C)
  --command VX,VY,WZ   fixed twist instead of teleop sticks
  --height H           fixed base height command
  --sequence M:S,...   scripted modes, e.g. stand:4,policy:10,sit:4 (damp|sit|stand|policy)
  --log PATH           write a CSV row per control tick
  --no-terminal        do not read keys from the terminal
  --bench N            time N policy evaluations on a synthetic state; no DDS
)";
}

pe::ModeRequest parseMode(const std::string& name) {
  if (name == "damp") return pe::ModeRequest::kDamp;
  if (name == "sit") return pe::ModeRequest::kSit;
  if (name == "stand") return pe::ModeRequest::kStand;
  if (name == "policy") return pe::ModeRequest::kPolicy;
  throw std::runtime_error("unknown mode '" + name + "'");
}

std::vector<double> parseDoubles(const std::string& text) {
  std::vector<double> out;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) out.push_back(std::stod(item));
  return out;
}

Args parseArgs(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      usage();
      std::exit(0);
    } else if (a == "--root") {
      args.root = next();
    } else if (a == "--config") {
      args.config = next();
    } else if (a == "--policy") {
      args.policy = next();
    } else if (a == "--interface") {
      args.interface = next();
    } else if (a == "--stale-ms") {
      args.stale_ms = std::stod(next());
    } else if (a == "--duration") {
      args.duration_s = std::stod(next());
    } else if (a == "--bench") {
      args.bench_steps = std::stoi(next());
    } else if (a == "--no-terminal") {
      args.terminal = false;
    } else if (a == "--log") {
      args.log_path = next();
    } else if (a == "--command") {
      const auto v = parseDoubles(next());
      if (v.size() != 3) throw std::runtime_error("--command needs VX,VY,WZ");
      args.twist = Eigen::Vector3d(v[0], v[1], v[2]);
    } else if (a == "--height") {
      args.height = std::stod(next());
    } else if (a == "--sequence") {
      std::stringstream stream(next());
      std::string item;
      while (std::getline(stream, item, ',')) {
        const auto colon = item.find(':');
        if (colon == std::string::npos) throw std::runtime_error("--sequence needs MODE:SECONDS");
        args.sequence.emplace_back(parseMode(item.substr(0, colon)),
                                   std::stod(item.substr(colon + 1)));
      }
    } else {
      throw std::runtime_error("unknown option " + a);
    }
  }
  if (args.config.empty()) args.config = args.root + "/controller/config/pineapple_v3.yaml";
  return args;
}

void setRealtime(const pe::RealtimeConfig& rt) {
  if (rt.cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(rt.cpu, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) {
      std::cerr << "warning: cannot pin the control thread to CPU " << rt.cpu << "\n";
    }
  }
  if (rt.fifo_priority > 0) {
    sched_param param{};
    param.sched_priority = rt.fifo_priority;
    if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &param) != 0) {
      std::cerr << "warning: SCHED_FIFO " << rt.fifo_priority
                << " refused (needs root or CAP_SYS_NICE)\n";
    }
  }
}

void sleepUntilUs(uint64_t deadline_us) {
  const auto now = pe::nowUs();
  if (deadline_us > now) std::this_thread::sleep_for(std::chrono::microseconds(deadline_us - now));
}

double percentile(std::vector<double> values, double p) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  return values[static_cast<size_t>(p * static_cast<double>(values.size() - 1))];
}

/// Time policy evaluations on a synthetic standing state, without DDS.
int bench(ex::OnnxRLController& controller, pe::RobotState& state, pe::Teleop& teleop,
          const pe::DeployMetadata& meta, int steps) {
  pe::RobotSnapshot snap;
  for (const auto& [name, value] : meta.default_joint_pos) {
    if (const auto i = state.jointIndex(name)) snap.q[state.motorIndices()[*i]] = value;
  }
  snap.valid = true;
  state.setSnapshot(snap);
  teleop.setCommand(Eigen::Vector3d(0.5, 0.0, 0.0), 0.4);
  controller.reset();
  const auto period_us = static_cast<uint64_t>(1e6 / meta.update_rate);
  std::vector<double> ms;
  for (int i = 0; i < steps; ++i) {
    const auto start = std::chrono::steady_clock::now();
    if (!controller.update(static_cast<uint64_t>(i) * period_us + 1)) {
      std::cerr << "controller update failed at step " << i << "\n";
      return 1;
    }
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                     .count());
  }
  std::printf("bench: %d policy steps, update() p50 %.3f ms, p99 %.3f ms, max %.3f ms "
              "(budget %.1f ms); targets %s\n",
              steps, percentile(ms, 0.5), percentile(ms, 0.99), percentile(ms, 1.0),
              1e3 / meta.update_rate, state.targetsComplete() ? "complete" : "INCOMPLETE");
  return state.targetsComplete() ? 0 : 1;
}

void formatLogHeader(std::string& out, const pe::RobotState& state) {
  out += "t_s,mode,vx,vy,wz,height,qw,qx,qy,qz,gx,gy,gz";
  for (const auto& n : state.jointNames()) {
    for (const char* field : {"_q", "_dq", "_q_cmd", "_dq_cmd", "_kp", "_kd", "_tau_cmd"}) {
      out += ',';
      out += n;
      out += field;
    }
  }
  // Motor feedback goes after the 69 original columns so positional readers
  // of older logs still line up.
  for (const char* field : {"_tau_est", "_temp", "_err"}) {
    for (const auto& n : state.jointNames()) {
      out += ',';
      out += n;
      out += field;
    }
  }
  out += '\n';
}

/// v as std::ostream prints a double by default (%g, 6 digits), so rows match
/// the logs written before CsvLogger.
void appendNumber(std::string& out, double v) {
  char buf[32];
  const int n = std::snprintf(buf, sizeof(buf), "%g", v);
  out.append(buf, static_cast<size_t>(n));
}

void appendField(std::string& out, double v) {
  out += ',';
  appendNumber(out, v);
}

/// One CSV row in out. Formats into memory only: the control loop must not
/// touch the disk (see CsvLogger).
void formatLogRow(std::string& out, double t, pe::Mode mode, const pe::Teleop& teleop,
                  const pe::RobotState& state, const std::vector<pe::JointCommand>& cmds) {
  const auto& s = state.snapshot();
  const auto tw = teleop.twist();
  const auto q = state.baseQuat();
  const auto g = state.baseAngVel();
  appendNumber(out, t);
  out += ',';
  out += pe::modeName(mode);
  for (const double v : {tw.x(), tw.y(), tw.z(), teleop.height(), q.w(), q.x(), q.y(), q.z(),
                         g.x(), g.y(), g.z()}) {
    appendField(out, v);
  }
  for (size_t j = 0; j < cmds.size(); ++j) {
    const int m = state.motorIndices()[j];
    const auto& c = cmds[j];
    for (const double v : {s.q[m], s.dq[m], c.q, c.dq, c.kp, c.kd, c.tau}) appendField(out, v);
  }
  // Same order as formatLogHeader: tau_est for every joint, then temp, then err.
  const auto& motors = state.motorIndices();
  for (const int m : motors) appendField(out, s.tau[m]);
  for (const int m : motors) appendField(out, s.temperature[m]);
  for (const int m : motors) appendField(out, s.motor_mode[m]);
  out += '\n';
}

int run(const Args& args) {
  auto cfg = pe::loadConfig(args.config, args.root);
  if (args.policy) cfg.policy_path = *args.policy;
  if (args.interface) cfg.interface = *args.interface;
  if (args.stale_ms) cfg.safety.stale_state_ms = *args.stale_ms;

  pe::RobotState state(cfg);
  pe::Teleop teleop(cfg.teleop, args.terminal && args.bench_steps == 0);
  pe::NoOpDataCollection data_collection;
  ex::OnnxRLController controller(state, teleop, data_collection);
  if (!controller.create(cfg.policy_path)) {
    std::cerr << "cannot create the exploy controller from " << cfg.policy_path << "\n";
    return 1;
  }
  if (!controller.init(ex::DataCollectionMode::DISABLED)) {
    std::cerr << "cannot initialize the exploy controller\n";
    return 1;
  }
  const auto meta = pe::readDeployMetadata(cfg.policy_path);
  std::cout << "policy " << cfg.policy_path << "\n  task " << meta.task << ", "
            << meta.update_rate << " Hz\n  checkpoint " << meta.checkpoint << "\n";
  if (args.twist || args.height) {
    teleop.setCommand(args.twist.value_or(Eigen::Vector3d::Zero()),
                      args.height.value_or(cfg.teleop.height_init));
  }
  if (args.bench_steps > 0) return bench(controller, state, teleop, meta, args.bench_steps);

  pe::ModeMachine modes(cfg.modes, state.jointNames(), state.motorIndices(),
                        meta.default_joint_pos);
  pe::Safety safety(cfg.safety, state.jointNames(), state.motorIndices());
  std::cout << "auto DAMP: tilt " << (cfg.safety.tilt_enabled ? "on" : "OFF")
            << ", stale state " << (cfg.safety.stale_state_enabled ? "on" : "OFF")
            << ", joint limits " << (cfg.safety.joint_limit_enabled ? "on" : "OFF")
            << ", faults " << (cfg.safety.fault_enabled ? "on" : "OFF")
            << " (gamepad e-stop and Ctrl-C always damp)\n";

  std::cout << "DDS domain " << cfg.domain_id << " on " << cfg.interface << "\n";
  pe::DdsLink link(cfg.domain_id, cfg.interface);
  std::signal(SIGINT, onSignal);
  std::signal(SIGTERM, onSignal);
  if (args.twist) {
    std::cout << "fixed command; gamepad sticks are ignored\n";
  } else {
    teleop.start();
  }
  setRealtime(cfg.realtime);

  std::cout << "waiting for rt/lowstate ...\n";
  const auto wait_start = pe::nowUs();
  while (!link.latest().valid && !g_stop) {
    if (pe::nowUs() - wait_start > 5'000'000) {
      std::cerr << "no rt/lowstate within 5 s; is the hardware interface (or sim) running "
                   "on domain "
                << cfg.domain_id << ", interface " << cfg.interface << "?\n";
      return 1;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  std::cout << "rt/lowstate received; PASSIVE (no torque)\n";

  // Rows are queued in memory and written by the logger's own thread.
  std::unique_ptr<pe::CsvLogger> log;
  std::string row;
  row.reserve(4096);
  if (!args.log_path.empty()) {
    pe::CsvLogger::Options log_options;
    log_options.avoid_cpu = cfg.realtime.cpu;
    log = std::make_unique<pe::CsvLogger>(args.log_path, log_options);
    formatLogHeader(row, state);
    log->append(row);
  }

  const auto period_us = static_cast<uint64_t>(1e6 / cfg.loop_rate_hz);
  const auto start_us = pe::nowUs();
  uint64_t next_us = start_us;
  uint64_t next_status_us = start_us;
  size_t sequence_index = 0;
  uint64_t sequence_until_us = start_us;
  double max_update_ms = 0.0;
  std::vector<pe::JointCommand> commands;
  modes.enter(pe::Mode::kPassive, link.latest(), start_us);

  auto enterMode = [&](pe::ModeRequest request, const pe::RobotSnapshot& snap, uint64_t now) {
    const pe::Mode target = request == pe::ModeRequest::kDamp    ? pe::Mode::kDamp
                            : request == pe::ModeRequest::kSit   ? pe::Mode::kSit
                            : request == pe::ModeRequest::kStand ? pe::Mode::kStand
                                                                 : pe::Mode::kPolicy;
    if (target != pe::Mode::kDamp && !safety.stateFresh(snap, now)) {
      std::cout << "\nrefusing " << pe::modeName(target) << ": rt/lowstate is stale\n";
      return;
    }
    if (target == pe::Mode::kPolicy) {
      // Fresh history and zero last action, as at an episode reset.
      controller.reset();
      state.clearTargets();
    }
    modes.enter(target, snap, now);
    std::cout << "\nmode -> " << pe::modeName(target) << "\n";
  };

  while (!g_stop && !teleop.quitRequested()) {
    const uint64_t now = pe::nowUs();
    if (args.duration_s > 0 && now - start_us > args.duration_s * 1e6) break;
    const auto snap = link.latest();
    state.setSnapshot(snap);

    auto request = teleop.popModeRequest();
    if (!args.sequence.empty() && now >= sequence_until_us) {
      if (sequence_index == args.sequence.size()) break;
      request = args.sequence[sequence_index].first;
      sequence_until_us = now + static_cast<uint64_t>(args.sequence[sequence_index].second * 1e6);
      ++sequence_index;
    }
    if (request != pe::ModeRequest::kNone) enterMode(request, snap, now);

    std::optional<std::string> trip;
    if (modes.mode() == pe::Mode::kPolicy) {
      const auto t0 = std::chrono::steady_clock::now();
      const bool updated = controller.update(now);
      if (cfg.safety.fault_enabled && !updated) {
        trip = "exploy controller update failed";
      } else if (cfg.safety.fault_enabled && !state.targetsComplete()) {
        trip = "the policy did not write every joint target";
      }
      max_update_ms = std::max(
          max_update_ms,
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      commands = state.targets();
    } else {
      modes.commands(now, commands);
    }
    if (!trip) trip = safety.check(modes.mode(), snap, state.baseQuat(), now, commands);
    if (trip) {
      modes.enter(pe::Mode::kDamp, snap, now);
      modes.commands(now, commands);
      std::cout << "\nSAFETY: " << *trip << " -> DAMP. Request a mode to recover.\n";
      if (!args.sequence.empty()) {
        // A scripted run ends at its first trip, after the stop-time damping.
        sequence_index = args.sequence.size();
        sequence_until_us = now;
      }
    }
    link.publish(commands, state.motorIndices());
    if (log) {
      row.clear();
      formatLogRow(row, (now - start_us) * 1e-6, modes.mode(), teleop, state, commands);
      log->append(row);
    }

    if (now >= next_status_us) {
      next_status_us = now + 500'000;
      const auto tw = teleop.twist();
      const double up_z = state.baseQuat().toRotationMatrix()(2, 2);
      std::printf("\r[%7.2fs] %-7s vx %+.2f yaw %+.2f h %.3f | up_z %.3f | state age %4.1f ms | "
                  "update max %.2f ms   ",
                  (now - start_us) * 1e-6, pe::modeName(modes.mode()), tw.x(), tw.z(),
                  teleop.height(), up_z, (now - snap.stamp_us) * 1e-3, max_update_ms);
      std::fflush(stdout);
      max_update_ms = 0.0;
    }

    next_us += period_us;
    if (pe::nowUs() > next_us + period_us) next_us = pe::nowUs();  // Re-anchor, no burst.
    sleepUntilUs(next_us);
  }

  // Leave the motors damped, not holding the last command.
  std::cout << "\nstopping: DAMP for 1 s\n";
  modes.enter(pe::Mode::kDamp, link.latest(), pe::nowUs());
  const auto stop_until = pe::nowUs() + 1'000'000;
  while (pe::nowUs() < stop_until) {
    modes.commands(pe::nowUs(), commands);
    link.publish(commands, state.motorIndices());
    std::this_thread::sleep_for(std::chrono::microseconds(period_us));
  }
  teleop.stop();
  if (log) {
    log->close();
    if (log->dropped() > 0 || !log->ok()) {
      std::cerr << "log " << args.log_path << ": " << log->dropped() << " rows dropped"
                << (log->ok() ? "" : ", a write failed") << "\n";
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(parseArgs(argc, argv));
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
