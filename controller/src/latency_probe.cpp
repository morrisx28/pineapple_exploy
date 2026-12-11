// pineapple_exploy_latency_probe: end-to-end actuation latency on the robot.
//
// Measures how long a motor takes to act on a command through the same path the
// controller uses: rt/lowcmd over DDS -> pineapple_hardware_interface -> CAN ->
// motor -> feedback -> rt/lowstate (500 Hz) over DDS. Each joint in turn gets a
// small MIT position step while every joint holds its start position; times are
// taken from publishing the step to receiving rt/lowstate.
//
// The step, gains and thresholds match pineapple_hardware_interface's
// motor_step_probe, which measures the CAN + motor part alone (it owns the
// USB2CANFD, so the daemon must be stopped for it). The difference between the
// two is the cost of DDS, the daemon and its 500 Hz publishing.
//
// The tested joints move: hang the robot first.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "pineapple_exploy/config.hpp"
#include "pineapple_exploy/dds_link.hpp"
#include "pineapple_exploy/step_response.hpp"

#ifndef PINEAPPLE_EXPLOY_ROOT
#define PINEAPPLE_EXPLOY_ROOT "."
#endif

namespace pe = pineapple_exploy;

namespace {

constexpr double kHoldSeconds = 0.5;
constexpr double kTrialSeconds = 0.6;
constexpr size_t kBaselineFrames = 50;
constexpr double kRoomFactor = 1.5;    // Need this many steps of room before a limit.
constexpr double kAbortFactor = 3.0;   // Abort beyond this many steps from the hold.
constexpr uint8_t kMotorFault = 8;     // Damiao error nibble >= 8.
constexpr double kTrainDelayMaxMs = 15.0;  // V3 training: 0-3 physics steps of 5 ms.

std::atomic<bool> g_stop{false};
void onSignal(int /*signal*/) { g_stop = true; }

struct Options {
  std::string root{PINEAPPLE_EXPLOY_ROOT};
  std::string config;
  std::string interface{"eth0"};
  std::vector<std::string> joints;  // Empty: every joint in the config.
  double step{0.1};
  double kp{20.0};
  double kd{1.0};
  int trials{6};
  double rate_hz{500.0};
  double stale_ms{50.0};
  std::string csv;
};

void usage() {
  std::cout << R"(Usage: pineapple_exploy_latency_probe [options]
Times how long each motor takes to act on an MIT position step sent over DDS,
through pineapple_hardware_interface, as the controller sees it. Hang the robot.
  --interface NAME   DDS network interface (default eth0)
  --joint NAME       test only this joint (repeatable; default: all)
  --step RAD         step size, 0 < RAD <= 0.3 (default 0.1)
  --kp KP            position gain, 0 < KP <= 100 (default 20)
  --kd KD            damping gain, 0 <= KD <= 5 (default 1)
  --trials N         steps per joint, alternating out and back (default 6)
  --rate HZ          rt/lowcmd rate (default 500)
  --stale-ms MS      abort after no rt/lowstate for MS (default 50; e.g. 250 over Wi-Fi)
  --csv FILE         write every rt/lowstate frame of every trial
  --config PATH      controller YAML (motor map, joint limits)
  --root PATH        pineapple_exploy checkout
)";
}

Options parseArgs(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      usage();
      std::exit(0);
    } else if (a == "--interface") {
      o.interface = next();
    } else if (a == "--joint") {
      o.joints.push_back(next());
    } else if (a == "--step") {
      o.step = std::stod(next());
    } else if (a == "--kp") {
      o.kp = std::stod(next());
    } else if (a == "--kd") {
      o.kd = std::stod(next());
    } else if (a == "--trials") {
      o.trials = std::stoi(next());
    } else if (a == "--rate") {
      o.rate_hz = std::stod(next());
    } else if (a == "--stale-ms") {
      o.stale_ms = std::stod(next());
    } else if (a == "--csv") {
      o.csv = next();
    } else if (a == "--config") {
      o.config = next();
    } else if (a == "--root") {
      o.root = next();
    } else {
      throw std::runtime_error("unknown option " + a);
    }
  }
  if (!(o.step > 0 && o.step <= 0.3)) throw std::runtime_error("--step must be in (0, 0.3]");
  if (!(o.kp > 0 && o.kp <= 100)) throw std::runtime_error("--kp must be in (0, 100]");
  if (!(o.kd >= 0 && o.kd <= 5)) throw std::runtime_error("--kd must be in [0, 5]");
  if (o.trials < 1 || o.trials > 100) throw std::runtime_error("--trials must be 1-100");
  if (!(o.rate_hz >= 100 && o.rate_hz <= 1000)) throw std::runtime_error("--rate must be 100-1000");
  if (o.config.empty()) o.config = o.root + "/controller/config/pineapple_v3.yaml";
  return o;
}

/// Collects every rt/lowstate frame of one motor while recording.
class Recorder {
 public:
  void start(int motor, uint64_t t0_us) {
    std::lock_guard lock(mutex_);
    motor_ = motor;
    t0_us_ = t0_us;
    samples_.clear();
    recording_ = true;
  }
  std::vector<pe::StepSample> stop() {
    std::lock_guard lock(mutex_);
    recording_ = false;
    return std::move(samples_);
  }
  void onState(const pe::RobotSnapshot& s) {
    std::lock_guard lock(mutex_);
    if (!recording_ || s.stamp_us < t0_us_) return;
    samples_.push_back({static_cast<double>(s.stamp_us - t0_us_) * 1e-3, s.q[motor_], s.dq[motor_],
                        s.tau[motor_]});
  }

 private:
  std::mutex mutex_;
  bool recording_{false};
  int motor_{0};
  uint64_t t0_us_{0};
  std::vector<pe::StepSample> samples_;
};

struct Joint {
  std::string name;
  int motor;
  std::optional<std::array<double, 2>> limits;
};

struct Probe {
  const Options& o;
  pe::DdsLink& link;
  Recorder& recorder;
  std::vector<Joint> joints;
  std::vector<double> hold_q;  // Per joint, at start.
  std::vector<int> motors;

  /// Publish the hold for every joint and `target` for `tested`, for `seconds`.
  /// Returns an abort reason, or nothing.
  std::optional<std::string> run(size_t tested, double target, double seconds) {
    const auto period_us = static_cast<uint64_t>(1e6 / o.rate_hz);
    const uint64_t start = pe::nowUs();
    uint64_t next = start;
    std::vector<pe::JointCommand> cmds(joints.size());
    while (pe::nowUs() - start < seconds * 1e6) {
      if (g_stop) return "interrupted";
      for (size_t j = 0; j < joints.size(); ++j) {
        cmds[j] = {j == tested ? target : hold_q[j], 0.0, o.kp, o.kd, 0.0};
      }
      link.publish(cmds, motors);
      const auto snap = link.latest();
      const uint64_t now = pe::nowUs();
      if (now > snap.stamp_us && (now - snap.stamp_us) * 1e-3 > o.stale_ms) {
        return "no rt/lowstate for more than " + std::to_string(int(o.stale_ms)) + " ms";
      }
      for (size_t j = 0; j < joints.size(); ++j) {
        if (snap.motor_mode[joints[j].motor] >= kMotorFault) {
          return joints[j].name + " reported motor error " +
                 std::to_string(int(snap.motor_mode[joints[j].motor]));
        }
      }
      if (std::abs(snap.q[joints[tested].motor] - hold_q[tested]) > kAbortFactor * o.step) {
        return joints[tested].name + " moved more than " + std::to_string(kAbortFactor * o.step) +
               " rad from its hold position";
      }
      next += period_us;
      const auto t = pe::nowUs();
      if (next > t) std::this_thread::sleep_for(std::chrono::microseconds(next - t));
      else next = t;  // No burst after a slow cycle.
    }
    return std::nullopt;
  }

  /// Run a phase while recording the tested motor from its first command.
  std::optional<std::string> record(size_t tested, double target, double seconds,
                                    std::vector<pe::StepSample>& out) {
    recorder.start(joints[tested].motor, pe::nowUs());
    auto abort = run(tested, target, seconds);
    out = recorder.stop();
    return abort;
  }

  void damp(double seconds) {
    std::vector<pe::JointCommand> cmds(joints.size(), pe::JointCommand{0, 0, 0, 1.0, 0});
    const uint64_t until = pe::nowUs() + static_cast<uint64_t>(seconds * 1e6);
    while (pe::nowUs() < until) {
      link.publish(cmds, motors);
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  }
};

struct Summary {
  std::string name;
  std::string status{"ok"};
  std::vector<double> reply, torque, move, t50, t90;
};

double quantile(std::vector<double> v, double q) {
  v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return std::isnan(x); }), v.end());
  if (v.empty()) return NAN;
  std::sort(v.begin(), v.end());
  return v[static_cast<size_t>(std::round(q * static_cast<double>(v.size() - 1)))];
}

std::string fmt(double v) {
  if (std::isnan(v)) return "      -";
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%7.2f", v);
  return buf;
}

int run(const Options& o) {
  const auto cfg = pe::loadConfig(o.config, o.root);
  std::vector<std::pair<int, std::string>> by_motor;
  for (const auto& [name, motor] : cfg.motors) by_motor.emplace_back(motor, name);
  std::sort(by_motor.begin(), by_motor.end());

  pe::DdsLink link(cfg.domain_id, o.interface);
  Recorder recorder;
  link.setStateCallback([&recorder](const pe::RobotSnapshot& s) { recorder.onState(s); });
  std::signal(SIGINT, onSignal);
  std::signal(SIGTERM, onSignal);

  std::cout << "DDS domain " << cfg.domain_id << " on " << o.interface
            << "; waiting for rt/lowstate ...\n";
  const uint64_t wait_start = pe::nowUs();
  while (!link.latest().valid) {
    if (g_stop || pe::nowUs() - wait_start > 5'000'000) {
      std::cerr << "no rt/lowstate within 5 s; is pineapple_hardware_interface running?\n";
      return 1;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const auto first = link.latest();

  Probe probe{o, link, recorder, {}, {}, {}};
  for (const auto& [motor, name] : by_motor) {
    const auto it = cfg.safety.joint_limits.find(name);
    probe.joints.push_back(
        {name, motor,
         it == cfg.safety.joint_limits.end() ? std::nullopt
                                             : std::optional<std::array<double, 2>>(it->second)});
    probe.hold_q.push_back(first.q[motor]);
    probe.motors.push_back(motor);
  }
  std::vector<size_t> tested;
  for (size_t j = 0; j < probe.joints.size(); ++j) {
    if (o.joints.empty() ||
        std::find(o.joints.begin(), o.joints.end(), probe.joints[j].name) != o.joints.end()) {
      tested.push_back(j);
    }
  }
  if (tested.empty()) {
    std::cerr << "no such joint; the config has:";
    for (const auto& j : probe.joints) std::cerr << ' ' << j.name;
    std::cerr << '\n';
    return 1;
  }

  std::ofstream csv;
  if (!o.csv.empty()) {
    csv.open(o.csv);
    csv << "joint,trial,t_ms,q_cmd,q,dq,tau\n";
  }
  std::printf("step %.3f rad, kp %.1f, kd %.2f, rt/lowcmd %.0f Hz, %d trials per joint\n"
              "Times are from publishing the step to receiving rt/lowstate.\n",
              o.step, o.kp, o.kd, o.rate_hz, o.trials);

  std::vector<Summary> summaries;
  std::optional<std::string> abort;
  for (size_t j : tested) {
    Summary sum;
    sum.name = probe.joints[j].name;
    const double q_hold = probe.hold_q[j];

    std::vector<pe::StepSample> hold;
    if ((abort = probe.record(j, q_hold, kHoldSeconds, hold))) break;
    if (hold.size() < 10) {
      abort = "almost no rt/lowstate while holding " + sum.name;
      break;
    }
    double q_mean, q_std, tau_mean, tau_std;
    pe::tailMeanStd(hold, hold.size(), [](const pe::StepSample& s) { return s.q; }, q_mean, q_std);
    pe::tailMeanStd(hold, hold.size(), [](const pe::StepSample& s) { return s.tau; }, tau_mean,
                    tau_std);

    double sign = 1.0;
    if (const auto& lim = probe.joints[j].limits) {
      const double up = (*lim)[1] - q_hold;
      const double down = q_hold - (*lim)[0];
      sign = up >= down ? 1.0 : -1.0;
      if (std::max(up, down) < kRoomFactor * o.step) {
        sum.status = "skipped: too close to its joint limits";
        std::printf("\n%s: %s\n", sum.name.c_str(), sum.status.c_str());
        summaries.push_back(sum);
        continue;
      }
    }
    const double tau_threshold = std::max(4 * tau_std, 0.1 * o.kp * o.step);
    const double q_threshold = std::max(4 * q_std, 0.02 * o.step);
    std::printf("\n%s (motor %d): step %+.3f rad; noise q %.2f mrad, tau %.3f Nm -> "
                "thresholds q %.2f mrad, tau %.3f Nm\n",
                sum.name.c_str(), probe.joints[j].motor, sign * o.step, q_std * 1e3, tau_std,
                q_threshold * 1e3, tau_threshold);
    std::printf("%-5s %7s %7s %7s %7s %7s %7s %6s\n", "trial", "reply", "torque", "move", "t50",
                "t90", "over%", "frames");

    std::vector<pe::StepSample> previous = hold;
    for (int k = 0; k < o.trials && !abort; ++k) {
      const double target = k % 2 == 0 ? q_hold + sign * o.step : q_hold;
      double q_start, unused, tau_start;
      pe::tailMeanStd(previous, kBaselineFrames, [](const pe::StepSample& s) { return s.q; },
                      q_start, unused);
      pe::tailMeanStd(previous, kBaselineFrames, [](const pe::StepSample& s) { return s.tau; },
                      tau_start, unused);
      std::vector<pe::StepSample> samples;
      abort = probe.record(j, target, kTrialSeconds, samples);
      if (csv.is_open()) {
        for (const auto& s : samples) {
          csv << sum.name << ',' << k << ',' << s.t_ms << ',' << target << ',' << s.q << ','
              << s.dq << ',' << s.tau << '\n';
        }
      }
      if (abort) break;
      const auto r = pe::analyzeStep(samples, q_start, tau_start, target, o.step, tau_threshold,
                                     q_threshold);
      std::printf("%-5d %s %s %s %s %s %7.1f %6zu\n", k, fmt(r.reply_ms).c_str(),
                  fmt(r.torque_ms).c_str(), fmt(r.move_ms).c_str(), fmt(r.t50_ms).c_str(),
                  fmt(r.t90_ms).c_str(), r.overshoot_pct, samples.size());
      sum.reply.push_back(r.reply_ms);
      sum.torque.push_back(r.torque_ms);
      sum.move.push_back(r.move_ms);
      sum.t50.push_back(r.t50_ms);
      sum.t90.push_back(r.t90_ms);
      previous = std::move(samples);
    }
    if (abort) {
      sum.status = "aborted";
      summaries.push_back(sum);
      break;
    }
    // Settle back at the hold position before the next joint.
    if ((abort = probe.run(j, q_hold, 0.3))) break;
    summaries.push_back(sum);
  }

  probe.damp(1.0);
  if (abort) std::printf("\nABORTED: %s (motors damped)\n", abort->c_str());

  std::printf("\nSummary, ms from publishing the step (median / p90 / max over trials)\n");
  std::printf("%-15s %-23s %-23s %-23s %s\n", "joint", "torque", "move", "t90", "status");
  double worst_torque = 0;
  for (const auto& s : summaries) {
    auto cell = [](const std::vector<double>& v) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "%6.2f / %6.2f / %6.2f", quantile(v, 0.5), quantile(v, 0.9),
                    quantile(v, 1.0));
      return std::string(buf);
    };
    std::printf("%-15s %-23s %-23s %-23s %s\n", s.name.c_str(), cell(s.torque).c_str(),
                cell(s.move).c_str(), cell(s.t90).c_str(), s.status.c_str());
    const double m = quantile(s.torque, 1.0);
    if (!std::isnan(m)) worst_torque = std::max(worst_torque, m);
  }
  std::printf("\nWorst command-to-torque latency: %.2f ms. Training randomized actuator delay "
              "over 0-%.0f ms (0-3 physics steps of 5 ms); the policy also acts on a "
              "%.0f ms control period.\n",
              worst_torque, kTrainDelayMaxMs, 1e3 / 50.0);
  if (worst_torque > kTrainDelayMaxMs) {
    std::printf("WARNING: above the training range; consider a wider delay randomization.\n");
  }
  return abort ? 1 : 0;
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
