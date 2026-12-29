// cmd_torque_latency: command-to-torque latency of the motors, standalone.
//
// Times how long a motor takes to act on an MIT position command, through the
// path the controller uses:
//
//   rt/lowcmd (DDS) -> pineapple_hardware_interface -> CAN -> Damiao motor ->
//   MIT reply (tau) -> rt/lowstate (500 Hz, DDS)
//
// Every driven slot holds its start position while the tested motor gets a
// small position step; times run from the Write() that carries the step to the
// rt/lowstate frames that show the reaction. Each step waits a random 0-2 ms
// first, so its phase against the 500 Hz rt/lowstate spreads evenly over the
// trials.
//
// Depends on unitree_sdk2 only: no controller config and no pineapple_exploy
// code. The metrics and thresholds match pineapple_exploy_latency_probe and
// pineapple_hardware_interface's motor_step_probe, so the numbers compare
// directly.
//
// The tested motors move: hang the robot first.

#include <sched.h>
#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

namespace {

using LowCmd = unitree_go::msg::dds_::LowCmd_;
using LowState = unitree_go::msg::dds_::LowState_;

constexpr const char* kTopicLowCmd = "rt/lowcmd";
constexpr const char* kTopicLowState = "rt/lowstate";
constexpr int kMaxMotors = 20;              // Slots in rt/lowcmd and rt/lowstate.
constexpr double kBaselineSeconds = 0.5;    // Hold before the first step of a motor.
constexpr double kTrialSeconds = 0.6;       // Record this long after each step.
constexpr double kSettleSeconds = 0.3;      // Back at the hold before the next motor.
constexpr double kBaselineMs = 100.0;       // Last ms averaged for the pre-step state
                                            // (50 frames at 500 Hz, like latency_probe).
constexpr double kAbortFactor = 3.0;        // Abort beyond this many steps from the hold.
constexpr uint8_t kMotorFault = 8;          // Damiao error nibble >= 8.
constexpr uint64_t kPhaseJitterUs = 2000;   // Random wait before each step.

std::atomic<bool> g_stop{false};
void onSignal(int /*signal*/) { g_stop = true; }

uint64_t nowUs() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

// ---------------------------------------------------------------- options ---

struct Options {
  std::string interface{"eth0"};
  int domain{1};
  std::vector<int> motors;
  int num_motors{8};
  double step{0.1};
  double kp{20.0};
  double kd{1.0};
  double hold_kp{NAN};  // NAN: same as kp.
  double hold_kd{NAN};  // NAN: same as kd.
  int direction{0};     // 0: auto (toward q = 0), else +1 / -1.
  int trials{10};
  double rate_hz{500.0};
  double stale_ms{50.0};
  std::string csv;
  bool rt{false};
  bool yes{false};
};

void usage() {
  std::cout << R"(Usage: cmd_torque_latency --motor IDX [options]
Times how long a motor takes to act on an MIT position step sent on rt/lowcmd,
through pineapple_hardware_interface, until tau_est reacts on rt/lowstate.
Every slot below --num-motors holds its start position. Hang the robot.
  --motor IDX        motor slot to test (repeatable, required)
  --interface NAME   DDS network interface (default eth0; lo for a local sim)
  --domain ID        DDS domain (default 1)
  --num-motors N     slots the daemon drives; all of them hold (default 8)
  --step RAD         step size, 0 < RAD <= 0.3 (default 0.1)
  --kp KP            position gain of the tested motor, 0 < KP <= 100 (default 20)
  --kd KD            damping gain of the tested motor, 0 <= KD <= 5 (default 1)
  --hold-kp KP       position gain of the holding slots (default: --kp)
  --hold-kd KD       damping gain of the holding slots (default: --kd)
  --direction D      first step direction: auto (toward q = 0), +1 or -1 (default auto)
  --trials N         steps per motor, alternating out and back (default 10)
  --rate HZ          rt/lowcmd rate, 100-1000 (default 500)
  --stale-ms MS      abort after no rt/lowstate for MS (default 50; e.g. 250 over Wi-Fi)
  --csv FILE         write every rt/lowstate frame of every trial
  --rt               SCHED_FIFO 80 + mlockall (needs root or CAP_SYS_NICE)
  --yes              do not ask whether the robot is hung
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
    } else if (a == "--motor") {
      o.motors.push_back(std::stoi(next()));
    } else if (a == "--interface") {
      o.interface = next();
    } else if (a == "--domain") {
      o.domain = std::stoi(next());
    } else if (a == "--num-motors") {
      o.num_motors = std::stoi(next());
    } else if (a == "--step") {
      o.step = std::stod(next());
    } else if (a == "--kp") {
      o.kp = std::stod(next());
    } else if (a == "--kd") {
      o.kd = std::stod(next());
    } else if (a == "--hold-kp") {
      o.hold_kp = std::stod(next());
    } else if (a == "--hold-kd") {
      o.hold_kd = std::stod(next());
    } else if (a == "--direction") {
      const std::string d = next();
      if (d == "auto") o.direction = 0;
      else if (d == "+1" || d == "1" || d == "+") o.direction = 1;
      else if (d == "-1" || d == "-") o.direction = -1;
      else throw std::runtime_error("--direction must be auto, +1 or -1");
    } else if (a == "--trials") {
      o.trials = std::stoi(next());
    } else if (a == "--rate") {
      o.rate_hz = std::stod(next());
    } else if (a == "--stale-ms") {
      o.stale_ms = std::stod(next());
    } else if (a == "--csv") {
      o.csv = next();
    } else if (a == "--rt") {
      o.rt = true;
    } else if (a == "--yes") {
      o.yes = true;
    } else {
      throw std::runtime_error("unknown option " + a + " (see --help)");
    }
  }
  if (std::isnan(o.hold_kp)) o.hold_kp = o.kp;
  if (std::isnan(o.hold_kd)) o.hold_kd = o.kd;
  if (o.motors.empty()) throw std::runtime_error("give at least one --motor (see --help)");
  if (o.num_motors < 1 || o.num_motors > kMaxMotors)
    throw std::runtime_error("--num-motors must be 1-" + std::to_string(kMaxMotors));
  for (int m : o.motors) {
    if (m < 0 || m >= o.num_motors)
      throw std::runtime_error("--motor " + std::to_string(m) + " is outside 0-" +
                               std::to_string(o.num_motors - 1) + " (--num-motors)");
  }
  if (!(o.step > 0 && o.step <= 0.3)) throw std::runtime_error("--step must be in (0, 0.3]");
  if (!(o.kp > 0 && o.kp <= 100)) throw std::runtime_error("--kp must be in (0, 100]");
  if (!(o.kd >= 0 && o.kd <= 5)) throw std::runtime_error("--kd must be in [0, 5]");
  if (!(o.hold_kp >= 0 && o.hold_kp <= 100)) throw std::runtime_error("--hold-kp must be in [0, 100]");
  if (!(o.hold_kd >= 0 && o.hold_kd <= 5)) throw std::runtime_error("--hold-kd must be in [0, 5]");
  if (o.trials < 1 || o.trials > 100) throw std::runtime_error("--trials must be 1-100");
  if (!(o.rate_hz >= 100 && o.rate_hz <= 1000)) throw std::runtime_error("--rate must be 100-1000");
  if (!(o.stale_ms > 0)) throw std::runtime_error("--stale-ms must be > 0");
  return o;
}

// ---------------------------------------------------------------- metrics ---
// Same definitions as pineapple_exploy's step_response.hpp.

/// One rt/lowstate frame of the tested motor, timed from the step's Write().
struct Sample {
  double t_ms;
  double q, dq, tau;
  int err;
};

struct StepResult {
  double reply_ms = NAN;     ///< First rt/lowstate after the step.
  double torque_ms = NAN;    ///< tau_est starts changing toward the step.
  double tau50_ms = NAN;     ///< tau_est reaches 50% of the ideal MIT jump kp * step.
  double move_ms = NAN;      ///< q starts moving toward the step.
  double t90_ms = NAN;       ///< q reaches 90% of the step.
  double overshoot_pct = 0;  ///< Peak beyond 100% of the step.
};

StepResult analyzeStep(const std::vector<Sample>& samples, double q_start, double tau_start,
                       double q_target, double step, double kp, double tau_threshold,
                       double q_threshold) {
  StepResult r;
  if (samples.empty() || step <= 0) return r;
  const double sign = q_target >= q_start ? 1.0 : -1.0;
  r.reply_ms = samples.front().t_ms;
  double peak = 0;
  for (const auto& s : samples) {
    const double dtau = (s.tau - tau_start) * sign;
    const double dq = (s.q - q_start) * sign;
    const double progress = dq / step;
    if (std::isnan(r.torque_ms) && dtau > tau_threshold) r.torque_ms = s.t_ms;
    if (std::isnan(r.tau50_ms) && dtau >= 0.5 * kp * step) r.tau50_ms = s.t_ms;
    if (std::isnan(r.move_ms) && dq > q_threshold) r.move_ms = s.t_ms;
    if (std::isnan(r.t90_ms) && progress >= 0.9) r.t90_ms = s.t_ms;
    peak = std::max(peak, progress);
  }
  const double beyond = (peak - 1.0) * step;
  r.overshoot_pct = beyond > q_threshold ? beyond / step * 100.0 : 0.0;
  return r;
}

/// Mean and standard deviation of the last `count` values of a member.
template <typename Getter>
void tailMeanStd(const std::vector<Sample>& samples, size_t count, Getter get, double& mean,
                 double& stddev) {
  mean = NAN;
  stddev = NAN;
  if (samples.empty()) return;
  const size_t n = std::min(count, samples.size());
  double sum = 0, sum2 = 0;
  for (size_t i = samples.size() - n; i < samples.size(); ++i) {
    const double v = get(samples[i]);
    sum += v;
    sum2 += v * v;
  }
  mean = sum / static_cast<double>(n);
  stddev = std::sqrt(std::max(0.0, sum2 / static_cast<double>(n) - mean * mean));
}

/// How many samples fall in the last `window_ms`, whatever the feedback rate.
size_t framesInLast(const std::vector<Sample>& samples, double window_ms) {
  if (samples.empty()) return 0;
  const double from = samples.back().t_ms - window_ms;
  size_t n = 0;
  for (auto it = samples.rbegin(); it != samples.rend() && it->t_ms >= from; ++it) ++n;
  return n;
}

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

std::string cell(const std::vector<double>& v) {
  return fmt(quantile(v, 0.5)) + " /" + fmt(quantile(v, 0.9)) + " /" + fmt(quantile(v, 1.0));
}

// ------------------------------------------------------------------- DDS ---

struct Snapshot {
  std::array<double, kMaxMotors> q{};
  std::array<uint8_t, kMaxMotors> err{};
  uint64_t stamp_us{0};
  bool valid{false};
};

/// rt/lowcmd out, rt/lowstate in, and a recorder for one motor's frames.
class Link {
 public:
  Link(int domain, const std::string& interface) {
    unitree::robot::ChannelFactory::Instance()->Init(domain, interface);
    publisher_ = std::make_shared<unitree::robot::ChannelPublisher<LowCmd>>(kTopicLowCmd);
    publisher_->InitChannel();
    subscriber_ = std::make_shared<unitree::robot::ChannelSubscriber<LowState>>(kTopicLowState);
    subscriber_->InitChannel([this](const void* msg) { onLowState(msg); }, 1);
    // Same header as pineapple_rl_deploy and pineapple_exploy; the hardware
    // interface reads only q, dq, kp, kd and tau (and ignores crc).
    cmd_.head()[0] = 0xFE;
    cmd_.head()[1] = 0xEF;
    cmd_.level_flag() = 0xFF;
    for (auto& m : cmd_.motor_cmd()) m.mode() = 0x01;
  }

  /// MIT command for slots [0, n); the rest get all zeros.
  void publish(int n, const std::array<double, kMaxMotors>& q,
               const std::array<double, kMaxMotors>& kp,
               const std::array<double, kMaxMotors>& kd) {
    auto& out = cmd_.motor_cmd();
    for (int i = 0; i < kMaxMotors; ++i) {
      auto& m = out[i];
      const bool on = i < n;
      m.q() = on ? static_cast<float>(q[i]) : 0.0F;
      m.dq() = 0.0F;
      m.kp() = on ? static_cast<float>(kp[i]) : 0.0F;
      m.kd() = on ? static_cast<float>(kd[i]) : 0.0F;
      m.tau() = 0.0F;
    }
    publisher_->Write(cmd_);
  }

  Snapshot latest() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return latest_;
  }

  /// Record `motor` from now on; returns t0. Call right before the Write().
  uint64_t startRecording(int motor) {
    std::lock_guard<std::mutex> lock(mutex_);
    rec_motor_ = motor;
    rec_t0_us_ = nowUs();
    rec_.clear();
    recording_ = true;
    return rec_t0_us_;
  }

  std::vector<Sample> stopRecording() {
    std::lock_guard<std::mutex> lock(mutex_);
    recording_ = false;
    return std::move(rec_);
  }

 private:
  void onLowState(const void* message) {
    const uint64_t stamp = nowUs();  // First thing: receive time on the steady clock.
    const auto& msg = *static_cast<const LowState*>(message);
    std::lock_guard<std::mutex> lock(mutex_);
    for (int i = 0; i < kMaxMotors; ++i) {
      latest_.q[i] = msg.motor_state()[i].q();
      latest_.err[i] = msg.motor_state()[i].mode();
    }
    latest_.stamp_us = stamp;
    latest_.valid = true;
    if (recording_ && stamp >= rec_t0_us_) {
      const auto& m = msg.motor_state()[rec_motor_];
      rec_.push_back({static_cast<double>(stamp - rec_t0_us_) * 1e-3, m.q(), m.dq(), m.tau_est(),
                      static_cast<int>(m.mode())});
    }
  }

  unitree::robot::ChannelPublisherPtr<LowCmd> publisher_;
  unitree::robot::ChannelSubscriberPtr<LowState> subscriber_;
  LowCmd cmd_{};
  mutable std::mutex mutex_;
  Snapshot latest_;
  bool recording_{false};
  int rec_motor_{0};
  uint64_t rec_t0_us_{0};
  std::vector<Sample> rec_;
};

// ------------------------------------------------------------------ test ---

struct Tester {
  const Options& o;
  Link& link;
  std::array<double, kMaxMotors> hold_q{};

  /// Every slot holds; `tested` goes to `target` with the test gains. When
  /// `record`, recording of `tested` starts right before the first Write().
  /// Returns an abort reason, or nothing.
  std::optional<std::string> drive(int tested, double target, double seconds, bool record) {
    std::array<double, kMaxMotors> q = hold_q, kp{}, kd{};
    kp.fill(o.hold_kp);
    kd.fill(o.hold_kd);
    q[tested] = target;
    kp[tested] = o.kp;
    kd[tested] = o.kd;

    const auto period_us = static_cast<uint64_t>(1e6 / o.rate_hz);
    const uint64_t start = nowUs();
    uint64_t next = start;
    bool first = true;
    while (static_cast<double>(nowUs() - start) < seconds * 1e6) {
      if (g_stop) return std::string("interrupted");
      if (first && record) link.startRecording(tested);
      link.publish(o.num_motors, q, kp, kd);
      first = false;

      const auto snap = link.latest();
      const uint64_t now = nowUs();
      if (now > snap.stamp_us && static_cast<double>(now - snap.stamp_us) * 1e-3 > o.stale_ms) {
        return "no rt/lowstate for more than " + std::to_string(static_cast<int>(o.stale_ms)) +
               " ms";
      }
      for (int i = 0; i < o.num_motors; ++i) {
        if (snap.err[i] >= kMotorFault) {
          return "motor " + std::to_string(i) + " reported error " +
                 std::to_string(static_cast<int>(snap.err[i]));
        }
      }
      if (std::abs(snap.q[tested] - hold_q[tested]) > kAbortFactor * o.step) {
        return "motor " + std::to_string(tested) + " moved more than " +
               std::to_string(kAbortFactor * o.step) + " rad from its hold position";
      }

      next += period_us;
      const uint64_t t = nowUs();
      if (next > t) std::this_thread::sleep_for(std::chrono::microseconds(next - t));
      else next = t;  // No burst after a slow cycle.
    }
    return std::nullopt;
  }

  std::optional<std::string> record(int tested, double target, double seconds,
                                    std::vector<Sample>& out) {
    auto abort = drive(tested, target, seconds, true);
    out = link.stopRecording();
    return abort;
  }

  /// kp 0, kd 1 on every driven slot. Ignores g_stop on purpose.
  void damp(double seconds) {
    std::array<double, kMaxMotors> q{}, kp{}, kd{};
    kd.fill(1.0);
    const uint64_t until = nowUs() + static_cast<uint64_t>(seconds * 1e6);
    while (nowUs() < until) {
      link.publish(o.num_motors, q, kp, kd);
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  }
};

struct Summary {
  int motor{0};
  std::string status{"ok"};
  std::vector<double> reply, torque, tau50, move, t90;
};

void setupRealtime() {
  sched_param sp{};
  sp.sched_priority = 80;
  if (sched_setscheduler(0, SCHED_FIFO, &sp) != 0) {
    std::fprintf(stderr, "warning: SCHED_FIFO failed (%s); running without it\n",
                 std::strerror(errno));
  }
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
    std::fprintf(stderr, "warning: mlockall failed (%s)\n", std::strerror(errno));
  }
}

int run(const Options& o) {
  // Before the DDS threads exist, so they inherit the policy.
  if (o.rt) setupRealtime();

  Link link(o.domain, o.interface);
  std::signal(SIGINT, onSignal);
  std::signal(SIGTERM, onSignal);

  std::printf("DDS domain %d on %s; waiting for rt/lowstate ...\n", o.domain, o.interface.c_str());
  const uint64_t wait_start = nowUs();
  while (!link.latest().valid) {
    if (g_stop || nowUs() - wait_start > 5'000'000) {
      std::fprintf(stderr, "no rt/lowstate within 5 s; is pineapple_hardware_interface running?\n");
      return 1;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  {
    const auto s = link.latest();
    std::printf("Start positions (rad):");
    for (int i = 0; i < o.num_motors; ++i) std::printf(" [%d] %+.3f", i, s.q[i]);
    std::printf("\n");
  }
  if (!o.yes) {
    std::printf("The tested motors will move and every slot 0-%d will hold. Is the robot hung? "
                "[y/N] ",
                o.num_motors - 1);
    std::fflush(stdout);
    std::string answer;
    std::getline(std::cin, answer);
    if (answer != "y" && answer != "Y" && answer != "yes") {
      std::printf("aborted; nothing was sent\n");
      return 1;
    }
  }

  Tester tester{o, link, {}};
  {
    const auto s = link.latest();  // Latch after the prompt, in case anything moved.
    for (int i = 0; i < o.num_motors; ++i) tester.hold_q[i] = s.q[i];
  }

  std::ofstream csv;
  if (!o.csv.empty()) {
    csv.open(o.csv);
    if (!csv) throw std::runtime_error("cannot write " + o.csv);
    csv << "motor,trial,t_ms,q_cmd,q,dq,tau,err\n";
  }
  std::printf("step %.3f rad, kp %.1f, kd %.2f (hold kp %.1f, kd %.2f), rt/lowcmd %.0f Hz, "
              "%d trials per motor\n"
              "Times are ms from the Write() of the step to receiving rt/lowstate.\n",
              o.step, o.kp, o.kd, o.hold_kp, o.hold_kd, o.rate_hz, o.trials);

  std::mt19937 rng{std::random_device{}()};
  std::uniform_int_distribution<uint64_t> jitter(0, kPhaseJitterUs);
  std::vector<Summary> summaries;
  std::vector<double> periods_ms;
  std::optional<std::string> abort;

  for (int m : o.motors) {
    Summary sum;
    sum.motor = m;
    const double q_hold = tester.hold_q[m];

    std::vector<Sample> hold;
    if ((abort = tester.record(m, q_hold, kBaselineSeconds, hold))) break;
    if (hold.size() < 10) {
      abort = "almost no rt/lowstate while holding motor " + std::to_string(m);
      break;
    }
    double q_mean, q_std, tau_mean, tau_std;
    tailMeanStd(hold, hold.size(), [](const Sample& s) { return s.q; }, q_mean, q_std);
    tailMeanStd(hold, hold.size(), [](const Sample& s) { return s.tau; }, tau_mean, tau_std);
    std::vector<double> dt;
    for (size_t i = 1; i < hold.size(); ++i) dt.push_back(hold[i].t_ms - hold[i - 1].t_ms);
    periods_ms.insert(periods_ms.end(), dt.begin(), dt.end());

    const double sign = o.direction != 0 ? o.direction : (q_hold > 0 ? -1.0 : 1.0);
    const double tau_threshold = std::max(4 * tau_std, 0.1 * o.kp * o.step);
    const double q_threshold = std::max(4 * q_std, 0.02 * o.step);
    std::printf("\nmotor %d: hold %+.3f rad, step %+.3f rad; rt/lowstate period mean %.2f / "
                "p99 %.2f / max %.2f ms\n"
                "  noise q %.2f mrad, tau %.3f Nm -> thresholds q %.2f mrad, tau %.3f Nm "
                "(ideal jump kp*step %.2f Nm)\n",
                m, q_hold, sign * o.step, quantile(dt, 0.5), quantile(dt, 0.99),
                quantile(dt, 1.0), q_std * 1e3, tau_std, q_threshold * 1e3, tau_threshold,
                o.kp * o.step);
    std::printf("%-5s %7s %7s %7s %7s %7s %7s %6s\n", "trial", "reply", "torque", "tau50", "move",
                "t90", "over%", "frames");

    std::vector<Sample> previous = hold;
    for (int k = 0; k < o.trials && !abort; ++k) {
      const double target = k % 2 == 0 ? q_hold + sign * o.step : q_hold;
      double q_start, tau_start, unused;
      const size_t tail = framesInLast(previous, kBaselineMs);
      tailMeanStd(previous, tail, [](const Sample& s) { return s.q; }, q_start, unused);
      tailMeanStd(previous, tail, [](const Sample& s) { return s.tau; }, tau_start,
                  unused);
      // Random phase against the 500 Hz rt/lowstate.
      std::this_thread::sleep_for(std::chrono::microseconds(jitter(rng)));
      std::vector<Sample> samples;
      abort = tester.record(m, target, kTrialSeconds, samples);
      if (csv.is_open()) {
        for (const auto& s : samples) {
          csv << m << ',' << k << ',' << s.t_ms << ',' << target << ',' << s.q << ',' << s.dq
              << ',' << s.tau << ',' << s.err << '\n';
        }
      }
      if (abort) break;
      const auto r = analyzeStep(samples, q_start, tau_start, target, o.step, o.kp, tau_threshold,
                                 q_threshold);
      std::printf("%-5d %s %s %s %s %s %7.1f %6zu\n", k, fmt(r.reply_ms).c_str(),
                  fmt(r.torque_ms).c_str(), fmt(r.tau50_ms).c_str(), fmt(r.move_ms).c_str(),
                  fmt(r.t90_ms).c_str(), r.overshoot_pct, samples.size());
      sum.reply.push_back(r.reply_ms);
      sum.torque.push_back(r.torque_ms);
      sum.tau50.push_back(r.tau50_ms);
      sum.move.push_back(r.move_ms);
      sum.t90.push_back(r.t90_ms);
      previous = std::move(samples);
    }
    if (abort) {
      sum.status = "aborted";
      summaries.push_back(sum);
      break;
    }
    if ((abort = tester.drive(m, q_hold, kSettleSeconds, false))) {
      sum.status = "aborted while settling";
      summaries.push_back(sum);
      break;
    }
    summaries.push_back(sum);
  }

  tester.damp(1.0);
  if (abort) std::printf("\nABORTED: %s (motors damped)\n", abort->c_str());

  std::printf("\nSummary, ms from the step's Write() (median / p90 / max over trials)\n");
  std::printf("%-5s %-25s %-25s %-25s %-25s %s\n", "motor", "reply", "torque", "tau50", "t90",
              "status");
  double worst_torque = NAN;
  for (const auto& s : summaries) {
    std::printf("%-5d %-25s %-25s %-25s %-25s %s\n", s.motor, cell(s.reply).c_str(),
                cell(s.torque).c_str(), cell(s.tau50).c_str(), cell(s.t90).c_str(),
                s.status.c_str());
    const double w = quantile(s.torque, 1.0);
    if (!std::isnan(w)) worst_torque = std::isnan(worst_torque) ? w : std::max(worst_torque, w);
  }
  const double period = quantile(periods_ms, 0.5);
  if (std::isnan(worst_torque)) {
    std::printf("\nNo torque reaction was detected.\n");
  } else {
    std::printf("\nWorst command-to-torque latency: %.2f ms. rt/lowstate arrives every %.2f ms, "
                "so each time includes up to one period of feedback quantization (%.2f ms on "
                "average).\n",
                worst_torque, period, period / 2);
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
