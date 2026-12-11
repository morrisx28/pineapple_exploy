// Step-response metrics for the latency probe. No hardware access, so the math
// can be checked against synthetic data.
//
// The metrics and thresholds follow pineapple_hardware_interface's
// motor_step_probe (src/test/step_response.hpp), so the end-to-end numbers
// measured over DDS compare directly with its CAN-only numbers.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace pineapple_exploy {

/// One rt/lowstate frame of the tested joint, timed from the first step command.
struct StepSample {
  double t_ms;
  double q, dq, tau;
};

struct StepResult {
  double reply_ms = NAN;    ///< First rt/lowstate after the step command.
  double torque_ms = NAN;   ///< tau_est starts changing toward the step.
  double move_ms = NAN;     ///< q starts moving toward the step.
  double t50_ms = NAN;      ///< q reaches 50% of the step.
  double t90_ms = NAN;      ///< q reaches 90% of the step.
  double overshoot_pct = 0; ///< Peak beyond 100% of the step.
};

/// q_start / tau_start: the state just before the step (averaged).
/// tau_threshold / q_threshold: the change that counts as a reaction.
inline StepResult analyzeStep(const std::vector<StepSample>& samples, double q_start,
                              double tau_start, double q_target, double step,
                              double tau_threshold, double q_threshold) {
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
    if (std::isnan(r.move_ms) && dq > q_threshold) r.move_ms = s.t_ms;
    if (std::isnan(r.t50_ms) && progress >= 0.5) r.t50_ms = s.t_ms;
    if (std::isnan(r.t90_ms) && progress >= 0.9) r.t90_ms = s.t_ms;
    peak = std::max(peak, progress);
  }
  const double beyond = (peak - 1.0) * step;
  r.overshoot_pct = beyond > q_threshold ? beyond / step * 100.0 : 0.0;
  return r;
}

/// Mean and standard deviation of the last `count` values of a member.
template <typename Getter>
inline void tailMeanStd(const std::vector<StepSample>& samples, size_t count, Getter get,
                        double& mean, double& stddev) {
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

}  // namespace pineapple_exploy
