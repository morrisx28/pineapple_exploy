#include "pineapple_exploy/safety.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace pineapple_exploy {

Safety::Safety(const SafetyConfig& config, const std::vector<std::string>& joint_names,
               const std::vector<int>& motors)
    : config_(config), names_(joint_names), motors_(motors) {
  for (const auto& name : names_) {
    const auto it = config_.joint_limits.find(name);
    if (it == config_.joint_limits.end()) {
      limits_.emplace_back(std::nullopt);
    } else {
      limits_.emplace_back(it->second);
    }
  }
}

bool Safety::stateFresh(const RobotSnapshot& snapshot, uint64_t now_us) const {
  if (!config_.stale_state_enabled) return snapshot.valid;
  if (!snapshot.valid || now_us < snapshot.stamp_us) return snapshot.valid;
  return static_cast<double>(now_us - snapshot.stamp_us) <= config_.stale_state_ms * 1e3;
}

std::optional<std::string> Safety::check(Mode mode, const RobotSnapshot& snapshot,
                                         const Eigen::Quaterniond& base_quat,
                                         uint64_t now_us,
                                         const std::vector<JointCommand>& commands) const {
  // Only POLICY trips. SIT and STAND are operator-driven pose blends, used
  // while the robot hangs or is lowered; there the operator's e-stop rules.
  if (mode != Mode::kPolicy) return std::nullopt;

  std::ostringstream why;
  if (config_.stale_state_enabled && !stateFresh(snapshot, now_us)) {
    why << "rt/lowstate is stale ("
        << (snapshot.valid ? (now_us - snapshot.stamp_us) / 1000 : 0) << " ms)";
    return why.str();
  }

  for (size_t i = 0; config_.fault_enabled && i < commands.size(); ++i) {
    const auto& c = commands[i];
    if (!std::isfinite(c.q) || !std::isfinite(c.dq) || !std::isfinite(c.kp) ||
        !std::isfinite(c.kd) || !std::isfinite(c.tau)) {
      why << "non-finite command for " << names_[i];
      return why.str();
    }
  }

  if (config_.tilt_enabled && mode == Mode::kPolicy) {
    // z of the base's up axis in world; 1 when upright.
    const double up_z = base_quat.toRotationMatrix()(2, 2);
    const double tilt = std::acos(std::clamp(up_z, -1.0, 1.0));
    if (tilt > config_.max_tilt_rad) {
      why << "base tilt " << tilt << " rad exceeds " << config_.max_tilt_rad;
      return why.str();
    }
  }

  if (config_.joint_limit_enabled && mode == Mode::kPolicy) {
    for (size_t i = 0; i < names_.size(); ++i) {
      if (!limits_[i]) continue;
      const double q = snapshot.q[motors_[i]];
      const auto [lo, hi] = *limits_[i];
      if (q < lo - config_.joint_limit_margin || q > hi + config_.joint_limit_margin) {
        why << names_[i] << " at " << q << " rad is outside [" << lo << ", " << hi
            << "] by more than " << config_.joint_limit_margin;
        return why.str();
      }
    }
  }
  return std::nullopt;
}

}  // namespace pineapple_exploy
