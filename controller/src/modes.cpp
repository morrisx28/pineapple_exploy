#include "pineapple_exploy/modes.hpp"

#include <cmath>
#include <optional>
#include <stdexcept>

namespace pineapple_exploy {
namespace {

std::optional<double> lookup(const std::vector<std::pair<std::string, double>>& values,
                             const std::string& name) {
  for (const auto& [key, value] : values) {
    if (key == name) return value;
  }
  return std::nullopt;
}

}  // namespace

const char* modeName(Mode mode) {
  switch (mode) {
    case Mode::kPassive: return "PASSIVE";
    case Mode::kDamp: return "DAMP";
    case Mode::kStand: return "STAND";
    case Mode::kPolicy: return "POLICY";
  }
  return "?";
}

ModeMachine::ModeMachine(const ModesConfig& config, std::vector<std::string> joint_names,
                         std::vector<int> motors, const DeployMetadata& meta)
    : config_(config), names_(std::move(joint_names)), motors_(std::move(motors)) {
  const size_t n = names_.size();
  stand_pose_.assign(n, 0.0);
  stand_kp_.assign(n, 0.0);
  stand_kd_.assign(n, 0.0);
  start_pose_.assign(n, 0.0);
  for (size_t i = 0; i < n; ++i) {
    const auto& name = names_[i];
    const auto pose = lookup(meta.default_joint_pos, name);
    const auto kp = lookup(meta.training_kp, name);
    const auto kd = lookup(meta.training_kd, name);
    if (!pose || !kp || !kd) {
      throw std::runtime_error("the policy has no default position or training gains for " +
                               name);
    }
    stand_pose_[i] = *pose;
    const auto kp_override = config_.stand_kp.find(name);
    const auto kd_override = config_.stand_kd.find(name);
    stand_kp_[i] = kp_override != config_.stand_kp.end() ? kp_override->second
                                                         : config_.stand_gain_scale * *kp;
    stand_kd_[i] = kd_override != config_.stand_kd.end() ? kd_override->second
                                                         : config_.stand_gain_scale * *kd;
  }
}

void ModeMachine::enter(Mode mode, const RobotSnapshot& snapshot, uint64_t now_us) {
  mode_ = mode;
  entered_us_ = now_us;
  for (size_t i = 0; i < names_.size(); ++i) start_pose_[i] = snapshot.q[motors_[i]];
}

void ModeMachine::commands(uint64_t now_us, std::vector<JointCommand>& out) const {
  out.assign(names_.size(), JointCommand{});
  const double t = static_cast<double>(now_us - entered_us_) * 1e-6;
  const double phase = std::tanh(t / config_.blend_time_constant);
  for (size_t i = 0; i < names_.size(); ++i) {
    auto& cmd = out[i];
    switch (mode_) {
      case Mode::kPassive:
        break;  // kp = kd = 0.
      case Mode::kDamp:
        cmd.kd = config_.damp_kd;
        break;
      case Mode::kStand:
        cmd.q = phase * stand_pose_[i] + (1.0 - phase) * start_pose_[i];
        cmd.kp = stand_kp_[i];
        cmd.kd = stand_kd_[i];
        break;
      case Mode::kPolicy:
        throw std::logic_error("POLICY commands come from the exploy controller");
    }
  }
}

}  // namespace pineapple_exploy
