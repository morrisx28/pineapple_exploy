#include "pineapple_exploy/modes.hpp"

#include <cmath>
#include <stdexcept>

namespace pineapple_exploy {

const char* modeName(Mode mode) {
  switch (mode) {
    case Mode::kPassive: return "PASSIVE";
    case Mode::kDamp: return "DAMP";
    case Mode::kSit: return "SIT";
    case Mode::kStand: return "STAND";
    case Mode::kPolicy: return "POLICY";
  }
  return "?";
}

ModeMachine::ModeMachine(const ModesConfig& config, std::vector<std::string> joint_names,
                         std::vector<int> motors,
                         const std::vector<std::pair<std::string, double>>& stand_pose)
    : config_(config), names_(std::move(joint_names)), motors_(std::move(motors)) {
  const size_t n = names_.size();
  is_leg_.assign(n, false);
  sit_pose_.assign(n, 0.0);
  stand_pose_.assign(n, 0.0);
  start_pose_.assign(n, 0.0);
  for (size_t i = 0; i < n; ++i) {
    const auto sit = config_.sit_angles.find(names_[i]);
    if (sit != config_.sit_angles.end()) {
      is_leg_[i] = true;
      sit_pose_[i] = sit->second;
    }
    bool found = false;
    for (const auto& [name, value] : stand_pose) {
      if (name == names_[i]) {
        stand_pose_[i] = value;
        found = true;
      }
    }
    if (is_leg_[i] && !found) {
      throw std::runtime_error("the policy has no default position for leg " + names_[i]);
    }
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
      case Mode::kSit:
      case Mode::kStand:
        if (is_leg_[i]) {
          const double target = mode_ == Mode::kSit ? sit_pose_[i] : stand_pose_[i];
          cmd.q = phase * target + (1.0 - phase) * start_pose_[i];
          cmd.kp = config_.stand_kp;
          cmd.kd = config_.stand_kd;
        } else if (mode_ == Mode::kStand) {
          cmd.kd = config_.wheel_hold_kd;  // Hold the wheels while standing.
        }
        break;
      case Mode::kPolicy:
        throw std::logic_error("POLICY commands come from the exploy controller");
    }
  }
}

}  // namespace pineapple_exploy
