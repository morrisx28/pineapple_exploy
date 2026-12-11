#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "pineapple_exploy/config.hpp"
#include "pineapple_exploy/types.hpp"

namespace pineapple_exploy {

/// PASSIVE: no torque (startup). DAMP: damping only (e-stop and safety trips).
/// SIT / STAND: legs blend to the sit pose or the policy's default pose.
/// POLICY: the exploy graph drives every joint.
enum class Mode { kPassive, kDamp, kSit, kStand, kPolicy };

const char* modeName(Mode mode);

/// Commands for every mode except POLICY, ported from pineapple_rl_deploy's
/// mjlab_deploy.py. Joints with a sit angle are legs; the others are wheels.
class ModeMachine {
 public:
  /// `joint_names` and `motors` in config order; `stand_pose` per joint name.
  ModeMachine(const ModesConfig& config, std::vector<std::string> joint_names,
              std::vector<int> motors, const std::vector<std::pair<std::string, double>>& stand_pose);

  Mode mode() const { return mode_; }
  /// Switch mode; SIT and STAND blend from the pose in `snapshot`.
  void enter(Mode mode, const RobotSnapshot& snapshot, uint64_t now_us);
  /// Fixed-mode commands in config joint order. Not for POLICY.
  void commands(uint64_t now_us, std::vector<JointCommand>& out) const;

  bool isLeg(size_t joint) const { return is_leg_[joint]; }

 private:
  ModesConfig config_;
  std::vector<std::string> names_;
  std::vector<int> motors_;
  std::vector<bool> is_leg_;
  std::vector<double> sit_pose_;
  std::vector<double> stand_pose_;
  std::vector<double> start_pose_;
  Mode mode_{Mode::kPassive};
  uint64_t entered_us_{0};
};

}  // namespace pineapple_exploy
