#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "pineapple_exploy/config.hpp"
#include "pineapple_exploy/policy.hpp"
#include "pineapple_exploy/types.hpp"

namespace pineapple_exploy {

/// PASSIVE: no torque (startup). DAMP: damping only (e-stop and safety trips).
/// STAND: every joint blends to the policy's default pose, held with the gains
/// the policy trained with. POLICY: the exploy graph drives every joint.
///
/// A biped cannot balance in STAND: it is for the hung robot, and for lowering
/// it onto its feet right before POLICY.
enum class Mode { kPassive, kDamp, kStand, kPolicy };

const char* modeName(Mode mode);

/// Commands for every mode except POLICY.
class ModeMachine {
 public:
  /// `joint_names` and `motors` in config order. Every joint needs a default
  /// position and training gains in `meta`.
  ModeMachine(const ModesConfig& config, std::vector<std::string> joint_names,
              std::vector<int> motors, const DeployMetadata& meta);

  Mode mode() const { return mode_; }
  /// Switch mode; STAND blends from the pose in `snapshot`.
  void enter(Mode mode, const RobotSnapshot& snapshot, uint64_t now_us);
  /// Fixed-mode commands in config joint order. Not for POLICY.
  void commands(uint64_t now_us, std::vector<JointCommand>& out) const;

  /// STAND's target and gains per joint, in config order.
  const std::vector<double>& standPose() const { return stand_pose_; }
  const std::vector<double>& standKp() const { return stand_kp_; }
  const std::vector<double>& standKd() const { return stand_kd_; }

 private:
  ModesConfig config_;
  std::vector<std::string> names_;
  std::vector<int> motors_;
  std::vector<double> stand_pose_;
  std::vector<double> stand_kp_;
  std::vector<double> stand_kd_;
  std::vector<double> start_pose_;
  Mode mode_{Mode::kPassive};
  uint64_t entered_us_{0};
};

}  // namespace pineapple_exploy
