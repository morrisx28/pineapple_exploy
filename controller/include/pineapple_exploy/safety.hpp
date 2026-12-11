#pragma once

#include <Eigen/Geometry>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "pineapple_exploy/config.hpp"
#include "pineapple_exploy/modes.hpp"
#include "pineapple_exploy/types.hpp"

namespace pineapple_exploy {

/// Conditions that force DAMP. The hardware interface has no command watchdog,
/// so these checks are the controller's only protection.
class Safety {
 public:
  Safety(const SafetyConfig& config, const std::vector<std::string>& joint_names,
         const std::vector<int>& motors);

  /// Why the robot must go to DAMP, or nothing. Only POLICY can trip.
  std::optional<std::string> check(Mode mode, const RobotSnapshot& snapshot,
                                   const Eigen::Quaterniond& base_quat, uint64_t now_us,
                                   const std::vector<JointCommand>& commands) const;

  /// Whether rt/lowstate is fresh enough to leave DAMP or PASSIVE.
  bool stateFresh(const RobotSnapshot& snapshot, uint64_t now_us) const;

 private:
  SafetyConfig config_;
  std::vector<std::string> names_;
  std::vector<int> motors_;
  std::vector<std::optional<std::array<double, 2>>> limits_;
};

}  // namespace pineapple_exploy
