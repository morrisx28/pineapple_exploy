#pragma once

#include <exploy/state_interface.hpp>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "pineapple_exploy/config.hpp"
#include "pineapple_exploy/types.hpp"

namespace pineapple_exploy {

/// exploy's view of the robot: the latest rt/lowstate in, joint targets out.
///
/// Joints are addressed by their ONNX names through the config's motor map.
/// The base orientation and angular velocity come from the IMU, rotated into
/// base_link by the configured `imu_to_base`. The policy's own IMU inputs
/// (`sensor.imu.<name>.ang_vel_b_rt_w_in_b`, RPO's gyro) read the same base
/// angular velocity: in training the IMU site sits at the base_link origin,
/// unrotated. Every target exploy writes lands in `targets()`, one JointCommand
/// per configured joint.
class RobotState : public exploy::control::RobotStateInterface {
 public:
  explicit RobotState(const Config& config);

  /// Use this state for the next controller update.
  void setSnapshot(const RobotSnapshot& snapshot) { snapshot_ = snapshot; }
  const RobotSnapshot& snapshot() const { return snapshot_; }

  /// Joint names in config order, and their motor indices.
  const std::vector<std::string>& jointNames() const { return names_; }
  const std::vector<int>& motorIndices() const { return motors_; }
  std::optional<size_t> jointIndex(const std::string& name) const;

  /// Targets in config joint order, as last written by exploy.
  const std::vector<JointCommand>& targets() const { return targets_; }
  /// Whether exploy has written a target to every joint since `clearTargets`.
  bool targetsComplete() const;
  void clearTargets();

  /// Base orientation in world and angular velocity in base_link.
  Eigen::Quaterniond baseQuat() const;
  Eigen::Vector3d baseAngVel() const;

  bool initBaseQuatW(const exploy::control::BaseQuatWInfo& info) override;
  std::optional<exploy::control::Quaternion> baseQuatW(
      const exploy::control::BaseQuatWInfo& info) const override;
  bool initBaseAngVelB(const exploy::control::BaseAngVelBInfo& info) override;
  std::optional<exploy::control::AngularVelocity> baseAngVelB(
      const exploy::control::BaseAngVelBInfo& info) const override;

  bool initImuAngularVelocityImu(const exploy::control::ImuAngularVelocityImuInfo& info) override;
  std::optional<exploy::control::AngularVelocity> imuAngularVelocityImu(
      const exploy::control::ImuAngularVelocityImuInfo& info) const override;

  bool initJointPosition(const exploy::control::JointPositionInfo& info) override;
  bool initJointVelocity(const exploy::control::JointVelocityInfo& info) override;
  bool initJointOutput(const exploy::control::JointOutputInfo& info) override;
  std::optional<double> jointPosition(
      const exploy::control::JointPositionInfo& info) const override;
  std::optional<double> jointVelocity(
      const exploy::control::JointVelocityInfo& info) const override;

  bool setJointPosition(const exploy::control::SetJointPositionInfo& info) override;
  bool setJointVelocity(const exploy::control::SetJointVelocityInfo& info) override;
  bool setJointEffort(const exploy::control::SetJointEffortInfo& info) override;
  bool setJointPGain(const exploy::control::SetJointPGainInfo& info) override;
  bool setJointDGain(const exploy::control::SetJointDGainInfo& info) override;

 private:
  JointCommand* target(const std::string& articulation, const std::string& joint);

  std::vector<std::string> names_;
  std::vector<int> motors_;
  std::unordered_map<std::string, size_t> index_;
  Eigen::Quaterniond imu_to_base_;
  RobotSnapshot snapshot_;
  std::vector<JointCommand> targets_;
  std::vector<bool> written_;
};

}  // namespace pineapple_exploy
