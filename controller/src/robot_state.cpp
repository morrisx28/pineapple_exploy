#include "pineapple_exploy/robot_state.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace pineapple_exploy {
namespace {

constexpr const char* kRobot = "robot";

bool knownArticulation(const std::string& name) {
  if (name == kRobot) return true;
  std::cerr << "[robot_state] unknown articulation '" << name << "'\n";
  return false;
}

}  // namespace

RobotState::RobotState(const Config& config) : imu_to_base_(config.imu_to_base) {
  for (const auto& [name, motor] : config.motors) {
    if (motor < 0 || motor >= kMaxMotors) {
      throw std::runtime_error("motor index out of range for " + name);
    }
    index_[name] = names_.size();
    names_.push_back(name);
    motors_.push_back(motor);
  }
  targets_.resize(names_.size());
  written_.assign(names_.size(), false);
}

std::optional<size_t> RobotState::jointIndex(const std::string& name) const {
  const auto it = index_.find(name);
  if (it == index_.end()) return std::nullopt;
  return it->second;
}

bool RobotState::targetsComplete() const {
  return std::all_of(written_.begin(), written_.end(), [](bool w) { return w; });
}

void RobotState::clearTargets() {
  std::fill(written_.begin(), written_.end(), false);
}

Eigen::Quaterniond RobotState::baseQuat() const {
  // q_WB = q_WI * q_IB, with q_IB the inverse of the IMU-to-base rotation.
  return (snapshot_.imu_quat * imu_to_base_.conjugate()).normalized();
}

Eigen::Vector3d RobotState::baseAngVel() const { return imu_to_base_ * snapshot_.imu_gyro; }

bool RobotState::initBaseQuatW(const exploy::control::BaseQuatWInfo& info) {
  return knownArticulation(info.articulation_name);
}

std::optional<exploy::control::Quaternion> RobotState::baseQuatW(
    const exploy::control::BaseQuatWInfo& /*info*/) const {
  if (!snapshot_.valid) return std::nullopt;
  return baseQuat();
}

bool RobotState::initBaseAngVelB(const exploy::control::BaseAngVelBInfo& info) {
  return knownArticulation(info.articulation_name);
}

std::optional<exploy::control::AngularVelocity> RobotState::baseAngVelB(
    const exploy::control::BaseAngVelBInfo& /*info*/) const {
  if (!snapshot_.valid) return std::nullopt;
  return baseAngVel();
}

bool RobotState::initImuAngularVelocityImu(
    const exploy::control::ImuAngularVelocityImuInfo& /*info*/) {
  return true;  // The robot has one IMU; any name the policy uses is that one.
}

std::optional<exploy::control::AngularVelocity> RobotState::imuAngularVelocityImu(
    const exploy::control::ImuAngularVelocityImuInfo& /*info*/) const {
  if (!snapshot_.valid) return std::nullopt;
  return baseAngVel();
}

bool RobotState::initJointPosition(const exploy::control::JointPositionInfo& info) {
  if (!knownArticulation(info.articulation_name)) return false;
  if (jointIndex(info.joint_name)) return true;
  std::cerr << "[robot_state] the policy reads joint '" << info.joint_name
            << "', which has no motor in the config\n";
  return false;
}

bool RobotState::initJointVelocity(const exploy::control::JointVelocityInfo& info) {
  return initJointPosition({info.articulation_name, info.joint_name});
}

bool RobotState::initJointOutput(const exploy::control::JointOutputInfo& info) {
  return initJointPosition({info.articulation_name, info.joint_name});
}

std::optional<double> RobotState::jointPosition(
    const exploy::control::JointPositionInfo& info) const {
  const auto i = jointIndex(info.joint_name);
  if (!i || !snapshot_.valid) return std::nullopt;
  return snapshot_.q[motors_[*i]];
}

std::optional<double> RobotState::jointVelocity(
    const exploy::control::JointVelocityInfo& info) const {
  const auto i = jointIndex(info.joint_name);
  if (!i || !snapshot_.valid) return std::nullopt;
  return snapshot_.dq[motors_[*i]];
}

JointCommand* RobotState::target(const std::string& articulation, const std::string& joint) {
  if (articulation != kRobot) return nullptr;
  const auto i = jointIndex(joint);
  if (!i) return nullptr;
  return &targets_[*i];
}

bool RobotState::setJointPosition(const exploy::control::SetJointPositionInfo& info) {
  auto* t = target(info.articulation_name, info.joint_name);
  if (t == nullptr) return false;
  t->q = info.position;
  written_[*jointIndex(info.joint_name)] = true;
  return true;
}

bool RobotState::setJointVelocity(const exploy::control::SetJointVelocityInfo& info) {
  auto* t = target(info.articulation_name, info.joint_name);
  if (t == nullptr) return false;
  t->dq = info.velocity;
  return true;
}

bool RobotState::setJointEffort(const exploy::control::SetJointEffortInfo& info) {
  auto* t = target(info.articulation_name, info.joint_name);
  if (t == nullptr) return false;
  t->tau = info.effort;
  return true;
}

bool RobotState::setJointPGain(const exploy::control::SetJointPGainInfo& info) {
  auto* t = target(info.articulation_name, info.joint_name);
  if (t == nullptr) return false;
  t->kp = info.p_gain;
  return true;
}

bool RobotState::setJointDGain(const exploy::control::SetJointDGainInfo& info) {
  auto* t = target(info.articulation_name, info.joint_name);
  if (t == nullptr) return false;
  t->kd = info.d_gain;
  return true;
}

}  // namespace pineapple_exploy
