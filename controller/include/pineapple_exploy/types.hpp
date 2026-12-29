#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <cstdint>

namespace pineapple_exploy {

/// rt/lowcmd and rt/lowstate carry this many motor slots.
inline constexpr int kMaxMotors = 20;

/// The latest rt/lowstate, in joint space (the hardware interface applies
/// motor offsets and directions).
struct RobotSnapshot {
  std::array<double, kMaxMotors> q{};
  std::array<double, kMaxMotors> dq{};
  std::array<double, kMaxMotors> tau{};
  std::array<uint8_t, kMaxMotors> motor_mode{};   ///< Damiao error nibble from the bridge.
  std::array<uint8_t, kMaxMotors> temperature{};  ///< Driver MOSFET temperature, deg C.
  Eigen::Quaterniond imu_quat{1.0, 0.0, 0.0, 0.0};  ///< IMU frame in world.
  Eigen::Vector3d imu_gyro{Eigen::Vector3d::Zero()};
  Eigen::Vector3d imu_acc{Eigen::Vector3d::Zero()};
  uint64_t stamp_us{0};  ///< Receive time on the steady clock.
  bool valid{false};
};

/// One MIT command: tau + kp (q - q_meas) + kd (dq - dq_meas).
struct JointCommand {
  double q{0.0};
  double dq{0.0};
  double kp{0.0};
  double kd{0.0};
  double tau{0.0};
};

}  // namespace pineapple_exploy
