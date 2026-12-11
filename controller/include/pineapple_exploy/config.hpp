#pragma once

#include <Eigen/Geometry>
#include <array>
#include <map>
#include <string>
#include <vector>

namespace pineapple_exploy {

struct GamepadConfig {
  std::string device{"/dev/input/js0"};
  double deadzone{0.1};
  int axis_lin_x{1};
  int axis_lin_y{0};
  int axis_yaw{3};
  int axis_trigger{5};
  int axis_hat_y{7};
  int button_a{0};
  int button_b{1};
  int button_x{2};
  int button_y{3};
  int button_lb{4};
  int button_rb{5};
};

struct TeleopConfig {
  std::array<double, 2> lin_vel_x_range{-0.5, 1.5};
  std::array<double, 2> lin_vel_y_range{0.0, 0.0};
  std::array<double, 2> ang_vel_z_range{-2.0, 2.0};
  double height_init{0.4};
  std::array<double, 2> height_range{0.3, 0.45};
  double height_step{0.005};
  double key_lin_step{0.1};
  double key_ang_step{0.25};
  double key_height_step{0.01};
  GamepadConfig gamepad;
};

struct ModesConfig {
  double blend_time_constant{2.5};
  double stand_kp{40.0};
  double stand_kd{1.0};
  std::map<std::string, double> sit_angles;
  double damp_kd{1.0};
  double wheel_hold_kd{0.3};
};

/// Automatic DAMP conditions, checked only in POLICY. The gamepad e-stop and the
/// Ctrl-C damping are always active; each condition here can be switched off
/// on its own.
struct SafetyConfig {
  bool stale_state_enabled{true};
  bool tilt_enabled{true};
  bool joint_limit_enabled{true};
  /// Non-finite targets, a failed policy update, or missing joint targets.
  bool fault_enabled{true};
  double stale_state_ms{50.0};
  double max_tilt_rad{1.0};
  double joint_limit_margin{0.15};
  std::map<std::string, std::array<double, 2>> joint_limits;
};

struct RealtimeConfig {
  int cpu{-1};
  int fifo_priority{0};
};

struct Config {
  std::string policy_path;
  int domain_id{1};
  std::string interface{"eth0"};
  /// Joint name -> motor index in rt/lowcmd / rt/lowstate.
  std::map<std::string, int> motors;
  /// Rotation taking IMU-frame vectors to base_link.
  Eigen::Quaterniond imu_to_base{Eigen::Quaterniond::Identity()};
  double loop_rate_hz{500.0};
  ModesConfig modes;
  TeleopConfig teleop;
  SafetyConfig safety;
  RealtimeConfig realtime;
};

/// Load a controller config. Relative policy paths resolve against `root`.
Config loadConfig(const std::string& path, const std::string& root);

}  // namespace pineapple_exploy
