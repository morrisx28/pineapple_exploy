#include "pineapple_exploy/config.hpp"

#include <yaml-cpp/yaml.h>

#include <filesystem>
#include <stdexcept>

namespace pineapple_exploy {
namespace {

template <typename T>
void read(const YAML::Node& node, const char* key, T& out) {
  if (node && node[key]) out = node[key].as<T>();
}

std::array<double, 2> pair(const YAML::Node& node, const std::string& what) {
  const auto values = node.as<std::vector<double>>();
  if (values.size() != 2) throw std::runtime_error(what + " needs [min, max]");
  return {values[0], values[1]};
}

void readPair(const YAML::Node& node, const char* key, std::array<double, 2>& out) {
  if (node && node[key]) out = pair(node[key], key);
}

}  // namespace

Config loadConfig(const std::string& path, const std::string& root) {
  const YAML::Node yaml = YAML::LoadFile(path);
  Config cfg;

  cfg.policy_path = yaml["policy_path"].as<std::string>();
  if (std::filesystem::path(cfg.policy_path).is_relative()) {
    cfg.policy_path = (std::filesystem::path(root) / cfg.policy_path).string();
  }
  read(yaml["dds"], "domain_id", cfg.domain_id);
  read(yaml["dds"], "interface", cfg.interface);
  for (const auto& item : yaml["motors"]) {
    cfg.motors[item.first.as<std::string>()] = item.second.as<int>();
  }
  if (yaml["imu_to_base_rpy"]) {
    const auto rpy = yaml["imu_to_base_rpy"].as<std::vector<double>>();
    if (rpy.size() != 3) throw std::runtime_error("imu_to_base_rpy needs 3 values");
    cfg.imu_to_base = Eigen::AngleAxisd(rpy[2], Eigen::Vector3d::UnitZ()) *
                      Eigen::AngleAxisd(rpy[1], Eigen::Vector3d::UnitY()) *
                      Eigen::AngleAxisd(rpy[0], Eigen::Vector3d::UnitX());
  }
  read(yaml, "loop_rate_hz", cfg.loop_rate_hz);

  const auto modes = yaml["modes"];
  read(modes, "blend_time_constant", cfg.modes.blend_time_constant);
  read(modes, "stand_kp", cfg.modes.stand_kp);
  read(modes, "stand_kd", cfg.modes.stand_kd);
  read(modes, "damp_kd", cfg.modes.damp_kd);
  read(modes, "wheel_hold_kd", cfg.modes.wheel_hold_kd);
  if (modes && modes["sit_angles"]) {
    for (const auto& item : modes["sit_angles"]) {
      cfg.modes.sit_angles[item.first.as<std::string>()] = item.second.as<double>();
    }
  }

  const auto teleop = yaml["teleop"];
  auto& t = cfg.teleop;
  readPair(teleop, "lin_vel_x_range", t.lin_vel_x_range);
  readPair(teleop, "lin_vel_y_range", t.lin_vel_y_range);
  readPair(teleop, "ang_vel_z_range", t.ang_vel_z_range);
  read(teleop, "height_init", t.height_init);
  readPair(teleop, "height_range", t.height_range);
  read(teleop, "height_step", t.height_step);
  read(teleop, "key_lin_step", t.key_lin_step);
  read(teleop, "key_ang_step", t.key_ang_step);
  read(teleop, "key_height_step", t.key_height_step);
  if (teleop && teleop["gamepad"]) {
    const auto pad = teleop["gamepad"];
    auto& g = t.gamepad;
    read(pad, "device", g.device);
    read(pad, "deadzone", g.deadzone);
    read(pad, "axis_lin_x", g.axis_lin_x);
    read(pad, "axis_lin_y", g.axis_lin_y);
    read(pad, "axis_yaw", g.axis_yaw);
    read(pad, "axis_trigger", g.axis_trigger);
    read(pad, "axis_hat_y", g.axis_hat_y);
    read(pad, "button_a", g.button_a);
    read(pad, "button_b", g.button_b);
    read(pad, "button_x", g.button_x);
    read(pad, "button_y", g.button_y);
    read(pad, "button_lb", g.button_lb);
    read(pad, "button_rb", g.button_rb);
  }

  const auto safety = yaml["safety"];
  read(safety, "stale_state_enabled", cfg.safety.stale_state_enabled);
  read(safety, "tilt_enabled", cfg.safety.tilt_enabled);
  read(safety, "joint_limit_enabled", cfg.safety.joint_limit_enabled);
  read(safety, "fault_enabled", cfg.safety.fault_enabled);
  read(safety, "stale_state_ms", cfg.safety.stale_state_ms);
  read(safety, "max_tilt_rad", cfg.safety.max_tilt_rad);
  read(safety, "joint_limit_margin", cfg.safety.joint_limit_margin);
  if (safety && safety["joint_limits"]) {
    for (const auto& item : safety["joint_limits"]) {
      const auto name = item.first.as<std::string>();
      cfg.safety.joint_limits[name] = pair(item.second, name);
    }
  }

  read(yaml["realtime"], "cpu", cfg.realtime.cpu);
  read(yaml["realtime"], "fifo_priority", cfg.realtime.fifo_priority);
  return cfg;
}

}  // namespace pineapple_exploy
