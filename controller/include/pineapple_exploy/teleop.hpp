#pragma once

#include <atomic>
#include <exploy/command_interface.hpp>
#include <mutex>
#include <optional>
#include <thread>

#include "pineapple_exploy/config.hpp"

namespace pineapple_exploy {

enum class ModeRequest { kNone, kDamp, kStand, kPolicy };

/// Operator commands from a gamepad (Linux joystick API) and the terminal.
///
/// Gamepad: left stick vx and vy, right stick yaw, A zeroes the twist, Y stand,
/// A+RT policy, LB+RB+B e-stop. Terminal: w/s vx, z/c vy, a/d yaw, space zero,
/// 1 damp, 3 stand, 4 policy, q quit. While a gamepad is connected its sticks
/// own the twist.
///
/// exploy reads the twist as `cmd.se2_velocity.<name>`, clamped to the training
/// ranges in the ONNX. RPO policies have no other command; a policy that asks
/// for a float command (e.g. a base height) is refused at initialization.
class Teleop : public exploy::control::CommandInterface {
 public:
  explicit Teleop(const TeleopConfig& config, bool use_terminal = true);
  ~Teleop() override;
  Teleop(const Teleop&) = delete;
  Teleop& operator=(const Teleop&) = delete;

  void start();
  void stop();

  /// E-stop wins over any other request made in the same interval.
  ModeRequest popModeRequest();
  bool quitRequested() const { return quit_.load(); }
  void requestQuit() { quit_ = true; }

  /// The command as the policy sees it (operator ranges, then training ranges).
  Eigen::Vector3d twist() const;
  bool gamepadConnected() const { return gamepad_connected_.load(); }

  /// For tests and scripted runs: a fixed twist.
  void setCommand(const Eigen::Vector3d& twist);

  bool initSe2Velocity(const exploy::control::Se2VelocityCommandInfo& info) override;
  std::optional<exploy::control::SE2Velocity> se2Velocity(
      const exploy::control::Se2VelocityCommandInfo& info) override;
  bool initFloatValue(const exploy::control::FloatValueCommandInfo& info) override;
  std::optional<float> floatValue(
      const exploy::control::FloatValueCommandInfo& info) const override;

 private:
  void gamepadLoop();
  void terminalLoop();
  void request(ModeRequest request);
  void onKey(char key);

  TeleopConfig config_;
  bool use_terminal_;
  mutable std::mutex mutex_;
  Eigen::Vector3d twist_{Eigen::Vector3d::Zero()};
  ModeRequest pending_{ModeRequest::kNone};
  bool estop_pending_{false};
  std::optional<exploy::control::SE2VelocityRanges> train_twist_;

  std::atomic<bool> running_{false};
  std::atomic<bool> quit_{false};
  std::atomic<bool> gamepad_connected_{false};
  std::thread gamepad_thread_;
  std::thread terminal_thread_;
};

}  // namespace pineapple_exploy
