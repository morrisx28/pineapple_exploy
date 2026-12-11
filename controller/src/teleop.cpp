#include "pineapple_exploy/teleop.hpp"

#include <fcntl.h>
#include <linux/joystick.h>
#include <poll.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

namespace pineapple_exploy {
namespace {

using Clock = std::chrono::steady_clock;

double clampRange(double value, const std::array<double, 2>& range) {
  return std::clamp(value, range[0], range[1]);
}

double clampRange(double value, const exploy::control::Range& range) {
  return std::clamp(value, range.min, range.max);
}

/// Map a stick value in [-1, 1] onto an asymmetric [min, max] range.
double scaleStick(double value, const std::array<double, 2>& range) {
  return value >= 0.0 ? value * range[1] : -value * range[0];
}

double deadzone(double value, double zone) { return std::abs(value) < zone ? 0.0 : value; }

}  // namespace

Teleop::Teleop(const TeleopConfig& config, bool use_terminal)
    : config_(config), use_terminal_(use_terminal), height_(config.height_init) {}

Teleop::~Teleop() { stop(); }

void Teleop::start() {
  if (running_.exchange(true)) return;
  gamepad_thread_ = std::thread([this] { gamepadLoop(); });
  if (use_terminal_ && isatty(STDIN_FILENO)) {
    terminal_thread_ = std::thread([this] { terminalLoop(); });
  }
  std::cout << "Teleop: gamepad " << config_.gamepad.device
            << " (Y stand, X sit, A+RT policy, LB+RB+B e-stop); terminal w/s vx, "
               "a/d yaw, r/f height, space zero, 1 damp, 2 sit, 3 stand, 4 policy, "
               "q quit\n";
}

void Teleop::stop() {
  if (!running_.exchange(false)) return;
  if (gamepad_thread_.joinable()) gamepad_thread_.join();
  if (terminal_thread_.joinable()) terminal_thread_.join();
}

void Teleop::request(ModeRequest request) {
  std::lock_guard lock(mutex_);
  if (request == ModeRequest::kDamp) {
    estop_pending_ = true;
  } else {
    pending_ = request;
  }
}

ModeRequest Teleop::popModeRequest() {
  std::lock_guard lock(mutex_);
  ModeRequest out = estop_pending_ ? ModeRequest::kDamp : pending_;
  estop_pending_ = false;
  pending_ = ModeRequest::kNone;
  return out;
}

Eigen::Vector3d Teleop::twist() const {
  std::lock_guard lock(mutex_);
  Eigen::Vector3d out(clampRange(twist_.x(), config_.lin_vel_x_range),
                      clampRange(twist_.y(), config_.lin_vel_y_range),
                      clampRange(twist_.z(), config_.ang_vel_z_range));
  if (train_twist_) {
    out.x() = clampRange(out.x(), train_twist_->lin_vel_x);
    out.y() = clampRange(out.y(), train_twist_->lin_vel_y);
    out.z() = clampRange(out.z(), train_twist_->ang_vel_z);
  }
  return out;
}

double Teleop::height() const {
  std::lock_guard lock(mutex_);
  double out = clampRange(height_, config_.height_range);
  if (train_height_) out = clampRange(out, *train_height_);
  return out;
}

void Teleop::setCommand(const Eigen::Vector3d& twist, double height) {
  std::lock_guard lock(mutex_);
  twist_ = twist;
  height_ = height;
}

bool Teleop::initSe2Velocity(const exploy::control::Se2VelocityCommandInfo& info) {
  std::lock_guard lock(mutex_);
  train_twist_ = info.ranges;
  if (info.ranges) {
    std::cout << "Teleop: '" << info.command_name << "' training ranges vx ["
              << info.ranges->lin_vel_x.min << ", " << info.ranges->lin_vel_x.max
              << "] vy [" << info.ranges->lin_vel_y.min << ", "
              << info.ranges->lin_vel_y.max << "] yaw [" << info.ranges->ang_vel_z.min
              << ", " << info.ranges->ang_vel_z.max << "]\n";
  }
  return true;
}

std::optional<exploy::control::SE2Velocity> Teleop::se2Velocity(
    const exploy::control::Se2VelocityCommandInfo& /*info*/) {
  return twist();
}

bool Teleop::initFloatValue(const exploy::control::FloatValueCommandInfo& info) {
  if (info.command_name != "base_height") {
    std::cerr << "Teleop: no source for float command '" << info.command_name << "'\n";
    return false;
  }
  std::lock_guard lock(mutex_);
  train_height_ = info.range;
  return true;
}

std::optional<float> Teleop::floatValue(
    const exploy::control::FloatValueCommandInfo& /*info*/) const {
  return static_cast<float>(height());
}

void Teleop::onKey(char key) {
  if (key == '1') return request(ModeRequest::kDamp);
  if (key == '2') return request(ModeRequest::kSit);
  if (key == '3') return request(ModeRequest::kStand);
  if (key == '4') return request(ModeRequest::kPolicy);
  if (key == 'q') {
    quit_ = true;
    return;
  }
  std::lock_guard lock(mutex_);
  const auto& c = config_;
  switch (key) {
    case 'w': twist_.x() = clampRange(twist_.x() + c.key_lin_step, c.lin_vel_x_range); break;
    case 's': twist_.x() = clampRange(twist_.x() - c.key_lin_step, c.lin_vel_x_range); break;
    case 'a': twist_.z() = clampRange(twist_.z() + c.key_ang_step, c.ang_vel_z_range); break;
    case 'd': twist_.z() = clampRange(twist_.z() - c.key_ang_step, c.ang_vel_z_range); break;
    case 'r': height_ = clampRange(height_ + c.key_height_step, c.height_range); break;
    case 'f': height_ = clampRange(height_ - c.key_height_step, c.height_range); break;
    case ' ': twist_.setZero(); break;
    default: return;
  }
  std::cout << "\ncommand vx " << twist_.x() << " yaw " << twist_.z() << " height "
            << height_ << "\n";
}

void Teleop::terminalLoop() {
  termios old_settings{};
  tcgetattr(STDIN_FILENO, &old_settings);
  termios raw = old_settings;
  raw.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO);
  tcsetattr(STDIN_FILENO, TCSANOW, &raw);
  while (running_) {
    pollfd fd{STDIN_FILENO, POLLIN, 0};
    if (poll(&fd, 1, 50) > 0 && (fd.revents & POLLIN)) {
      char key = 0;
      if (read(STDIN_FILENO, &key, 1) == 1) onKey(static_cast<char>(std::tolower(key)));
    }
  }
  tcsetattr(STDIN_FILENO, TCSANOW, &old_settings);
}

void Teleop::gamepadLoop() {
  const auto& g = config_.gamepad;
  int fd = -1;
  std::vector<double> axes(16, 0.0);
  std::vector<bool> buttons(32, false);
  bool prev_stand = false, prev_sit = false, prev_policy = false, prev_estop = false;
  auto next_tick = Clock::now();
  auto next_open = Clock::now();

  auto axis = [&](int i) { return i >= 0 && i < static_cast<int>(axes.size()) ? axes[i] : 0.0; };
  auto button = [&](int i) {
    return i >= 0 && i < static_cast<int>(buttons.size()) && buttons[i];
  };

  while (running_) {
    if (fd < 0) {
      if (Clock::now() >= next_open) {
        fd = open(g.device.c_str(), O_RDONLY | O_NONBLOCK);
        next_open = Clock::now() + std::chrono::seconds(1);
        if (fd >= 0) {
          std::fill(axes.begin(), axes.end(), 0.0);
          std::fill(buttons.begin(), buttons.end(), false);
          // The trigger rests at -1; until its first event, treat it as released.
          if (g.axis_trigger >= 0 && g.axis_trigger < static_cast<int>(axes.size())) {
            axes[g.axis_trigger] = -1.0;
          }
          gamepad_connected_ = true;
          std::cout << "\nTeleop: gamepad connected (" << g.device << ")\n";
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      continue;
    }

    pollfd pfd{fd, POLLIN, 0};
    const int timeout_ms = static_cast<int>(std::max<int64_t>(
        0, std::chrono::duration_cast<std::chrono::milliseconds>(next_tick - Clock::now())
               .count()));
    if (poll(&pfd, 1, timeout_ms) > 0) {
      if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
        close(fd);
        fd = -1;
        gamepad_connected_ = false;
        setCommand(Eigen::Vector3d::Zero(), height());
        std::cout << "\nTeleop: gamepad disconnected; twist zeroed\n";
        continue;
      }
      js_event event{};
      while (read(fd, &event, sizeof(event)) == sizeof(event)) {
        const auto type = event.type & ~JS_EVENT_INIT;
        if (type == JS_EVENT_AXIS && event.number < axes.size()) {
          axes[event.number] = event.value / 32767.0;
        } else if (type == JS_EVENT_BUTTON && event.number < buttons.size()) {
          buttons[event.number] = event.value != 0;
        }
      }
    }
    if (Clock::now() < next_tick) continue;
    next_tick += std::chrono::milliseconds(20);

    // Sticks are inverted: forward and left read negative.
    Eigen::Vector3d twist(
        scaleStick(-deadzone(axis(g.axis_lin_x), g.deadzone), config_.lin_vel_x_range),
        scaleStick(-deadzone(axis(g.axis_lin_y), g.deadzone), config_.lin_vel_y_range),
        scaleStick(-deadzone(axis(g.axis_yaw), g.deadzone), config_.ang_vel_z_range));
    if (button(g.button_a)) twist.setZero();
    {
      std::lock_guard lock(mutex_);
      twist_ = twist;
      const double hat = axis(g.axis_hat_y);
      if (hat < -0.5) height_ = clampRange(height_ + config_.height_step, config_.height_range);
      if (hat > 0.5) height_ = clampRange(height_ - config_.height_step, config_.height_range);
    }

    const bool estop = button(g.button_lb) && button(g.button_rb) && button(g.button_b);
    const bool stand = button(g.button_y);
    const bool sit = button(g.button_x);
    const bool policy = button(g.button_a) && axis(g.axis_trigger) > 0.5;
    if (estop && !prev_estop) {
      request(ModeRequest::kDamp);
    } else if (!estop) {
      if (stand && !prev_stand) request(ModeRequest::kStand);
      if (sit && !prev_sit) request(ModeRequest::kSit);
      if (policy && !prev_policy) request(ModeRequest::kPolicy);
    }
    prev_estop = estop;
    prev_stand = stand;
    prev_sit = sit;
    prev_policy = policy;
  }
  if (fd >= 0) close(fd);
}

}  // namespace pineapple_exploy
