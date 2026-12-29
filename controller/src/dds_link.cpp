#include "pineapple_exploy/dds_link.hpp"

#include <chrono>
#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

namespace pineapple_exploy {

namespace {
constexpr const char* kTopicLowCmd = "rt/lowcmd";
constexpr const char* kTopicLowState = "rt/lowstate";
using LowCmd = unitree_go::msg::dds_::LowCmd_;
using LowState = unitree_go::msg::dds_::LowState_;
}  // namespace

uint64_t nowUs() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

struct DdsLink::Impl {
  unitree::robot::ChannelPublisherPtr<LowCmd> publisher;
  unitree::robot::ChannelSubscriberPtr<LowState> subscriber;
  LowCmd command{};
  mutable std::mutex mutex;
  RobotSnapshot latest;
  std::function<void(const RobotSnapshot&)> callback;

  void onLowState(const void* message) {
    const auto& msg = *static_cast<const LowState*>(message);
    RobotSnapshot snap;
    for (int i = 0; i < kMaxMotors; ++i) {
      const auto& m = msg.motor_state()[i];
      snap.q[i] = m.q();
      snap.dq[i] = m.dq();
      snap.tau[i] = m.tau_est();
      snap.motor_mode[i] = m.mode();
      snap.temperature[i] = m.temperature();
    }
    const auto& imu = msg.imu_state();
    snap.imu_quat = Eigen::Quaterniond(imu.quaternion()[0], imu.quaternion()[1],
                                       imu.quaternion()[2], imu.quaternion()[3]);
    snap.imu_gyro = Eigen::Vector3d(imu.gyroscope()[0], imu.gyroscope()[1], imu.gyroscope()[2]);
    snap.imu_acc = Eigen::Vector3d(imu.accelerometer()[0], imu.accelerometer()[1],
                                   imu.accelerometer()[2]);
    snap.stamp_us = nowUs();
    snap.valid = true;
    std::lock_guard lock(mutex);
    latest = snap;
    if (callback) callback(snap);
  }
};

DdsLink::DdsLink(int domain_id, const std::string& interface) : impl_(std::make_unique<Impl>()) {
  unitree::robot::ChannelFactory::Instance()->Init(domain_id, interface);
  impl_->publisher = std::make_shared<unitree::robot::ChannelPublisher<LowCmd>>(kTopicLowCmd);
  impl_->publisher->InitChannel();
  impl_->subscriber =
      std::make_shared<unitree::robot::ChannelSubscriber<LowState>>(kTopicLowState);
  impl_->subscriber->InitChannel([this](const void* msg) { impl_->onLowState(msg); }, 1);

  // Same header as pineapple_rl_deploy; the hardware interface reads only
  // q, dq, kp, kd and tau (and ignores crc).
  impl_->command.head()[0] = 0xFE;
  impl_->command.head()[1] = 0xEF;
  impl_->command.level_flag() = 0xFF;
  for (auto& m : impl_->command.motor_cmd()) m.mode() = 0x01;
}

DdsLink::~DdsLink() = default;

void DdsLink::setStateCallback(std::function<void(const RobotSnapshot&)> callback) {
  std::lock_guard lock(impl_->mutex);
  impl_->callback = std::move(callback);
}

RobotSnapshot DdsLink::latest() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->latest;
}

void DdsLink::publish(const std::vector<JointCommand>& commands, const std::vector<int>& motors) {
  auto& out = impl_->command.motor_cmd();
  for (auto& m : out) {
    m.q() = 0.0F;
    m.dq() = 0.0F;
    m.kp() = 0.0F;
    m.kd() = 0.0F;
    m.tau() = 0.0F;
  }
  for (size_t j = 0; j < commands.size() && j < motors.size(); ++j) {
    auto& m = out[motors[j]];
    m.q() = static_cast<float>(commands[j].q);
    m.dq() = static_cast<float>(commands[j].dq);
    m.kp() = static_cast<float>(commands[j].kp);
    m.kd() = static_cast<float>(commands[j].kd);
    m.tau() = static_cast<float>(commands[j].tau);
  }
  impl_->publisher->Write(impl_->command);
}

}  // namespace pineapple_exploy
