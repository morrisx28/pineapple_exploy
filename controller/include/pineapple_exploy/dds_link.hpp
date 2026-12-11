#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "pineapple_exploy/types.hpp"

namespace unitree_go::msg::dds_ {
class LowCmd_;
}

namespace pineapple_exploy {

/// Microseconds on the steady clock; all stamps and deadlines use it.
uint64_t nowUs();

/// unitree_sdk2 DDS link to pineapple_hardware_interface (or pineapple_mujoco):
/// subscribes to rt/lowstate and publishes rt/lowcmd (unitree_go messages).
class DdsLink {
 public:
  DdsLink(int domain_id, const std::string& interface);
  ~DdsLink();
  DdsLink(const DdsLink&) = delete;
  DdsLink& operator=(const DdsLink&) = delete;

  /// The newest rt/lowstate; `valid` is false until the first message arrives.
  RobotSnapshot latest() const;

  /// Called with every rt/lowstate, on the DDS thread, after `latest` updates.
  /// Keep it short; for tools that need every frame, not just the newest.
  void setStateCallback(std::function<void(const RobotSnapshot&)> callback);

  /// Publish one command per joint to its motor slot; other slots get zeros.
  void publish(const std::vector<JointCommand>& commands, const std::vector<int>& motors);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace pineapple_exploy
