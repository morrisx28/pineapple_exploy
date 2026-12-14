// Golden replay: the C++ runtime must reproduce the Python reference.
//
// export_policy.py records every policy step of a headless sim2sim run: the raw
// inputs (joint positions and velocities, base quaternion and angular velocity,
// commands) and the joint targets. Here those inputs go through the same
// RobotState and Teleop the robot uses, as rt/lowstate-shaped snapshots, and
// the exploy controller's targets must match.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <exploy/controller.hpp>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>

#include "pineapple_exploy/config.hpp"
#include "pineapple_exploy/modes.hpp"
#include "pineapple_exploy/policy.hpp"
#include "pineapple_exploy/robot_state.hpp"
#include "pineapple_exploy/safety.hpp"
#include "pineapple_exploy/step_response.hpp"
#include "pineapple_exploy/teleop.hpp"

namespace pe = pineapple_exploy;

namespace {

/// The model to replay: $PINEAPPLE_TEST_MODEL_DIR (set per model by CTest), or
/// the default model compiled in.
std::string modelDir() {
  const char* env = std::getenv("PINEAPPLE_TEST_MODEL_DIR");
  return env != nullptr ? env : PINEAPPLE_TEST_MODEL_DIR;
}
const std::string kModelDir = modelDir();

pe::Config testConfig() {
  return pe::loadConfig(std::string(PINEAPPLE_EXPLOY_ROOT) + "/controller/config/pineapple_v3.yaml",
                        PINEAPPLE_EXPLOY_ROOT);
}

nlohmann::json loadGolden() {
  std::ifstream file(kModelDir + "/golden.json");
  EXPECT_TRUE(file.good()) << "missing " << kModelDir << "/golden.json";
  return nlohmann::json::parse(file);
}

}  // namespace

TEST(Replay, MatchesPythonReference) {
  const auto golden = loadGolden();
  const auto joint_names = golden.at("joint_names").get<std::vector<std::string>>();
  auto cfg = testConfig();

  pe::RobotState state(cfg);
  pe::Teleop teleop(cfg.teleop, /*use_terminal=*/false);
  pe::NoOpDataCollection data_collection;
  exploy::control::OnnxRLController controller(state, teleop, data_collection);
  ASSERT_TRUE(controller.create(kModelDir + "/policy.onnx"));
  ASSERT_TRUE(controller.init(exploy::control::DataCollectionMode::DISABLED));
  const auto meta = pe::readDeployMetadata(kModelDir + "/policy.onnx");
  const auto period_us = static_cast<uint64_t>(1e6 / meta.update_rate);

  const auto stiffness = golden.at("stiffness").get<std::vector<double>>();
  const size_t strict_steps = golden.value("strict_steps", golden.at("steps").size());
  const auto damping = golden.at("damping").get<std::vector<double>>();
  double worst = 0.0;
  size_t step_index = 0;
  for (const auto& step : golden.at("steps")) {
    const auto& in = step.at("inputs");
    const auto pos = in.at("obj.robot.joints.pos").get<std::vector<double>>();
    const auto vel = in.at("obj.robot.joints.vel").get<std::vector<double>>();
    const auto quat = in.at("obj.robot.base_link.w_Q_b").get<std::vector<double>>();
    const auto gyro = in.at("obj.robot.base_link.ang_vel_b_rt_w_in_b").get<std::vector<double>>();
    const auto twist = in.at("cmd.se2_velocity.twist").get<std::vector<double>>();
    const auto height = in.at("cmd.float.base_height").get<std::vector<double>>();

    // Fill motor slots exactly as rt/lowstate would.
    pe::RobotSnapshot snap;
    for (size_t j = 0; j < joint_names.size(); ++j) {
      const auto i = state.jointIndex(joint_names[j]);
      ASSERT_TRUE(i.has_value()) << joint_names[j];
      snap.q[state.motorIndices()[*i]] = pos[j];
      snap.dq[state.motorIndices()[*i]] = vel[j];
    }
    snap.imu_quat = Eigen::Quaterniond(quat[0], quat[1], quat[2], quat[3]);
    snap.imu_gyro = Eigen::Vector3d(gyro[0], gyro[1], gyro[2]);
    snap.valid = true;
    state.setSnapshot(snap);
    teleop.setCommand(Eigen::Vector3d(twist[0], twist[1], twist[2]), height[0]);

    state.clearTargets();
    ASSERT_TRUE(controller.update(step_index * period_us + 1));
    ASSERT_TRUE(state.targetsComplete()) << "step " << step_index;

    if (step_index >= strict_steps) {
      // Past the divergence horizon the replay legitimately drifts from the
      // recording (see sim2sim.divergence_horizon); only require sane values.
      for (const auto& got : state.targets()) {
        ASSERT_TRUE(std::isfinite(got.q) && std::isfinite(got.dq) && std::isfinite(got.tau));
      }
      ++step_index;
      continue;
    }
    const auto want_pos = step.at("pos").get<std::vector<double>>();
    const auto want_vel = step.at("vel").get<std::vector<double>>();
    const auto want_eff = step.at("effort").get<std::vector<double>>();
    for (size_t j = 0; j < joint_names.size(); ++j) {
      const auto& got = state.targets()[*state.jointIndex(joint_names[j])];
      worst = std::max({worst, std::abs(got.q - want_pos[j]), std::abs(got.dq - want_vel[j]),
                        std::abs(got.tau - want_eff[j])});
      ASSERT_NEAR(got.q, want_pos[j], 1e-4) << joint_names[j] << " step " << step_index;
      ASSERT_NEAR(got.dq, want_vel[j], 1e-3) << joint_names[j] << " step " << step_index;
      ASSERT_NEAR(got.tau, want_eff[j], 1e-4) << joint_names[j] << " step " << step_index;
      ASSERT_NEAR(got.kp, stiffness[j], 1e-6) << joint_names[j];  // golden is float32
      ASSERT_NEAR(got.kd, damping[j], 1e-6) << joint_names[j];
    }
    ++step_index;
  }
  EXPECT_GT(step_index, 100u);
  // Every step runs the whole graph, so a short horizon still checks all of it
  // once the observation history has filled. The V3 terrain CTS policy amplifies
  // its wheel-action history ~1.5x per step and has the shortest horizon (25).
  EXPECT_GE(strict_steps, 20u) << "the policy diverges too early to compare";
  std::printf("replayed %zu policy steps (%zu compared strictly), worst gap %.3g\n",
              step_index, std::min(strict_steps, step_index), worst);
}

TEST(Replay, StandPoseComesFromTheExport) {
  const auto cfg = testConfig();
  const auto meta = pe::readDeployMetadata(kModelDir + "/policy.onnx");
  pe::RobotState state(cfg);
  pe::ModeMachine modes(cfg.modes, state.jointNames(), state.motorIndices(),
                        meta.default_joint_pos);
  pe::RobotSnapshot snap;
  snap.valid = true;  // All joints at 0.
  modes.enter(pe::Mode::kStand, snap, 0);
  std::vector<pe::JointCommand> start, settled;
  modes.commands(0, start);
  modes.commands(60'000'000, settled);
  for (const auto& [name, value] : meta.default_joint_pos) {
    const auto i = *state.jointIndex(name);
    EXPECT_DOUBLE_EQ(start[i].q, 0.0) << name;  // Blends from the current pose.
    if (modes.isLeg(i)) {
      EXPECT_NEAR(settled[i].q, value, 1e-9) << name;
      EXPECT_DOUBLE_EQ(settled[i].kp, cfg.modes.stand_kp);
    } else {
      EXPECT_DOUBLE_EQ(settled[i].kp, 0.0) << name;  // Wheels are never position held.
    }
  }
}

TEST(Replay, SafetyTripsOnStaleStateAndTilt) {
  auto cfg = testConfig();
  cfg.safety.stale_state_enabled = true;
  cfg.safety.tilt_enabled = true;
  cfg.safety.joint_limit_enabled = true;
  cfg.safety.fault_enabled = true;
  pe::RobotState state(cfg);
  pe::Safety safety(cfg.safety, state.jointNames(), state.motorIndices());
  std::vector<pe::JointCommand> commands(state.jointNames().size());
  pe::RobotSnapshot snap;
  snap.valid = true;
  snap.stamp_us = 1'000'000;
  for (const auto& [name, limits] : cfg.safety.joint_limits) {
    snap.q[state.motorIndices()[*state.jointIndex(name)]] = 0.5 * (limits[0] + limits[1]);
  }
  const auto upright = Eigen::Quaterniond::Identity();
  EXPECT_FALSE(safety.check(pe::Mode::kPolicy, snap, upright, 1'010'000, commands));
  EXPECT_TRUE(safety.check(pe::Mode::kPolicy, snap, upright, 1'100'000, commands));
  const Eigen::Quaterniond tilted(Eigen::AngleAxisd(1.2, Eigen::Vector3d::UnitX()));
  EXPECT_TRUE(safety.check(pe::Mode::kPolicy, snap, tilted, 1'010'000, commands));
  EXPECT_FALSE(safety.check(pe::Mode::kDamp, snap, tilted, 9'000'000, commands));
  commands[0].q = std::nan("");
  EXPECT_TRUE(safety.check(pe::Mode::kPolicy, snap, upright, 1'010'000, commands));
  // SIT and STAND never trip: not on NaN, stale state or tilt.
  EXPECT_FALSE(safety.check(pe::Mode::kStand, snap, tilted, 9'000'000, commands));
  EXPECT_FALSE(safety.check(pe::Mode::kSit, snap, tilted, 9'000'000, commands));
}

TEST(Replay, DisabledSafetyConditionsDoNotTrip) {
  auto cfg = testConfig();
  cfg.safety.stale_state_enabled = false;
  cfg.safety.joint_limit_enabled = false;
  cfg.safety.fault_enabled = false;
  cfg.safety.tilt_enabled = true;
  pe::RobotState state(cfg);
  pe::Safety safety(cfg.safety, state.jointNames(), state.motorIndices());
  std::vector<pe::JointCommand> commands(state.jointNames().size());
  commands[0].q = std::nan("");
  pe::RobotSnapshot snap;
  snap.valid = true;
  snap.stamp_us = 1'000'000;
  snap.q[state.motorIndices()[*state.jointIndex("thigh_l_joint")]] = 3.0;  // Past its limit.
  const auto upright = Eigen::Quaterniond::Identity();
  EXPECT_FALSE(safety.check(pe::Mode::kPolicy, snap, upright, 9'000'000, commands));
  EXPECT_TRUE(safety.stateFresh(snap, 9'000'000));
  const Eigen::Quaterniond tilted(Eigen::AngleAxisd(1.2, Eigen::Vector3d::UnitX()));
  EXPECT_TRUE(safety.check(pe::Mode::kPolicy, snap, tilted, 9'000'000, commands));
}

TEST(Latency, AnalyzeStepFindsEachReaction) {
  // 2 ms frames: torque reacts from 6 ms, motion from 10 ms, a first-order
  // rise after that.
  std::vector<pe::StepSample> samples;
  for (int i = 1; i <= 100; ++i) {
    const double t = 2.0 * i;
    const double tau = t >= 6.0 ? 2.0 : 0.0;
    const double q = t >= 10.0 ? 0.1 * (1.0 - std::exp(-(t - 10.0) / 20.0)) : 0.0;
    samples.push_back({t, q, 0.0, tau});
  }
  const auto r = pe::analyzeStep(samples, 0.0, 0.0, 0.1, 0.1, 0.2, 0.002);
  EXPECT_DOUBLE_EQ(r.reply_ms, 2.0);
  EXPECT_DOUBLE_EQ(r.torque_ms, 6.0);
  EXPECT_DOUBLE_EQ(r.move_ms, 12.0);  // First frame past the 2 mrad threshold.
  EXPECT_NEAR(r.t50_ms, 24.0, 2.0);   // 10 + 20 ln 2
  EXPECT_NEAR(r.t90_ms, 56.0, 2.0);   // 10 + 20 ln 10
  // A step the other way mirrors the signs.
  for (auto& s : samples) {
    s.q = -s.q;
    s.tau = -s.tau;
  }
  const auto back = pe::analyzeStep(samples, 0.0, 0.0, -0.1, 0.1, 0.2, 0.002);
  EXPECT_DOUBLE_EQ(back.torque_ms, 6.0);
}
