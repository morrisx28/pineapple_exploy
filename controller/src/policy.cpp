#include "pineapple_exploy/policy.hpp"

#include <exploy/onnx_runtime.hpp>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace pineapple_exploy {

DeployMetadata readDeployMetadata(const std::string& onnx_path) {
  exploy::control::OnnxRuntime model;
  if (!model.initialize(onnx_path)) {
    throw std::runtime_error("cannot load " + onnx_path);
  }
  auto get = [&](const std::string& key) {
    const auto value = model.getCustomMetadata(key);
    if (!value) {
      throw std::runtime_error(onnx_path + " has no '" + key +
                               "' metadata; export it with pineapple_exploy's exporter");
    }
    return *value;
  };

  DeployMetadata meta;
  const auto pose = nlohmann::json::parse(get("deploy.default_joint_pos"));
  const auto names = pose.at("names").get<std::vector<std::string>>();
  const auto values = pose.at("values").get<std::vector<double>>();
  if (names.size() != values.size()) {
    throw std::runtime_error("deploy.default_joint_pos names and values differ in length");
  }
  for (size_t i = 0; i < names.size(); ++i) meta.default_joint_pos.emplace_back(names[i], values[i]);

  // Every action term writes the entity's full target arrays with the same
  // gains, so the first term's joint-target output covers every joint.
  const auto terms = nlohmann::json::parse(get("deploy.action_terms"));
  if (!terms.is_object() || terms.empty()) {
    throw std::runtime_error("deploy.action_terms lists no action term");
  }
  const auto targets =
      nlohmann::json::parse(get("output.joint_targets.robot." + terms.begin().key()));
  const auto target_names = targets.at("names").get<std::vector<std::string>>();
  const auto kp = targets.at("stiffness").get<std::vector<double>>();
  const auto kd = targets.at("damping").get<std::vector<double>>();
  if (kp.size() != target_names.size() || kd.size() != target_names.size()) {
    throw std::runtime_error("joint target names and gains differ in length");
  }
  for (size_t i = 0; i < target_names.size(); ++i) {
    meta.training_kp.emplace_back(target_names[i], kp[i]);
    meta.training_kd.emplace_back(target_names[i], kd[i]);
  }

  meta.task = nlohmann::json::parse(get("deploy.task")).get<std::string>();
  meta.checkpoint = nlohmann::json::parse(get("deploy.checkpoint")).get<std::string>();
  meta.update_rate = std::stod(get("update_rate"));
  return meta;
}

}  // namespace pineapple_exploy
