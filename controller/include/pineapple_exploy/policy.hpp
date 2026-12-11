#pragma once

#include <exploy/data_collection_interface.hpp>
#include <string>
#include <utility>
#include <vector>

namespace pineapple_exploy {

/// What pineapple_exploy's exporter adds to the exploy ONNX metadata.
struct DeployMetadata {
  /// `deploy.default_joint_pos`: the exact training default pose (STAND target).
  std::vector<std::pair<std::string, double>> default_joint_pos;
  std::string task;
  std::string checkpoint;
  double update_rate{0.0};
};

/// Read the deploy metadata; throws if the model lacks it.
DeployMetadata readDeployMetadata(const std::string& onnx_path);

/// exploy requires a data collection sink; the controller logs on its own.
class NoOpDataCollection : public exploy::control::DataCollectionInterface {
 public:
  bool collectData(uint64_t /*time_us*/) override { return true; }
};

}  // namespace pineapple_exploy
