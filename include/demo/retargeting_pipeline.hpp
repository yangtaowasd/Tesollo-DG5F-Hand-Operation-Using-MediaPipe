#pragma once

#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "demo/adaptive_optimizer.hpp"
#include "demo/hand_retargeting.hpp"
#include "demo/urdf_joint_limits.hpp"

namespace demo
{

enum class RetargetMode
{
  kAdaptiveAnalytical,
  kSingleCamera2d,
  kMediaPipeWorld
};

enum class LandmarkSpace
{
  kImage,
  kWorld
};

inline RetargetMode parse_retarget_mode(const std::string & value)
{
  if (value == "adaptive_analytical") {
    return RetargetMode::kAdaptiveAnalytical;
  }
  if (value == "single_camera_2d") {
    return RetargetMode::kSingleCamera2d;
  }
  if (value == "mediapipe_world") {
    return RetargetMode::kMediaPipeWorld;
  }
  throw std::invalid_argument(
          "retarget_mode must be 'adaptive_analytical', "
          "'single_camera_2d', or 'mediapipe_world'");
}

struct RetargetingConfig
{
  RetargetMode mode{RetargetMode::kAdaptiveAnalytical};
  double filter_min_cutoff{1.2};
  double filter_beta{0.08};
  double max_human_flexion{1.7};
  double abduction_gain{1.0};
  double relative_depth_scale{0.35};
  AdaptiveOptimizerConfig optimizer;
};

class RetargetingPipeline
{
public:
  RetargetingPipeline(
    JointLimits limits,
    const std::string & urdf_path,
    const std::string & hand_type,
    RetargetingConfig config)
  : config_(std::move(config))
  {
    if (config_.mode == RetargetMode::kAdaptiveAnalytical) {
      optimizer_ = std::make_unique<AdaptiveOptimizerAnalytical>(
        std::move(limits),
        urdf_path,
        hand_type,
        config_.optimizer);
    } else {
      retargeter_ = std::make_unique<HandRetargeter>(
        std::move(limits),
        config_.filter_min_cutoff,
        config_.filter_beta,
        config_.max_human_flexion,
        config_.abduction_gain,
        config_.relative_depth_scale);
    }
  }

  LandmarkSpace input_space() const
  {
    return config_.mode == RetargetMode::kMediaPipeWorld ?
           LandmarkSpace::kWorld : LandmarkSpace::kImage;
  }

  std::array<double, kJointCount> calculate(
    const std::array<Vec3, kLandmarkCount> & landmarks,
    const double timestamp_seconds)
  {
    switch (config_.mode) {
      case RetargetMode::kAdaptiveAnalytical:
        return optimizer_->optimize(
          optimizer_->make_target(
            normalize_single_camera_landmarks(
              landmarks,
              config_.relative_depth_scale)));
      case RetargetMode::kSingleCamera2d:
        return retargeter_->calculate_image(landmarks, timestamp_seconds);
      case RetargetMode::kMediaPipeWorld:
        return retargeter_->calculate(landmarks, timestamp_seconds);
    }
    throw std::logic_error("unsupported retarget mode");
  }

private:
  RetargetingConfig config_;
  std::unique_ptr<HandRetargeter> retargeter_;
  std::unique_ptr<AdaptiveOptimizerAnalytical> optimizer_;
};

}  // namespace demo
