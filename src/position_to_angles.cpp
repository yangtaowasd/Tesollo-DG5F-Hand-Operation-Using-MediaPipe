#include <array>
#include <memory>
#include <stdexcept>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>

#include "demo/adaptive_optimizer.hpp"
#include "demo/hand_retargeting.hpp"
#include "demo/urdf_joint_limits.hpp"

namespace
{

constexpr std::size_t kValuesPerLandmark = 3;
constexpr std::size_t kValuesPerHand = demo::kLandmarkCount * kValuesPerLandmark;

}  // namespace

class PositionToAngles : public rclcpp::Node
{
public:
  PositionToAngles()
  : Node("position_to_angles")
  {
    const auto retarget_mode =
      this->declare_parameter<std::string>("retarget_mode", "adaptive_analytical");
    const auto world_landmarks_topic =
      this->declare_parameter<std::string>(
      "world_landmarks_topic", "/hand_world_landmarks");
    const auto image_landmarks_topic =
      this->declare_parameter<std::string>(
      "image_landmarks_topic", "/hand_image_landmarks");
    const auto target_joint_topic =
      this->declare_parameter<std::string>("target_joint_topic", "/target_joint");
    const auto urdf_path =
      this->declare_parameter<std::string>(
      "urdf_path", demo::default_dg5f_urdf_path());
    const auto hand_type =
      this->declare_parameter<std::string>("hand_type", "right");
    const double filter_min_cutoff =
      this->declare_parameter<double>("filter_min_cutoff", 1.2);
    const double filter_beta =
      this->declare_parameter<double>("filter_beta", 0.08);
    const double max_human_flexion =
      this->declare_parameter<double>("max_human_flexion", 1.7);
    const double abduction_gain =
      this->declare_parameter<double>("abduction_gain", 1.0);
    relative_depth_scale_ =
      this->declare_parameter<double>("relative_depth_scale", 0.35);
    demo::AdaptiveOptimizerConfig optimizer_config;
    optimizer_config.huber_delta_cm =
      this->declare_parameter<double>("optimizer.huber_delta_cm", 2.0);
    optimizer_config.huber_direction_delta =
      this->declare_parameter<double>("optimizer.huber_direction_delta", 0.5);
    optimizer_config.norm_delta =
      this->declare_parameter<double>("optimizer.norm_delta", 0.06);
    optimizer_config.position_weight =
      this->declare_parameter<double>("optimizer.position_weight", 1.0);
    optimizer_config.direction_weight =
      this->declare_parameter<double>("optimizer.direction_weight", 10.0);
    optimizer_config.full_hand_weight =
      this->declare_parameter<double>("optimizer.full_hand_weight", 1.0);
    optimizer_config.pinch_distance_near_cm =
      this->declare_parameter<double>("optimizer.pinch_distance_near_cm", 2.0);
    optimizer_config.pinch_distance_far_cm =
      this->declare_parameter<double>("optimizer.pinch_distance_far_cm", 4.0);
    optimizer_config.maximum_tip_mix =
      this->declare_parameter<double>("optimizer.maximum_tip_mix", 0.7);
    optimizer_config.maximum_evaluations =
      this->declare_parameter<int>("optimizer.maximum_evaluations", 50);
    optimizer_config.absolute_tolerance =
      this->declare_parameter<double>("optimizer.absolute_tolerance", 1e-4);

    if (retarget_mode == "single_camera_2d" ||
      retarget_mode == "adaptive_analytical")
    {
      use_image_landmarks_ = true;
      use_adaptive_optimizer_ = retarget_mode == "adaptive_analytical";
    } else if (retarget_mode != "mediapipe_world") {
      throw std::invalid_argument(
              "retarget_mode must be 'adaptive_analytical', "
              "'single_camera_2d', or 'mediapipe_world'");
    }
    const auto & landmarks_topic =
      use_image_landmarks_ ? image_landmarks_topic : world_landmarks_topic;

    const auto limits = demo::load_dg5f_joint_limits(urdf_path, hand_type);
    if (use_adaptive_optimizer_) {
      optimizer_ = std::make_unique<demo::AdaptiveOptimizerAnalytical>(
        limits,
        urdf_path,
        hand_type,
        optimizer_config);
    } else {
      retargeter_ = std::make_unique<demo::HandRetargeter>(
        limits,
        filter_min_cutoff,
        filter_beta,
        max_human_flexion,
        abduction_gain,
        relative_depth_scale_);
    }

    landmarks_sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
      landmarks_topic,
      10,
      std::bind(&PositionToAngles::landmarks_callback, this, std::placeholders::_1));

    target_joint_pub_ = this->create_publisher<std_msgs::msg::Float32MultiArray>(
      target_joint_topic,
      10);

    RCLCPP_INFO(
      this->get_logger(),
      "Retargeting %s hand in %s mode from %s; URDF: %s",
      hand_type.c_str(),
      retarget_mode.c_str(),
      landmarks_topic.c_str(),
      urdf_path.c_str());
  }

private:
  void landmarks_callback(
    const std_msgs::msg::Float32MultiArray::ConstSharedPtr msg)
  {
    if (msg->data.size() < kValuesPerHand) {
      RCLCPP_WARN_THROTTLE(
        this->get_logger(),
        *this->get_clock(),
        1000,
        "Invalid landmark array: got %zu values, expected at least %zu",
        msg->data.size(),
        kValuesPerHand);
      return;
    }

    std::array<demo::Vec3, demo::kLandmarkCount> landmarks;
    for (std::size_t i = 0; i < landmarks.size(); ++i) {
      landmarks[i] = {
        msg->data[i * kValuesPerLandmark],
        msg->data[i * kValuesPerLandmark + 1],
        msg->data[i * kValuesPerLandmark + 2]
      };
    }

    try {
      std::array<double, demo::kJointCount> target;
      if (use_adaptive_optimizer_) {
        const auto normalized = demo::normalize_single_camera_landmarks(
          landmarks,
          relative_depth_scale_);
        target = optimizer_->optimize(optimizer_->make_target(normalized));
      } else {
        const double timestamp = this->get_clock()->now().seconds();
        target = use_image_landmarks_ ?
          retargeter_->calculate_image(landmarks, timestamp) :
          retargeter_->calculate(landmarks, timestamp);
      }

      std_msgs::msg::Float32MultiArray output;
      output.data.assign(target.begin(), target.end());
      target_joint_pub_->publish(output);
    } catch (const std::exception & error) {
      RCLCPP_WARN_THROTTLE(
        this->get_logger(),
        *this->get_clock(),
        1000,
        "Rejected invalid landmark frame: %s",
        error.what());
    }
  }

  std::unique_ptr<demo::HandRetargeter> retargeter_;
  std::unique_ptr<demo::AdaptiveOptimizerAnalytical> optimizer_;
  bool use_image_landmarks_{false};
  bool use_adaptive_optimizer_{false};
  double relative_depth_scale_{0.35};
  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr landmarks_sub_;
  rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr target_joint_pub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<PositionToAngles>());
  rclcpp::shutdown();
  return 0;
}
