#include <array>
#include <memory>
#include <stdexcept>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>

#include "demo/retargeting_pipeline.hpp"
#include "demo/urdf_joint_limits.hpp"

namespace
{

constexpr std::size_t kValuesPerLandmark = 3;
constexpr std::size_t kValuesPerHand = demo::kLandmarkCount * kValuesPerLandmark;

struct NodeParameters
{
  std::string retarget_mode;
  std::string world_landmarks_topic;
  std::string image_landmarks_topic;
  std::string target_joint_topic;
  std::string urdf_path;
  std::string hand_type;
  demo::RetargetingConfig retargeting;
};

}  // namespace

class PositionToAngles : public rclcpp::Node
{
public:
  PositionToAngles()
  : Node("position_to_angles")
  {
    const NodeParameters parameters = declare_parameters();
    pipeline_ = std::make_unique<demo::RetargetingPipeline>(
      demo::load_dg5f_joint_limits(parameters.urdf_path, parameters.hand_type),
      parameters.urdf_path,
      parameters.hand_type,
      parameters.retargeting);
    const std::string & landmarks_topic =
      pipeline_->input_space() == demo::LandmarkSpace::kImage ?
      parameters.image_landmarks_topic : parameters.world_landmarks_topic;

    landmarks_sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
      landmarks_topic,
      10,
      std::bind(&PositionToAngles::landmarks_callback, this, std::placeholders::_1));

    target_joint_pub_ = this->create_publisher<std_msgs::msg::Float32MultiArray>(
      parameters.target_joint_topic,
      10);

    RCLCPP_INFO(
      this->get_logger(),
      "Retargeting %s hand in %s mode from %s; URDF: %s",
      parameters.hand_type.c_str(),
      parameters.retarget_mode.c_str(),
      landmarks_topic.c_str(),
      parameters.urdf_path.c_str());
  }

private:
  NodeParameters declare_parameters()
  {
    NodeParameters parameters;
    parameters.retarget_mode =
      this->declare_parameter<std::string>("retarget_mode", "adaptive_analytical");
    parameters.retargeting.mode =
      demo::parse_retarget_mode(parameters.retarget_mode);
    parameters.world_landmarks_topic =
      this->declare_parameter<std::string>(
      "world_landmarks_topic", "/hand_world_landmarks");
    parameters.image_landmarks_topic =
      this->declare_parameter<std::string>(
      "image_landmarks_topic", "/hand_image_landmarks");
    parameters.target_joint_topic =
      this->declare_parameter<std::string>("target_joint_topic", "/target_joint");
    parameters.urdf_path =
      this->declare_parameter<std::string>(
      "urdf_path", demo::default_dg5f_urdf_path());
    parameters.hand_type =
      this->declare_parameter<std::string>("hand_type", "right");
    parameters.retargeting.filter_min_cutoff =
      this->declare_parameter<double>("filter_min_cutoff", 1.2);
    parameters.retargeting.filter_beta =
      this->declare_parameter<double>("filter_beta", 0.08);
    parameters.retargeting.max_human_flexion =
      this->declare_parameter<double>("max_human_flexion", 1.7);
    parameters.retargeting.abduction_gain =
      this->declare_parameter<double>("abduction_gain", 1.0);
    parameters.retargeting.relative_depth_scale =
      this->declare_parameter<double>("relative_depth_scale", 0.35);

    auto & optimizer = parameters.retargeting.optimizer;
    optimizer.huber_delta_cm =
      this->declare_parameter<double>("optimizer.huber_delta_cm", 2.0);
    optimizer.huber_direction_delta =
      this->declare_parameter<double>("optimizer.huber_direction_delta", 0.5);
    optimizer.norm_delta =
      this->declare_parameter<double>("optimizer.norm_delta", 0.06);
    optimizer.position_weight =
      this->declare_parameter<double>("optimizer.position_weight", 1.0);
    optimizer.direction_weight =
      this->declare_parameter<double>("optimizer.direction_weight", 10.0);
    optimizer.full_hand_weight =
      this->declare_parameter<double>("optimizer.full_hand_weight", 1.0);
    optimizer.pinch_distance_near_cm =
      this->declare_parameter<double>("optimizer.pinch_distance_near_cm", 2.0);
    optimizer.pinch_distance_far_cm =
      this->declare_parameter<double>("optimizer.pinch_distance_far_cm", 4.0);
    optimizer.maximum_tip_mix =
      this->declare_parameter<double>("optimizer.maximum_tip_mix", 0.7);
    optimizer.thumb_specialization_weight =
      this->declare_parameter<double>("optimizer.thumb_specialization_weight", 4.0);
    optimizer.pinky_specialization_weight =
      this->declare_parameter<double>("optimizer.pinky_specialization_weight", 4.0);
    optimizer.maximum_hyperextension =
      this->declare_parameter<double>("optimizer.maximum_hyperextension", 0.0);
    optimizer.maximum_evaluations =
      this->declare_parameter<int>("optimizer.maximum_evaluations", 50);
    optimizer.absolute_tolerance =
      this->declare_parameter<double>("optimizer.absolute_tolerance", 1e-4);
    return parameters;
  }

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
      const auto target = pipeline_->calculate(
        landmarks,
        this->get_clock()->now().seconds());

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

  std::unique_ptr<demo::RetargetingPipeline> pipeline_;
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
