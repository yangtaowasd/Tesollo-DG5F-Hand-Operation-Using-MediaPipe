#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include "rclcpp/rclcpp.hpp"

#include "sensor_msgs/msg/image.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"

#include "cv_bridge/cv_bridge.h"
#include "opencv2/opencv.hpp"

using namespace std::chrono_literals;

class ImagePubLandmarkSub : public rclcpp::Node
{
public:
  ImagePubLandmarkSub()
  : Node("demo_node")
  {
    this->declare_parameter<std::string>(
      "image_path",
      "/home/yang/demo_ws/src/demo/images/image.jpg"
    );

    this->declare_parameter<std::string>(
      "image_topic",
      "/camera/image_raw"
    );

    this->declare_parameter<std::string>(
      "landmark_topic",
      "/hand_landmarks"
    );

    this->declare_parameter<double>(
      "publish_rate",
      1.0
    );

    image_path_ = this->get_parameter("image_path").as_string();
    image_topic_ = this->get_parameter("image_topic").as_string();
    landmark_topic_ = this->get_parameter("landmark_topic").as_string();
    double publish_rate = this->get_parameter("publish_rate").as_double();

    image_ = cv::imread(image_path_, cv::IMREAD_COLOR);

    if (image_.empty()) {
      RCLCPP_ERROR(
        this->get_logger(),
        "Failed to read image: %s",
        image_path_.c_str()
      );
    } else {
      RCLCPP_INFO(
        this->get_logger(),
        "Image loaded: %s",
        image_path_.c_str()
      );
    }

    image_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
      image_topic_,
      10
    );

    landmark_sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
      landmark_topic_,
      10,
      std::bind(&ImagePubLandmarkSub::landmark_callback, this, std::placeholders::_1)
    );

    auto period_ms = static_cast<int>(1000.0 / publish_rate);

    timer_ = this->create_wall_timer(
      std::chrono::milliseconds(period_ms),
      std::bind(&ImagePubLandmarkSub::publish_image, this)
    );

    RCLCPP_INFO(this->get_logger(), "C++ image pub / landmark sub node started.");
    RCLCPP_INFO(this->get_logger(), "Publish image: %s", image_topic_.c_str());
    RCLCPP_INFO(this->get_logger(), "Subscribe landmarks: %s", landmark_topic_.c_str());
  }

private:
  void publish_image()
  {
    if (image_.empty()) {
      return;
    }

    std_msgs::msg::Header header;
    header.stamp = this->now();
    header.frame_id = "camera_frame";

    auto msg = cv_bridge::CvImage(
      header,
      "bgr8",
      image_
    ).toImageMsg();

    image_pub_->publish(*msg);

    RCLCPP_INFO(this->get_logger(), "Image published.");
  }

  void landmark_callback(const std_msgs::msg::Float32MultiArray::SharedPtr msg)
  {
    const auto & data = msg->data;

    if (data.empty()) {
      RCLCPP_INFO(this->get_logger(), "No landmark data received.");
      return;
    }

    if (data.size() % 3 != 0) {
      RCLCPP_WARN(
        this->get_logger(),
        "Invalid landmark data length: %zu",
        data.size()
      );
      return;
    }

    size_t landmark_count = data.size() / 3;

    RCLCPP_INFO(
      this->get_logger(),
      "Received %zu landmarks.",
      landmark_count
    );

    for (size_t i = 0; i < landmark_count; i++) {
      float x = data[i * 3 + 0];
      float y = data[i * 3 + 1];
      float z = data[i * 3 + 2];

      RCLCPP_INFO(
        this->get_logger(),
        "Landmark %zu: x=%.4f, y=%.4f, z=%.4f",
        i,
        x,
        y,
        z
      );
    }
  }

private:
  std::string image_path_;
  std::string image_topic_;
  std::string landmark_topic_;

  cv::Mat image_;

  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_pub_;
  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr landmark_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);

  auto node = std::make_shared<ImagePubLandmarkSub>();

  rclcpp::spin(node);

  rclcpp::shutdown();

  return 0;
}