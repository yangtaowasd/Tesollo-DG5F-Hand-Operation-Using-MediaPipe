#include <chrono>
#include <memory>
#include <vector>
#include <utility>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"

#include "cv_bridge/cv_bridge.h"
#include "opencv2/opencv.hpp"

class SimpleCameraDrawNode : public rclcpp::Node
{
public:
  SimpleCameraDrawNode()
  : Node("simple_camera_draw_node")
  {
    image_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
      "/camera/image_raw",
      10
    );

    landmark_sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
      "/hand_landmarks",
      10,
      std::bind(&SimpleCameraDrawNode::landmark_callback, this, std::placeholders::_1)
    );

    cap_.open(0);

    if (!cap_.isOpened()) {
      RCLCPP_ERROR(this->get_logger(), "Failed to open camera.");
      return;
    }

    timer_ = this->create_wall_timer(
      std::chrono::milliseconds(30),
      std::bind(&SimpleCameraDrawNode::timer_callback, this)
    );
  }

private:
  struct Point3
  {
    float x;
    float y;
    float z;
  };

  void landmark_callback(const std_msgs::msg::Float32MultiArray::SharedPtr msg)
  {
    latest_landmarks_.clear();

    if (msg->data.size() != 63) {
      return;
    }

    for (int i = 0; i < 21; i++) {
      Point3 p;
      p.x = msg->data[i * 3 + 0];
      p.y = msg->data[i * 3 + 1];
      p.z = msg->data[i * 3 + 2];
      latest_landmarks_.push_back(p);
    }
  }

  void timer_callback()
  {
    cv::Mat frame;
    cap_ >> frame;

    if (frame.empty()) {
      return;
    }

    std_msgs::msg::Header header;
    header.stamp = this->now();
    header.frame_id = "camera_frame";

    auto img_msg = cv_bridge::CvImage(
      header,
      "bgr8",
      frame
    ).toImageMsg();

    image_pub_->publish(*img_msg);

    draw_landmarks(frame);

    cv::imshow("camera_with_landmarks", frame);

    if (cv::waitKey(1) == 27) {
      rclcpp::shutdown();
    }
  }

  void draw_landmarks(cv::Mat & frame)
  {
    if (latest_landmarks_.size() != 21) {
      return;
    }

    static const std::vector<std::pair<int, int>> connections = {
      {0, 1}, {1, 2}, {2, 3}, {3, 4},
      {0, 5}, {5, 6}, {6, 7}, {7, 8},
      {0, 9}, {9, 10}, {10, 11}, {11, 12},
      {0, 13}, {13, 14}, {14, 15}, {15, 16},
      {0, 17}, {17, 18}, {18, 19}, {19, 20},
      {5, 9}, {9, 13}, {13, 17}
    };

    for (const auto & c : connections) {
      int i = c.first;
      int j = c.second;

      cv::Point p1(
        latest_landmarks_[i].x * frame.cols,
        latest_landmarks_[i].y * frame.rows
      );

      cv::Point p2(
        latest_landmarks_[j].x * frame.cols,
        latest_landmarks_[j].y * frame.rows
      );

      cv::line(frame, p1, p2, cv::Scalar(255, 0, 0), 2);
    }

    for (int i = 0; i < 21; i++) {
      cv::Point p(
        latest_landmarks_[i].x * frame.cols,
        latest_landmarks_[i].y * frame.rows
      );

      cv::circle(frame, p, 4, cv::Scalar(0, 255, 0), -1);
    }
  }

private:
  cv::VideoCapture cap_;

  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_pub_;
  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr landmark_sub_;
  rclcpp::TimerBase::SharedPtr timer_;

  std::vector<Point3> latest_landmarks_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<SimpleCameraDrawNode>());
  rclcpp::shutdown();
  return 0;
}