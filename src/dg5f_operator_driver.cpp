#include <memory>
#include <thread>
#include <mutex>
#include <vector>
#include <string>
#include <iostream>

#include "demo/dg5f_operator_TCP.hpp"

#include "rclcpp/executors/multi_threaded_executor.hpp"
#include "rclcpp/rclcpp.hpp"

#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"

using namespace std::chrono_literals;

std::vector<std::string> joint_names_left = {
    "lj_dg_1_1", "lj_dg_1_2", "lj_dg_1_3", "lj_dg_1_4",
    "lj_dg_2_1", "lj_dg_2_2", "lj_dg_2_3", "lj_dg_2_4",
    "lj_dg_3_1", "lj_dg_3_2", "lj_dg_3_3", "lj_dg_3_4",
    "lj_dg_4_1", "lj_dg_4_2", "lj_dg_4_3", "lj_dg_4_4",
    "lj_dg_5_1", "lj_dg_5_2", "lj_dg_5_3", "lj_dg_5_4"
};

std::vector<std::string> joint_names_right = {
    "rj_dg_1_1", "rj_dg_1_2", "rj_dg_1_3", "rj_dg_1_4",
    "rj_dg_2_1", "rj_dg_2_2", "rj_dg_2_3", "rj_dg_2_4",
    "rj_dg_3_1", "rj_dg_3_2", "rj_dg_3_3", "rj_dg_3_4",
    "rj_dg_4_1", "rj_dg_4_2", "rj_dg_4_3", "rj_dg_4_4",
    "rj_dg_5_1", "rj_dg_5_2", "rj_dg_5_3", "rj_dg_5_4"
};

class dg5fDriver : public rclcpp::Node {
public:
  dg5fDriver() : Node("hand_driver") {
    this->declare_parameter<std::string>("ip", "169.254.186.72");
    this->declare_parameter<int>("port", 502);
    this->declare_parameter<std::string>("hand_type", "right");

    this->get_parameter("ip", ip_);
    this->get_parameter("port", port_);
    this->get_parameter("hand_type", hand_type_);

    latest_target_.resize(20, 0.0);

    publisher_ = this->create_publisher<sensor_msgs::msg::JointState>(
        "/joint_states", 10);

    subscription_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
        "/target_joint",
        10,
        std::bind(&dg5fDriver::topic_callback, this, std::placeholders::_1));

    try {
      delto_client_ = std::make_unique<DG5F_TCP>(ip_, port_);
      delto_client_->connect();
      delto_client_->start_control();

      RCLCPP_INFO(
          this->get_logger(),
          "Connected to DG5F: ip=%s, port=%d, hand_type=%s",
          ip_.c_str(), port_, hand_type_.c_str());

    } catch (const boost::system::system_error& e) {
      RCLCPP_ERROR(
          this->get_logger(),
          "DG5F connect failed: %s",
          e.what());

      throw;
    } catch (const std::exception& e) {
      RCLCPP_ERROR(
          this->get_logger(),
          "DG5F init failed: %s",
          e.what());

      throw;
    }

    // 固定 50Hz 写机械手
    // 不要在 topic_callback 里直接写 TCP
    write_timer_ = this->create_wall_timer(
        2ms,
        std::bind(&dg5fDriver::write_callback, this));

    // 固定 20Hz 读机械手状态
    state_timer_ = this->create_wall_timer(
        500ms,
        std::bind(&dg5fDriver::state_callback, this));
  }

  ~dg5fDriver() {
    if (write_timer_) {
      write_timer_->cancel();
    }

    if (state_timer_) {
      state_timer_->cancel();
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    std::lock_guard<std::mutex> lock(client_mutex_);
    delto_client_.reset();
  }

private:
  // 这里只保存最新目标，不直接写机械手
  void topic_callback(const std_msgs::msg::Float32MultiArray::SharedPtr msg) {
    if (msg->data.size() != 20) {
      RCLCPP_WARN(
          this->get_logger(),
          "target_joint size must be 20, but got %zu",
          msg->data.size());
      return;
    }

    std::vector<double> target(20, 0.0);

    for (int i = 0; i < 20; ++i) {
      target[i] = static_cast<double>(msg->data[i]);
    }

    {
      std::lock_guard<std::mutex> lock(target_mutex_);
      latest_target_ = target;
      has_target_ = true;
    }
  }

  // 固定周期写机械手
  void write_callback() {
    std::vector<double> target;

    {
      std::lock_guard<std::mutex> lock(target_mutex_);

      if (!has_target_) {
        return;
      }

      target = latest_target_;
    }

    try {
      std::lock_guard<std::mutex> lock(client_mutex_);

      if (!delto_client_) {
        return;
      }

      delto_client_->set_position_rad(target);

    } catch (const std::exception& e) {
      RCLCPP_WARN(
          this->get_logger(),
          "set_position_rad failed: %s",
          e.what());
    }
  }

  // 固定周期读机械手状态
  void state_callback() {
    ReceivedData local_data;

    try {
      {
        std::lock_guard<std::mutex> lock(client_mutex_);

        if (!delto_client_) {
          return;
        }

        local_data = delto_client_->get_data();
      }

    } catch (const std::exception& e) {
      RCLCPP_WARN(
          this->get_logger(),
          "get_data failed: %s",
          e.what());
      return;
    }

    auto joint_state = sensor_msgs::msg::JointState();
    joint_state.header.stamp = this->get_clock()->now();

    if (hand_type_ == "left") {
      joint_state.name = joint_names_left;
    } else if (hand_type_ == "right") {
      joint_state.name = joint_names_right;
    } else {
      RCLCPP_ERROR(
          this->get_logger(),
          "Invalid hand type: %s",
          hand_type_.c_str());
      return;
    }

    joint_state.position = local_data.position;
    joint_state.velocity = local_data.velocity;
    joint_state.effort = local_data.current;

    publisher_->publish(joint_state);
  }

private:
  std::string ip_;
  int port_;
  std::string hand_type_;

  std::unique_ptr<DG5F_TCP> delto_client_;

  // 防止 get_data 和 set_position_rad 同时访问 TCP
  std::mutex client_mutex_;

  // 保存最新目标
  std::mutex target_mutex_;
  std::vector<double> latest_target_;
  bool has_target_ = false;

  rclcpp::TimerBase::SharedPtr write_timer_;
  rclcpp::TimerBase::SharedPtr state_timer_;

  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr publisher_;
  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr subscription_;
};

int main(int argc, char* argv[]) {
  rclcpp::init(argc, argv);

  // 这里保留 MultiThreadedExecutor 可以。
  // 因为 get_data / set_position_rad 已经用 client_mutex_ 保护了。
  rclcpp::executors::MultiThreadedExecutor executor(
      rclcpp::ExecutorOptions(),
      2);

  auto node = std::make_shared<dg5fDriver>();

  executor.add_node(node);
  executor.spin();

  rclcpp::shutdown();
  return 0;
}