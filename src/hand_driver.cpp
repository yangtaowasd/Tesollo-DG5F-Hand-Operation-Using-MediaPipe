#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>

#include "demo/dg5f_operator_TCP.hpp"
#include "demo/urdf_joint_limits.hpp"

namespace
{

constexpr std::size_t kJointCount = 20;

}  // namespace

class Dg5fDriver : public rclcpp::Node
{
public:
  Dg5fDriver()
  : Node("hand_driver")
  {
    ip_ = this->declare_parameter<std::string>("ip", "169.254.186.72");
    port_ = this->declare_parameter<int>("port", 502);
    hand_type_ = this->declare_parameter<std::string>("hand_type", "right");
    const auto urdf_path =
      this->declare_parameter<std::string>(
      "urdf_path", demo::default_dg5f_urdf_path());
    const auto target_topic =
      this->declare_parameter<std::string>("target_joint_topic", "/target_joint");
    const auto joint_state_topic =
      this->declare_parameter<std::string>("joint_state_topic", "/joint_states");

    dry_run_ = this->declare_parameter<bool>("dry_run", true);
    auto_start_control_ =
      this->declare_parameter<bool>("auto_start_control", true);
    write_hz_ = this->declare_parameter<double>("write_hz", 30.0);
    max_command_velocity_ =
      this->declare_parameter<double>("max_command_velocity", 1.5);
    command_timeout_ms_ =
      this->declare_parameter<int>("command_timeout_ms", 300);

    if (write_hz_ <= 0.0) {
      throw std::invalid_argument("write_hz must be positive");
    }
    if (max_command_velocity_ <= 0.0) {
      throw std::invalid_argument("max_command_velocity must be positive");
    }

    limits_ = demo::load_dg5f_joint_limits(urdf_path, hand_type_);
    target_position_.assign(kJointCount, 0.0);
    last_command_position_.assign(kJointCount, 0.0);

    publisher_ = this->create_publisher<sensor_msgs::msg::JointState>(
      joint_state_topic,
      10);
    subscription_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
      target_topic,
      10,
      std::bind(&Dg5fDriver::target_callback, this, std::placeholders::_1));

    const auto period = std::chrono::duration<double>(1.0 / write_hz_);
    timer_ = this->create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(period),
      std::bind(&Dg5fDriver::timer_callback, this));

    if (!dry_run_) {
      reconnect_if_needed();
    }

    RCLCPP_INFO(
      this->get_logger(),
      "DG5F %s driver started; dry_run=%s, URDF=%s",
      hand_type_.c_str(),
      dry_run_ ? "true" : "false",
      urdf_path.c_str());
  }

private:
  void target_callback(
    const std_msgs::msg::Float32MultiArray::ConstSharedPtr msg)
  {
    if (msg->data.size() != kJointCount) {
      RCLCPP_WARN(
        this->get_logger(),
        "Invalid target size: got %zu values, expected %zu",
        msg->data.size(),
        kJointCount);
      return;
    }

    std::vector<double> target(kJointCount);
    for (std::size_t i = 0; i < target.size(); ++i) {
      const double value = static_cast<double>(msg->data[i]);
      if (!std::isfinite(value)) {
        RCLCPP_WARN(this->get_logger(), "Non-finite target at joint %zu", i);
        return;
      }
      target[i] = demo::clamp_to_joint(limits_, i, value);
    }

    std::lock_guard<std::mutex> lock(target_mutex_);
    target_position_ = std::move(target);
    last_target_time_ = this->now();
    has_target_ = true;
  }

  std::vector<double> apply_velocity_limit(
    const std::vector<double> & target,
    const double dt)
  {
    std::vector<double> output = target;
    for (std::size_t i = 0; i < output.size(); ++i) {
      const double velocity_limit =
        std::min(limits_.velocity[i], max_command_velocity_);
      const double max_step = velocity_limit * dt;
      output[i] = std::clamp(
        target[i],
        last_command_position_[i] - max_step,
        last_command_position_[i] + max_step);
      output[i] = demo::clamp_to_joint(limits_, i, output[i]);
    }
    last_command_position_ = output;
    return output;
  }

  void reconnect_if_needed()
  {
    if (client_ && client_->isConnected()) {
      return;
    }

    try {
      auto client = std::make_unique<DG5F_TCP>(
        ip_,
        static_cast<uint16_t>(port_));
      client->connect();

      if (auto_start_control_) {
        client->start_control();
      }

      const auto current_position = client->get_position_rad();
      if (current_position.size() == kJointCount) {
        last_command_position_ = current_position;
      }

      client_ = std::move(client);
      RCLCPP_INFO(
        this->get_logger(),
        "Connected to DG5F at %s:%d",
        ip_.c_str(),
        port_);
    } catch (const std::exception & error) {
      RCLCPP_ERROR_THROTTLE(
        this->get_logger(),
        *this->get_clock(),
        1000,
        "DG5F connection failed: %s",
        error.what());
      client_.reset();
    }
  }

  void publish_joint_state(const std::vector<double> & position)
  {
    sensor_msgs::msg::JointState state;
    state.header.stamp = this->now();
    state.name = limits_.names;
    state.position = position;
    publisher_->publish(state);
  }

  void print_dry_run(const std::vector<double> & position)
  {
    std::ostringstream output;
    output << "dry_run target rad:";
    for (std::size_t i = 0; i < position.size(); ++i) {
      if (i % 4 == 0) {
        output << "\n  ";
      }
      output << limits_.names[i] << '=' << position[i] << ' ';
    }
    RCLCPP_INFO_THROTTLE(
      this->get_logger(),
      *this->get_clock(),
      1000,
      "%s",
      output.str().c_str());
  }

  void timer_callback()
  {
    const auto now = this->now();
    std::vector<double> target;

    {
      std::lock_guard<std::mutex> lock(target_mutex_);
      if (has_target_) {
        const double age_ms = (now - last_target_time_).seconds() * 1000.0;
        if (age_ms <= command_timeout_ms_) {
          target = target_position_;
        } else {
          RCLCPP_WARN_THROTTLE(
            this->get_logger(),
            *this->get_clock(),
            1000,
            "Target timeout (%.0f ms); holding the last safe command",
            age_ms);
        }
      }
    }

    const double dt = has_write_time_ ?
      std::clamp((now - last_write_time_).seconds(), 1e-3, 0.2) :
      1.0 / write_hz_;
    last_write_time_ = now;
    has_write_time_ = true;

    if (!target.empty()) {
      if (!dry_run_) {
        reconnect_if_needed();
      }

      const auto command = apply_velocity_limit(target, dt);
      if (dry_run_) {
        print_dry_run(command);
        publish_joint_state(command);
      } else if (client_) {
        try {
          client_->set_position_rad(command);
        } catch (const std::exception & error) {
          RCLCPP_ERROR(
            this->get_logger(),
            "Failed to write DG5F target: %s",
            error.what());
          client_.reset();
        }
      }
    }

    if (!dry_run_ && client_) {
      try {
        const auto data = client_->get_data();
        sensor_msgs::msg::JointState state;
        state.header.stamp = this->now();
        state.name = limits_.names;
        state.position = data.position;
        state.velocity = data.velocity;
        state.effort = data.current;
        publisher_->publish(state);
      } catch (const std::exception & error) {
        RCLCPP_ERROR_THROTTLE(
          this->get_logger(),
          *this->get_clock(),
          1000,
          "Failed to read DG5F state: %s",
          error.what());
        client_.reset();
      }
    }
  }

  std::string ip_;
  int port_{502};
  std::string hand_type_;
  bool dry_run_{true};
  bool auto_start_control_{true};
  double write_hz_{30.0};
  double max_command_velocity_{1.5};
  int command_timeout_ms_{300};

  demo::JointLimits limits_;
  std::unique_ptr<DG5F_TCP> client_;

  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr publisher_;
  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr subscription_;

  std::mutex target_mutex_;
  std::vector<double> target_position_;
  std::vector<double> last_command_position_;
  bool has_target_{false};
  bool has_write_time_{false};
  rclcpp::Time last_target_time_;
  rclcpp::Time last_write_time_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<Dg5fDriver>());
  rclcpp::shutdown();
  return 0;
}
