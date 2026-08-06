#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <std_srvs/srv/set_bool.hpp>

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
      this->declare_parameter<bool>("auto_start_control", false);
    write_hz_ = this->declare_parameter<double>("write_hz", 30.0);
    state_read_hz_ = this->declare_parameter<double>("state_read_hz", 10.0);
    max_command_velocity_ =
      this->declare_parameter<double>("max_command_velocity", 1.5);
    command_timeout_ms_ =
      this->declare_parameter<int>("command_timeout_ms", 300);
    reconnect_period_ms_ =
      this->declare_parameter<int>("reconnect_period_ms", 1000);

    if (write_hz_ <= 0.0) {
      throw std::invalid_argument("write_hz must be positive");
    }
    if (port_ <= 0 || port_ > 65535) {
      throw std::invalid_argument("port must be in the range 1..65535");
    }
    if (max_command_velocity_ <= 0.0) {
      throw std::invalid_argument("max_command_velocity must be positive");
    }
    if (state_read_hz_ <= 0.0) {
      throw std::invalid_argument("state_read_hz must be positive");
    }
    if (command_timeout_ms_ <= 0) {
      throw std::invalid_argument("command_timeout_ms must be positive");
    }
    if (reconnect_period_ms_ <= 0) {
      throw std::invalid_argument("reconnect_period_ms must be positive");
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
    control_service_ = this->create_service<std_srvs::srv::SetBool>(
      "~/set_control",
      std::bind(
        &Dg5fDriver::set_control_callback,
        this,
        std::placeholders::_1,
        std::placeholders::_2));

    const auto period = std::chrono::duration<double>(1.0 / write_hz_);
    timer_ = this->create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(period),
      std::bind(&Dg5fDriver::timer_callback, this));

    if (!dry_run_) {
      reconnect_if_needed(true);
      if (auto_start_control_) {
        std::string message;
        if (!set_control_enabled(true, message)) {
          RCLCPP_ERROR(
            this->get_logger(),
            "Failed to auto-start DG5F control: %s",
            message.c_str());
        }
      }
    }

    RCLCPP_INFO(
      this->get_logger(),
      "DG5F %s driver started; dry_run=%s, control=%s, URDF=%s",
      hand_type_.c_str(),
      dry_run_ ? "true" : "false",
      control_enabled_ ? "enabled" : "DISABLED",
      urdf_path.c_str());

    if (!dry_run_ && !control_enabled_) {
      RCLCPP_WARN(
        this->get_logger(),
        "Hardware is read-only. Arm with: ros2 service call /%s/set_control "
        "std_srvs/srv/SetBool \"{data: true}\"",
        this->get_name());
    }
  }

  ~Dg5fDriver() override
  {
    if (control_enabled_ && client_) {
      try {
        client_->shutdown_control();
      } catch (const std::exception & error) {
        RCLCPP_ERROR(
          this->get_logger(),
          "Failed to stop DG5F control during shutdown: %s",
          error.what());
      }
    }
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

  bool reconnect_if_needed(const bool force = false)
  {
    if (client_ && client_->isConnected()) {
      return true;
    }

    const auto now = std::chrono::steady_clock::now();
    if (!force && has_connection_attempt_ &&
      now - last_connection_attempt_ < std::chrono::milliseconds(reconnect_period_ms_))
    {
      return false;
    }
    last_connection_attempt_ = now;
    has_connection_attempt_ = true;

    try {
      auto client = std::make_unique<DG5F_TCP>(
        ip_,
        static_cast<uint16_t>(port_));
      client->connect();

      const auto current_position = client->get_position_rad();
      if (current_position.size() != kJointCount) {
        throw std::runtime_error("DG5F returned an invalid joint count");
      }
      last_command_position_ = current_position;

      client_ = std::move(client);
      RCLCPP_INFO(
        this->get_logger(),
        "Connected to DG5F at %s:%d",
        ip_.c_str(),
        port_);
      return true;
    } catch (const std::exception & error) {
      RCLCPP_ERROR_THROTTLE(
        this->get_logger(),
        *this->get_clock(),
        1000,
        "DG5F connection failed: %s",
        error.what());
      client_.reset();
      control_enabled_ = false;
      return false;
    }
  }

  void mark_connection_lost()
  {
    client_.reset();
    if (control_enabled_) {
      control_enabled_ = false;
      RCLCPP_ERROR(
        this->get_logger(),
        "DG5F communication was lost; control is now DISABLED and must be "
        "armed again manually");
    }
  }

  bool set_control_enabled(const bool enabled, std::string & message)
  {
    if (dry_run_) {
      message = "driver is in dry_run mode; no hardware control is available";
      return false;
    }

    if (!enabled) {
      control_enabled_ = false;
      {
        std::lock_guard<std::mutex> lock(target_mutex_);
        has_target_ = false;
      }

      if (!client_) {
        message = "control disabled; DG5F is not connected";
        return true;
      }

      try {
        client_->shutdown_control();
        message = "DG5F control disabled";
        RCLCPP_WARN(this->get_logger(), "%s", message.c_str());
        return true;
      } catch (const std::exception & error) {
        message = std::string("control disabled locally, but stop command failed: ") +
          error.what();
        mark_connection_lost();
        return false;
      }
    }

    if (control_enabled_) {
      message = "DG5F control is already enabled";
      return true;
    }
    if (!reconnect_if_needed(true) || !client_) {
      message = "cannot enable control because DG5F is not connected";
      return false;
    }

    try {
      const auto current_position = client_->get_position_rad();
      if (current_position.size() != kJointCount) {
        throw std::runtime_error("DG5F returned an invalid joint count");
      }
      last_command_position_ = current_position;
      {
        std::lock_guard<std::mutex> lock(target_mutex_);
        has_target_ = false;
      }
      client_->start_control();
      control_enabled_ = true;
      message = "DG5F control enabled; waiting for a fresh target frame";
      RCLCPP_WARN(this->get_logger(), "%s", message.c_str());
      return true;
    } catch (const std::exception & error) {
      message = std::string("failed to enable DG5F control: ") + error.what();
      mark_connection_lost();
      return false;
    }
  }

  void set_control_callback(
    const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
    std::shared_ptr<std_srvs::srv::SetBool::Response> response)
  {
    response->success = set_control_enabled(request->data, response->message);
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

    if (!dry_run_) {
      reconnect_if_needed();
    }

    if (!target.empty() && (dry_run_ || control_enabled_)) {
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
          mark_connection_lost();
        }
      }
    }

    const bool should_read_state = !has_state_read_time_ ||
      (now - last_state_read_time_).seconds() >= 1.0 / state_read_hz_;
    if (!dry_run_ && client_ && should_read_state) {
      last_state_read_time_ = now;
      has_state_read_time_ = true;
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
        mark_connection_lost();
      }
    }
  }

  std::string ip_;
  int port_{502};
  std::string hand_type_;
  bool dry_run_{true};
  bool auto_start_control_{false};
  bool control_enabled_{false};
  double write_hz_{30.0};
  double state_read_hz_{10.0};
  double max_command_velocity_{1.5};
  int command_timeout_ms_{300};
  int reconnect_period_ms_{1000};

  demo::JointLimits limits_;
  std::unique_ptr<DG5F_TCP> client_;

  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr publisher_;
  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr subscription_;
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr control_service_;

  std::mutex target_mutex_;
  std::vector<double> target_position_;
  std::vector<double> last_command_position_;
  bool has_target_{false};
  bool has_write_time_{false};
  bool has_state_read_time_{false};
  bool has_connection_attempt_{false};
  rclcpp::Time last_target_time_;
  rclcpp::Time last_write_time_;
  rclcpp::Time last_state_read_time_;
  std::chrono::steady_clock::time_point last_connection_attempt_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<Dg5fDriver>());
  rclcpp::shutdown();
  return 0;
}
