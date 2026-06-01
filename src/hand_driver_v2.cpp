#include <memory>
#include <thread>
#include <iostream>
#include <mutex>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <sstream>
#include <cstdint>

#include "demo/dg5f_operator_TCP.hpp"

#include "rclcpp/executors/multi_threaded_executor.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"
#include "std_msgs/msg/string.hpp"

using namespace std::chrono_literals;

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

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

static double clamp_double(double v, double lo, double hi)
{
  return std::max(lo, std::min(v, hi));
}

class dg5fDriver : public rclcpp::Node
{
public:
  dg5fDriver() : Node("dg5FDriver")
  {
    this->declare_parameter<std::string>("ip", "169.254.186.72");
    this->declare_parameter<int>("port", 502);
    this->declare_parameter<std::string>("hand_type", "right");
    this->declare_parameter<std::string>("joint_prefix", "");

    this->declare_parameter<bool>("dry_run", true);
    this->declare_parameter<bool>("input_degree", false);
    this->declare_parameter<bool>("auto_start_control", true);

    this->declare_parameter<double>("write_hz", 30.0);
    this->declare_parameter<double>("max_step_register_per_write", 10.0);
    this->declare_parameter<int>("command_timeout_ms", 300);

    this->get_parameter("ip", ip_);
    this->get_parameter("port", port_);
    this->get_parameter("joint_prefix", joint_prefix_);
    this->get_parameter("hand_type", hand_type_);

    this->get_parameter("dry_run", dry_run_);
    this->get_parameter("input_degree", input_degree_);
    this->get_parameter("auto_start_control", auto_start_control_);

    this->get_parameter("write_hz", write_hz_);
    this->get_parameter("max_step_register_per_write", max_step_register_per_write_);
    this->get_parameter("command_timeout_ms", command_timeout_ms_);

    if (hand_type_ == "left") {
      joint_names_ = joint_names_left;
    } else {
      joint_names_ = joint_names_right;
    }

    /*
      你的 DG5F 零点是：
      register 全 0 =
        大拇指横着
        其余四指并拢伸直

      所以 zero_register 全部必须是 0。
    */
    std::vector<int64_t> default_zero_register = {
      0, 0, 0, 0,
      0, 0, 0, 0,
      0, 0, 0, 0,
      0, 0, 0, 0,
      0, 0, 0, 0
    };

    std::vector<int64_t> default_min_register = {
      0, 0, 0, 0,
      0, 0, 0, 0,
      0, 0, 0, 0,
      0, 0, 0, 0,
      0, 0, 0, 0
    };

    std::vector<int64_t> default_max_register = {
      1000, 1000, 1000, 1000,
      1000, 1000, 1000, 1000,
      1000, 1000, 1000, 1000,
      1000, 1000, 1000, 1000,
      1000, 1000, 1000, 1000
    };

    /*
      只反大拇指 yaw。
      [0] = thumb yaw
      其他关节保持正向。
    */
    std::vector<double> default_direction = {
      -1, 1, 1, 1,
       1, 1, 1, 1,
       1, 1, 1, 1,
       1, 1, 1, 1,
       1, 1, 1, 1
    };

    std::vector<double> default_gain = {
      1, 1, 1, 1,
      1, 1, 1, 1,
      1, 1, 1, 1,
      1, 1, 1, 1,
      1, 1, 1, 1
    };

    zero_register_ =
      this->declare_parameter<std::vector<int64_t>>("zero_register", default_zero_register);

    min_register_ =
      this->declare_parameter<std::vector<int64_t>>("min_register", default_min_register);

    max_register_ =
      this->declare_parameter<std::vector<int64_t>>("max_register", default_max_register);

    direction_ =
      this->declare_parameter<std::vector<double>>("direction", default_direction);

    gain_ =
      this->declare_parameter<std::vector<double>>("gain", default_gain);

    fix_size(zero_register_, 20, static_cast<int64_t>(0));
    fix_size(min_register_, 20, static_cast<int64_t>(0));
    fix_size(max_register_, 20, static_cast<int64_t>(1000));
    fix_size(direction_, 20, 1.0);
    fix_size(gain_, 20, 1.0);

    target_position_.resize(20, 0.0);
    last_command_position_.resize(20, 0.0);

    publisher_ = this->create_publisher<sensor_msgs::msg::JointState>(
      "/joint_states",
      10
    );

    subscription_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
      "/target_joint",
      10,
      std::bind(&dg5fDriver::topic_callback, this, std::placeholders::_1)
    );

    int period_ms = static_cast<int>(1000.0 / write_hz_);
    if (period_ms < 1) {
      period_ms = 1;
    }

    timer_ = this->create_wall_timer(
      std::chrono::milliseconds(period_ms),
      std::bind(&dg5fDriver::timer_callback, this)
    );

    try {
      delto_client_ = std::make_unique<DG5F_TCP>(ip_, static_cast<uint16_t>(port_));
      delto_client_->connect();

      if (auto_start_control_) {
        delto_client_->start_control();
        RCLCPP_INFO(this->get_logger(), "DG5F start_control sent.");
      }

      RCLCPP_INFO(this->get_logger(), "Connected to DG5F at %s:%d", ip_.c_str(), port_);
    } catch (const std::exception& e) {
      RCLCPP_ERROR(this->get_logger(), "DG5F connection failed: %s", e.what());
      delto_client_.reset();
    }

    RCLCPP_INFO(this->get_logger(), "DG5F driver started.");
    RCLCPP_INFO(this->get_logger(), "dry_run: %s", dry_run_ ? "true" : "false");
    RCLCPP_INFO(this->get_logger(), "write_hz: %.1f", write_hz_);
    RCLCPP_INFO(this->get_logger(), "max_step_register_per_write: %.1f", max_step_register_per_write_);
  }

  ~dg5fDriver()
  {
    if (timer_) {
      timer_->cancel();
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    delto_client_.reset();
  }

private:
  template<typename T, typename U>
  void fix_size(std::vector<T>& v, size_t size, U fill)
  {
    if (v.size() < size) {
      v.resize(size, static_cast<T>(fill));
    } else if (v.size() > size) {
      v.resize(size);
    }
  }

  void topic_callback(const std_msgs::msg::Float32MultiArray::SharedPtr msg)
  {
    if (msg->data.size() != 20) {
      RCLCPP_WARN(
        this->get_logger(),
        "Invalid /target_joint size: %zu. Expected 20.",
        msg->data.size()
      );
      return;
    }

    std::vector<double> new_target(20);

    for (size_t i = 0; i < 20; ++i) {
      double v = static_cast<double>(msg->data[i]);

      if (!std::isfinite(v)) {
        RCLCPP_WARN(this->get_logger(), "Invalid target joint value at index %zu.", i);
        return;
      }

      if (input_degree_) {
        v = v * M_PI / 180.0;
      }

      new_target[i] = v;
    }

    {
      std::lock_guard<std::mutex> lock(target_mutex_);
      target_position_ = new_target;
      last_target_time_ = this->now();
      has_target_ = true;
    }

    RCLCPP_INFO_THROTTLE(
      this->get_logger(),
      *this->get_clock(),
      1000,
      "Received target joint angles."
    );
  }

  double target_to_motor_rad(double target_rad, size_t id)
  {
    double zero_rad = static_cast<double>(zero_register_[id]);
    double min_rad = static_cast<double>(min_register_[id]);
    double max_rad = static_cast<double>(max_register_[id]);

    double motor_rad =
      zero_rad +
      direction_[id] * gain_[id] * target_rad;

    motor_rad = clamp_double(motor_rad, min_rad, max_rad);

    return motor_rad;
  }

  std::vector<double> apply_step_limit(const std::vector<double>& target)
  {
    if (!has_last_command_) {
      last_command_position_ = target;
      has_last_command_ = true;
      return target;
    }

    double max_step_rad = max_step_register_per_write_ ;

    if (max_step_rad <= 0.0) {
      last_command_position_ = target;
      return target;
    }

    std::vector<double> out = target;

    for (size_t i = 0; i < target.size(); ++i) {
      double diff = target[i] - last_command_position_[i];

      if (diff > max_step_rad) {
        out[i] = last_command_position_[i] + max_step_rad;
      } else if (diff < -max_step_rad) {
        out[i] = last_command_position_[i] - max_step_rad;
      }
    }

    last_command_position_ = out;
    return out;
  }

  void print_dry_run(const std::vector<double>& motor_rad)
  {
    std::ostringstream oss;

    oss << "dry_run=true. motor register approx:\n";

    for (size_t i = 0; i < motor_rad.size(); ++i) {
      int reg = static_cast<int>(std::llround(motor_rad[i]));

      oss << "  [" << i << "] = " << reg;

      if ((i + 1) % 4 == 0) {
        oss << "\n";
      } else {
        oss << ", ";
      }
    }

    RCLCPP_INFO_THROTTLE(
      this->get_logger(),
      *this->get_clock(),
      1000,
      "%s",
      oss.str().c_str()
    );
  }

  void reconnect_if_needed()
  {
    if (delto_client_) {
      return;
    }

    try {
      delto_client_ = std::make_unique<DG5F_TCP>(ip_, static_cast<uint16_t>(port_));
      delto_client_->connect();

      if (auto_start_control_) {
        delto_client_->start_control();
        RCLCPP_INFO(this->get_logger(), "DG5F start_control sent.");
      }

      RCLCPP_INFO(this->get_logger(), "Reconnected to DG5F.");
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(
        this->get_logger(),
        *this->get_clock(),
        1000,
        "Reconnect failed: %s",
        e.what()
      );

      delto_client_.reset();
    }
  }

  void timer_callback()
  {
    std::vector<double> target_copy;
    bool send_target = false;

    {
      std::lock_guard<std::mutex> lock(target_mutex_);

      if (has_target_) {
        double age_ms = (this->now() - last_target_time_).seconds() * 1000.0;

        if (age_ms <= command_timeout_ms_) {
          target_copy = target_position_;
          send_target = true;
        } else {
          RCLCPP_WARN_THROTTLE(
            this->get_logger(),
            *this->get_clock(),
            1000,
            "Target timeout. Stop writing. age = %.1f ms",
            age_ms
          );
        }
      }
    }

    if (send_target) {
      std::vector<double> motor_target(20, 0.0);

      for (size_t i = 0; i < 20; ++i) {
        motor_target[i] = target_to_motor_rad(target_copy[i], i);
      }

      motor_target = apply_step_limit(motor_target);

      if (dry_run_) {
        print_dry_run(motor_target);
      } else {
        reconnect_if_needed();

        if (delto_client_) {
          try {
            delto_client_->set_position_rad(motor_target);
          } catch (const std::exception& e) {
            RCLCPP_ERROR(
              this->get_logger(),
              "Failed to send target joint: %s",
              e.what()
            );

            delto_client_.reset();
            has_last_command_ = false;
          }
        }
      }
    }

    if (!dry_run_ && delto_client_) {
      try {
        data = delto_client_->get_data();

        auto joint_state = sensor_msgs::msg::JointState();
        joint_state.header.stamp = this->get_clock()->now();
        joint_state.name = joint_names_;

        joint_state.position = data.position;
        joint_state.velocity = data.velocity;
        joint_state.effort = data.current;

        publisher_->publish(joint_state);
      } catch (const std::exception& e) {
        RCLCPP_ERROR_THROTTLE(
          this->get_logger(),
          *this->get_clock(),
          1000,
          "Failed to read DG5F data: %s",
          e.what()
        );

        delto_client_.reset();
        has_last_command_ = false;
      }
    }
  }

  std::string ip_;
  int port_;
  std::string joint_prefix_;
  std::string hand_type_;

  bool dry_run_ = true;
  bool input_degree_ = false;
  bool auto_start_control_ = true;

  double write_hz_ = 200.0;
  double max_step_register_per_write_ = 5.0;
  int command_timeout_ms_ = 300;

  std::vector<int64_t> zero_register_;
  std::vector<int64_t> min_register_;
  std::vector<int64_t> max_register_;
  std::vector<double> direction_;
  std::vector<double> gain_;

  std::unique_ptr<DG5F_TCP> delto_client_;

  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr publisher_;
  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr subscription_;

  ReceivedData data;

  std::vector<std::string> joint_names_;

  std::mutex target_mutex_;
  std::vector<double> target_position_;
  std::vector<double> last_command_position_;

  bool has_target_ = false;
  bool has_last_command_ = false;

  rclcpp::Time last_target_time_;
};

int main(int argc, char* argv[])
{
  rclcpp::init(argc, argv);

  rclcpp::executors::MultiThreadedExecutor executor(
    rclcpp::ExecutorOptions(),
    2
  );

  auto node = std::make_shared<dg5fDriver>();

  executor.add_node(node);
  executor.spin();

  rclcpp::shutdown();
  return 0;
}