#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"
#include "sensor_msgs/msg/joint_state.hpp"

#include "delto_tcp_comm/delto_developer_TCP.hpp"

using namespace std::chrono_literals;

class DG5FMinimalDriver : public rclcpp::Node
{
public:
  DG5FMinimalDriver()
  : Node("dg5f_my_driver")
  {
    this->declare_parameter<std::string>("ip", "169.254.186.72");
    this->declare_parameter<int>("port", 502);

    /*
      DG5F right = 0x5F22
      DG5F left  = 0x5F12
      DG5F right S = 0x5F24
      DG5F left  S = 0x5F14

      用 string 是为了可以写 0x5F22。
    */
    this->declare_parameter<std::string>("model_id", "0x5F22");

    /*
      你的官方驱动现在 GetData 会 timeout。
      所以默认先 false，只测试连接和 SendDuty。
      等连接稳定后再改 true。
    */
    this->declare_parameter<bool>("read_enabled", false);

    /*
      false: 不读取 fingertip sensor
      false: 不读取 GPIO/IO
      先关掉，避免数据包长度不匹配。
    */
    this->declare_parameter<bool>("fingertip_sensor", false);
    this->declare_parameter<bool>("io", false);

    this->declare_parameter<double>("read_rate_hz", 20.0);

    /*
      安全限制。
      SendDuty 是 duty，不是角度。
      默认 0，表示就算收到命令也只会发 0。
      真的测试运动时再改成 20、30、50 这种小值。
    */
    this->declare_parameter<int>("max_abs_duty", 0);

    this->declare_parameter<bool>("send_zero_on_start", true);
    this->declare_parameter<bool>("send_zero_on_shutdown", true);

    ip_ = this->get_parameter("ip").as_string();
    port_ = this->get_parameter("port").as_int();
    model_id_str_ = this->get_parameter("model_id").as_string();
    read_enabled_ = this->get_parameter("read_enabled").as_bool();
    fingertip_sensor_ = this->get_parameter("fingertip_sensor").as_bool();
    io_ = this->get_parameter("io").as_bool();
    read_rate_hz_ = this->get_parameter("read_rate_hz").as_double();
    max_abs_duty_ = this->get_parameter("max_abs_duty").as_int();
    send_zero_on_start_ = this->get_parameter("send_zero_on_start").as_bool();
    send_zero_on_shutdown_ = this->get_parameter("send_zero_on_shutdown").as_bool();

    model_id_ = parse_model_id(model_id_str_);

    if (read_rate_hz_ <= 0.0) {
      read_rate_hz_ = 20.0;
    }

    max_abs_duty_ = std::max(0, max_abs_duty_);

    joint_names_ = make_20_joint_names();

    duty_sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
      "/dg5f/duty_cmd",
      10,
      std::bind(&DG5FMinimalDriver::duty_callback, this, std::placeholders::_1)
    );

    joint_state_pub_ = this->create_publisher<sensor_msgs::msg::JointState>(
      "/dg5f/joint_states",
      10
    );

    reconnect_timer_ = this->create_wall_timer(
      1000ms,
      std::bind(&DG5FMinimalDriver::reconnect_timer_callback, this)
    );

    int read_period_ms = static_cast<int>(1000.0 / read_rate_hz_);
    if (read_period_ms < 1) {
      read_period_ms = 1;
    }

    read_timer_ = this->create_wall_timer(
      std::chrono::milliseconds(read_period_ms),
      std::bind(&DG5FMinimalDriver::read_timer_callback, this)
    );

    RCLCPP_INFO(this->get_logger(), "DG5F minimal driver started.");
    RCLCPP_INFO(this->get_logger(), "IP: %s", ip_.c_str());
    RCLCPP_INFO(this->get_logger(), "Port: %d", port_);
    RCLCPP_INFO(this->get_logger(), "Model ID: %s -> 0x%04X", model_id_str_.c_str(), model_id_);
    RCLCPP_INFO(this->get_logger(), "Read enabled: %s", read_enabled_ ? "true" : "false");
    RCLCPP_INFO(this->get_logger(), "Fingertip sensor: %s", fingertip_sensor_ ? "true" : "false");
    RCLCPP_INFO(this->get_logger(), "IO: %s", io_ ? "true" : "false");
    RCLCPP_WARN(this->get_logger(), "max_abs_duty = %d. SendDuty is duty control, not angle control.", max_abs_duty_);

    connect_once();
  }

  ~DG5FMinimalDriver()
  {
    if (send_zero_on_shutdown_) {
      send_zero_duty();
    }

    disconnect();
  }

private:
  static uint16_t parse_model_id(const std::string & s)
  {
    unsigned long value = std::stoul(s, nullptr, 0);
    return static_cast<uint16_t>(value & 0xFFFF);
  }

  static std::vector<std::string> make_20_joint_names()
  {
    std::vector<std::string> names;
    names.reserve(20);

    for (int finger = 1; finger <= 5; finger++) {
      for (int joint = 1; joint <= 4; joint++) {
        names.push_back(
          "rj_dg_" + std::to_string(finger) + "_" + std::to_string(joint)
        );
      }
    }

    return names;
  }

  void connect_once()
  {
    if (connected_) {
      return;
    }

    try {
      RCLCPP_INFO(
        this->get_logger(),
        "Connecting to DG5F %s:%d ...",
        ip_.c_str(),
        port_
      );

      comm_ = std::make_unique<DeltoTCP::Communication>(
        ip_,
        port_,
        model_id_,
        fingertip_sensor_,
        io_
      );

      comm_->Connect();
      connected_ = true;

      RCLCPP_INFO(this->get_logger(), "Connected to DG5F.");

      auto fw = comm_->GetFirmwareVersion();
      if (fw.size() >= 2) {
        RCLCPP_INFO(
          this->get_logger(),
          "Firmware: %d.%d",
          static_cast<int>(fw[0]),
          static_cast<int>(fw[1])
        );
      }

      RCLCPP_INFO(
        this->get_logger(),
        "Configured model: 0x%04X, Actual model: 0x%04X",
        comm_->GetConfiguredModel(),
        comm_->GetActualModel()
      );

      if (send_zero_on_start_) {
        send_zero_duty();
      }
    } catch (const std::exception & e) {
      connected_ = false;
      comm_.reset();

      RCLCPP_WARN(
        this->get_logger(),
        "Connect failed: %s",
        e.what()
      );
    }
  }

  void disconnect()
  {
    if (!comm_) {
      connected_ = false;
      return;
    }

    try {
      comm_->Disconnect();
    } catch (...) {
    }

    comm_.reset();
    connected_ = false;
  }

  void reconnect_timer_callback()
  {
    if (!connected_) {
      connect_once();
    }
  }

  void read_timer_callback()
  {
    if (!read_enabled_) {
      return;
    }

    if (!connected_ || !comm_) {
      return;
    }

    try {
      auto data = comm_->GetData();

      sensor_msgs::msg::JointState msg;
      msg.header.stamp = this->now();

      size_t n = data.joint.size();

      if (n == 20) {
        msg.name = joint_names_;
      } else {
        msg.name.reserve(n);
        for (size_t i = 0; i < n; i++) {
          msg.name.push_back("joint_" + std::to_string(i + 1));
        }
      }

      msg.position = data.joint;

      if (!data.velocity.empty()) {
        msg.velocity = data.velocity;
      }

      if (!data.current.empty()) {
        msg.effort = data.current;
      }

      joint_state_pub_->publish(msg);

      RCLCPP_INFO_THROTTLE(
        this->get_logger(),
        *this->get_clock(),
        1000,
        "Published joint state. joints=%zu",
        n
      );
    } catch (const std::exception & e) {
      RCLCPP_WARN(
        this->get_logger(),
        "Read failed: %s. Disconnecting.",
        e.what()
      );

      disconnect();
    }
  }

  void duty_callback(const std_msgs::msg::Float32MultiArray::SharedPtr msg)
  {
    if (!connected_ || !comm_) {
      RCLCPP_WARN(this->get_logger(), "Not connected. Ignore duty command.");
      return;
    }

    if (msg->data.empty()) {
      RCLCPP_WARN(this->get_logger(), "Empty duty command.");
      return;
    }

    std::vector<int> duty(20, 0);

    size_t n = std::min<size_t>(20, msg->data.size());

    for (size_t i = 0; i < n; i++) {
      int v = static_cast<int>(std::round(msg->data[i]));

      v = std::max(-max_abs_duty_, std::min(max_abs_duty_, v));

      duty[i] = v;
    }

    try {
      comm_->SendDuty(duty);

      RCLCPP_INFO_THROTTLE(
        this->get_logger(),
        *this->get_clock(),
        1000,
        "Sent duty command. max_abs_duty=%d",
        max_abs_duty_
      );
    } catch (const std::exception & e) {
      RCLCPP_WARN(
        this->get_logger(),
        "SendDuty failed: %s. Disconnecting.",
        e.what()
      );

      disconnect();
    }
  }

  void send_zero_duty()
  {
    if (!connected_ || !comm_) {
      return;
    }

    try {
      std::vector<int> duty(20, 0);
      comm_->SendDuty(duty);
      RCLCPP_INFO(this->get_logger(), "Sent zero duty.");
    } catch (const std::exception & e) {
      RCLCPP_WARN(
        this->get_logger(),
        "Failed to send zero duty: %s",
        e.what()
      );
    }
  }

  std::string ip_;
  int port_{502};
  std::string model_id_str_;
  uint16_t model_id_{0x5F22};

  bool read_enabled_{false};
  bool fingertip_sensor_{false};
  bool io_{false};

  double read_rate_hz_{20.0};
  int max_abs_duty_{0};

  bool send_zero_on_start_{true};
  bool send_zero_on_shutdown_{true};

  bool connected_{false};

  std::unique_ptr<DeltoTCP::Communication> comm_;

  std::vector<std::string> joint_names_;

  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr duty_sub_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_state_pub_;

  rclcpp::TimerBase::SharedPtr reconnect_timer_;
  rclcpp::TimerBase::SharedPtr read_timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);

  auto node = std::make_shared<DG5FMinimalDriver>();

  rclcpp::spin(node);

  rclcpp::shutdown();

  return 0;
}