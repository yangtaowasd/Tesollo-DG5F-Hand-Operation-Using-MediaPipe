#include "demo/dg5f_operator_TCP.hpp"
#include "rclcpp/executors/multi_threaded_executor.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"
#include "std_msgs/msg/string.hpp"

#include <iostream>
#include <memory>
#include <thread>
#include <mutex>
#include <vector>

using namespace std::chrono_literals;

class dg5fDriver : public rclcpp::Node
{
public:
    dg5fDriver() : Node("dg5FDriver")
    {
        this->declare_parameter<std::string>("ip", "169.254.186.72");
        this->declare_parameter<int>("port", 502);
        this->get_parameter("ip", ip_);
        this->get_parameter("port", port_);

        subscription_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
            "/target_joint", 10,
            std::bind(&dg5fDriver::topic_callback, this, std::placeholders::_1));

        try{
            delto_client_ = std::make_unique<DG5F_TCP>(ip_,port_);
            delto_client_ ->connect();
            
            // timer_ = this->create_wall_timer(
            //     50ms,
            //     std::bind(&dg5fDriver::timer_callback, this)
            // );

            RCLCPP_INFO(this->get_logger(), "Starting control...");
            delto_client_ ->start_control();
        }catch (const boost::system::system_error& e) {
            if (e.code() != boost::asio::error::operation_aborted &&
                e.code() != boost::asio::error::interrupted) throw;
        }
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
    void topic_callback(const std_msgs::msg::Float32MultiArray::SharedPtr msg)
    {
        if(msg->data.size()!=20)
        {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(),
                *this->get_clock(),
                500,
                "Invalid /target_joint size: %zu. Expected 20.",
                msg->data.size()
            );
            return;
        }

        {
            std::lock_guard<std::mutex> lock(target_mutex_);
            latest_target_=msg->data;
        }
        
        RCLCPP_INFO_THROTTLE(
            this->get_logger(),
            *this->get_clock(),
            1000,
            "Received /target_joint, size = %zu",
            msg->data.size()
        );
    }

    void timer_callback()
    {
        if (!delto_client_) {
            return;
        }

        std::vector<float> target;

        {
            std::lock_guard<std::mutex> lock(target_mutex_);
            target = latest_target_;
        }

        try {

            std::vector<double> target_double(target.begin(), target.end());
            delto_client_->set_position_rad(target_double); 

            RCLCPP_INFO_THROTTLE(
                this->get_logger(),
                *this->get_clock(),
                1000,
                "Sent target_joint to DG5F, first = %.3f",
                target[0]
            );

        } catch (const std::exception& e) {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(),
                *this->get_clock(),
                1000,
                "Failed to send target_joint: %s",
                e.what()
            );
        }
    }

    std::string ip_;
    int port_;
    std::unique_ptr<DG5F_TCP> delto_client_;
    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr subscription_;
    std::mutex target_mutex_;
    std::vector<float> latest_target_;
};


int main(int argc, char** argv)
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
