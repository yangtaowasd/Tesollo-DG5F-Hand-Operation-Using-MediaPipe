#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"
#include "trajectory_msgs/msg/joint_trajectory.hpp"
#include "trajectory_msgs/msg/joint_trajectory_point.hpp"

using std::placeholders::_1;
using namespace std::chrono_literals;

class HandDriver : public rclcpp::Node
{
public:
    HandDriver()
    : Node("hand_driver")
    {
        joint_names_ = {
            "rj_dg_1_1", "rj_dg_1_2", "rj_dg_1_3", "rj_dg_1_4",
            "rj_dg_2_1", "rj_dg_2_2", "rj_dg_2_3", "rj_dg_2_4",
            "rj_dg_3_1", "rj_dg_3_2", "rj_dg_3_3", "rj_dg_3_4",
            "rj_dg_4_1", "rj_dg_4_2", "rj_dg_4_3", "rj_dg_4_4",
            "rj_dg_5_1", "rj_dg_5_2", "rj_dg_5_3", "rj_dg_5_4"
        };

        traj_pub_ =
            this->create_publisher<trajectory_msgs::msg::JointTrajectory>(
                "/joint_trajectory_controller/joint_trajectory",
                10
            );

        target_sub_ =
            this->create_subscription<std_msgs::msg::Float32MultiArray>(
                "/target_joint",
                10,
                std::bind(&HandDriver::target_callback, this, _1)
            );

        RCLCPP_INFO(this->get_logger(), "hand_driver started");
        RCLCPP_INFO(this->get_logger(), "subscribe: /target_joint");
        RCLCPP_INFO(this->get_logger(), "publish: /joint_trajectory_controller/joint_trajectory");
    }

private:
    void target_callback(const std_msgs::msg::Float32MultiArray::SharedPtr msg)
    {
        if (msg->data.size() != 20)
        {
            RCLCPP_WARN(
                this->get_logger(),
                "target_joint size must be 20, but got %zu",
                msg->data.size()
            );
            return;
        }

        trajectory_msgs::msg::JointTrajectory traj_msg;
        traj_msg.joint_names = joint_names_;

        trajectory_msgs::msg::JointTrajectoryPoint point;
        point.positions.resize(20);

        for (int i = 0; i < 20; i++)
        {
            point.positions[i] = static_cast<double>(msg->data[i]);
        }

        point.time_from_start = rclcpp::Duration(1s);

        traj_msg.points.push_back(point);

        traj_pub_->publish(traj_msg);
    }

private:
    std::vector<std::string> joint_names_;

    rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr traj_pub_;
    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr target_sub_;
};

int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);

    rclcpp::spin(
        std::make_shared<HandDriver>()
    );

    rclcpp::shutdown();

    return 0;
}