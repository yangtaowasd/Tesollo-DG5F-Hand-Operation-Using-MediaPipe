#include "DobotTcpDemo.hpp"

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"

#include <string>
#include <memory>
#include <exception>
#include <algorithm>

class nova2_demo : public rclcpp::Node
{
    public:
    nova2_demo():Node("nova2")
    {
        this->declare_parameter<std::string>("ip","192.168.5.1");
        this->declare_parameter<int>("dashboard_port",29999);
        this->declare_parameter<int>("service_port",30004);
        this->declare_parameter<std::string>("target_pose_topic","/nova2/target_pose");
        this->declare_parameter<std::string>("monitor_pose_topic","/nova2/monitor_pose");

        ip_=this->get_parameter("ip").as_string();
        dashboard_port_=this->get_parameter("dashboard_port").as_int();
        motion_port_ = this->get_parameter("service_port").as_int();
        target_pose_topic_=this->get_parameter("target_pose_topic").as_string();
        monitor_pose_topic_=this->get_parameter("monitor_pose_topic").as_string();

        monitor_pose_sub_ =this->create_subscription<std_msgs::msg::Float32MultiArray>(
            monitor_pose_topic_,
            10,
            std::bind(&nova2_demo::MonitorPoseCallback, this, std::placeholders::_1)
        );

        RCLCPP_INFO(this->get_logger(), "Nova2 demo node started.");
        RCLCPP_INFO(this->get_logger(), "Subscribe: %s", monitor_pose_sub_.c_str());
        RCLCPP_INFO(this->get_logger(), "Expected data: [x, y, z, rx, ry, rz]");

    }
    private:
    std::string ip_;
    int dashboard_port_{29999};
    int motion_port_{30003};
    std::string target_pose_topic_;
    std::string monitor_pose_topic_;
    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr monitor_pose_sub_;

    void connect_robot()
    {
        try
        {
            RCLCPP_INFO(
                this->get_logger(),
                "Connecting Nova2 at %s...",
                ip_.c_str();
            );
        }
        catch(const std::exception& e)
        {
            std::cerr << e.what() << '\n';
        }
    };

    void MonitorPoseCallback(const std_msgs::msg::Float32MultiArray::SharedPtr msg){

    }


    
};

int main(int argc,char **argv)
{
    rclcpp::init(argc,argv);
    rclcpp::spin(std::make_shared<nova2_demo>());
    rclcpp::shutdown();
    return 0;
}