#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"

#include <chrono>
#include <vector>
#include <functional>

static const std::vector<float> G0(20, 0.0f);
static const std::vector<float> G1={};
static const std::vector<float> G2={};
static const std::vector<float> G3={};
static const std::vector<float> G4={};

class tenji : public rclcpp::Node
{
public:
    tenji() : Node("tenji_node")
    {
        pub_ = this->create_publisher<std_msgs::msg::Float32MultiArray>(
            "/tenji_pub",
            10
        );

        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(30),
            std::bind(&tenji::timer_callback, this)
        );
    }

private:
    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr pub_;
    rclcpp::TimerBase::SharedPtr timer_;

    int count = 0;

    void timer_callback()
    {
        std_msgs::msg::Float32MultiArray msg;
        switch (count %= 5)
        {
        case 0:
            msg.data = G0;
            break;

        case 1:
            msg.data = G1;
            break;

        case 2:
            msg.data = G2;
            break;

        case 3:
            msg.data = G3;
            break;

        case 4:
            msg.data = G4;
            break;

        default:
            msg.data = G0;
            break;
        }

        pub_->publish(msg);
        count++;
    }
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<tenji>());
    rclcpp::shutdown();

    return 0;
}