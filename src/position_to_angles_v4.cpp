#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <array>

using std::placeholders::_1;
using namespace std::chrono_literals;

static constexpr int LANDMARKS_PER_HAND = 21;
static constexpr int VALUES_PER_LANDMARK = 3;
static constexpr int VALUES_PER_HAND = LANDMARKS_PER_HAND * VALUES_PER_LANDMARK;

struct Point3D {
    float x;
    float y;
    float z;
};

const char* names[21] = {
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip"
};


class position_to_angle :public rclcpp::Node {
    public:
        position_to_angle() :Node("position_to_angle"){
            this->declare_parameter<std::string>("joint_state_topic", "/joint_states");
            this->declare_parameter<std::string>("landmarks_topic", "/hand_landmarks");
            this->declare_parameter<std::string>("target_joint_topic", "/target_joint");

            landmarks_topic_ = this->get_parameter("landmarks_topic").as_string();
            target_joint_topic_ = this->get_parameter("target_joint_topic").as_string();
            // joint_state_topic_ = this->get_parameter("joint_state_topic").as_string();

            // 订阅 MediaPipe (landmarks)
            landmarks_sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
                landmarks_topic_, 10,
                std::bind(&position_to_angle::landmarks_callback, this, _1));

            // 订阅当前关节状态（弧度）
            // joint_state_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
            //     joint_state_topic_, 10,
            //     std::bind(&position_to_angle::joint_state_callback, this, _1));

            // 发布目标关节角度（弧度）
            target_joint_pub_ = this->create_publisher<std_msgs::msg::Float32MultiArray>(
                target_joint_topic_, 10);

            RCLCPP_INFO(this->get_logger(), "MediaPipe to hand angle node started.");
            RCLCPP_INFO(this->get_logger(), "Subscribing landmarks: %s", landmarks_topic_.c_str());
            // RCLCPP_INFO(this->get_logger(), "Subscribing joint state: %s", joint_state_topic_.c_str());
            RCLCPP_INFO(this->get_logger(), "Publishing target joint: %s", target_joint_topic_.c_str());

        }
    private:
    std::string landmarks_topic_;
    std::string joint_state_topic_;
    std::string target_joint_topic_;
    
    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr landmarks_sub_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr target_joint_pub_;
    rclcpp::TimerBase::SharedPtr timer_;

    //important
    void landmarks_callback(const std_msgs::msg::Float32MultiArray::ConstPtr &msg){
    if (msg->data.size() < VALUES_PER_HAND) {
        RCLCPP_WARN(this->get_logger(), "Invalid landmark size: %zu", msg->data.size());
        return;
    }

    std::array<Point3D, LANDMARKS_PER_HAND> p;

    for (int i = 0; i < LANDMARKS_PER_HAND; ++i) {
        p[i].x = msg->data[i * 3 + 0];
        p[i].y = msg->data[i * 3 + 1];
        p[i].z = msg->data[i * 3 + 2];
    }

    auto angle = [](const Point3D& a, const Point3D& b, const Point3D& c) {
        float v1x = a.x - b.x;
        float v1y = a.y - b.y;
        float v1z = a.z - b.z;

        float v2x = c.x - b.x;
        float v2y = c.y - b.y;
        float v2z = c.z - b.z;

        float dot = v1x * v2x + v1y * v2y + v1z * v2z;

        float n1 = std::sqrt(v1x * v1x + v1y * v1y + v1z * v1z);
        float n2 = std::sqrt(v2x * v2x + v2y * v2y + v2z * v2z);

        if (n1 < 1e-6f || n2 < 1e-6f) {
            return 0.0f;
        }

        float cos_v = dot / (n1 * n2);
        cos_v = std::clamp(cos_v, -1.0f, 1.0f);

        // 手指伸直时 acos 接近 pi
        // 弯曲角 = pi - 当前角
        float q = static_cast<float>(M_PI) - std::acos(cos_v);

        return std::clamp(q, 0.0f, 1.5f);
    };

    std_msgs::msg::Float32MultiArray out;
    out.data.resize(20, 0.0f);

    // thumb: 0 1 2 3
    out.data[0] = 0.0f;
    out.data[1] = 0.0f;
    out.data[2] = angle(p[1], p[2], p[3]);
    out.data[3] = angle(p[2], p[3], p[4]);

    // index: 4 5 6 7
    out.data[4] = 0.0f;
    out.data[5] = angle(p[0], p[5], p[6]);
    out.data[6] = angle(p[5], p[6], p[7]);
    out.data[7] = angle(p[6], p[7], p[8]);

    // middle: 8 9 10 11
    out.data[8]  = 0.0f;
    out.data[9]  = angle(p[0], p[9], p[10]);
    out.data[10] = angle(p[9], p[10], p[11]);
    out.data[11] = angle(p[10], p[11], p[12]);

    // ring: 12 13 14 15
    out.data[12] = 0.0f;
    out.data[13] = angle(p[0], p[13], p[14]);
    out.data[14] = angle(p[13], p[14], p[15]);
    out.data[15] = angle(p[14], p[15], p[16]);

    // pinky: 16 17 18 19
    out.data[16] = 0.0f;
    out.data[17] = angle(p[0], p[17], p[18]);
    out.data[18] = angle(p[17], p[18], p[19]);
    out.data[19] = angle(p[18], p[19], p[20]);

    target_joint_pub_->publish(out);


    }

    void joint_state_callback(const sensor_msgs::msg::JointState::ConstPtr &msg){

    }



};

// class mathmatic{
//     public:
//     private:
// }

int main(int argc,char **argv)
{
    rclcpp::init(argc,argv);
    auto  node = std::make_shared<position_to_angle>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}