#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>

#include <array>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <string>

using std::placeholders::_1;
using namespace std::chrono_literals;

static constexpr double PI = 3.14159265358979323846;

struct Vec2
{
    double x;
    double y;
};

static Vec2 operator-(const Vec2& a, const Vec2& b)
{
    return {a.x - b.x, a.y - b.y};
}

static double dot2(const Vec2& a, const Vec2& b)
{
    return a.x * b.x + a.y * b.y;
}

static double norm2(const Vec2& a)
{
    return std::sqrt(dot2(a, a));
}

static double clamp_value(double v, double min_v, double max_v)
{
    return std::max(min_v, std::min(max_v, v));
}

/*
  三点弯曲量，单位 rad
*/
static double flex_rad(const Vec2& a, const Vec2& b, const Vec2& c)
{
    Vec2 v1 = a - b;
    Vec2 v2 = c - b;

    double n1 = norm2(v1);
    double n2 = norm2(v2);

    if (n1 < 1e-9 || n2 < 1e-9)
    {
        return 0.0;
    }

    double cos_value = dot2(v1, v2) / (n1 * n2);
    cos_value = clamp_value(cos_value, -1.0, 1.0);

    double inner = std::acos(cos_value);
    double q = PI - inner;

    return clamp_value(q, 0.0, 1.8);
}

/*
  正对摄像头时的横向量，单位 rad

  图像 x：左右
  图像 y：上下，向下增大
*/
static double horizontal_rad(const Vec2& mcp, const Vec2& pip)
{
    double dx = pip.x - mcp.x;
    double up = mcp.y - pip.y;

    if (std::abs(up) < 1e-9)
    {
        up = 1e-9;
    }

    double q = std::atan2(dx, up);

    return clamp_value(q, -0.6, 0.6);
}

class PositionToAnglesMin : public rclcpp::Node
{
public:
    PositionToAnglesMin()
    : Node("position_to_angles")
    {
        this->declare_parameter<std::string>("landmarks_topic", "/hand_landmarks");
        this->declare_parameter<std::string>("target_joint_topic", "/target_joint");

        landmarks_topic_ = this->get_parameter("landmarks_topic").as_string();
        target_joint_topic_ = this->get_parameter("target_joint_topic").as_string();

        

        pub_ = this->create_publisher<std_msgs::msg::Float32MultiArray>(
            target_joint_topic_,
            10
        );

        sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
            landmarks_topic_,
            10,
            std::bind(&PositionToAnglesMin::callback, this, _1)
        );

        target_.fill(0.0f);
        output_.fill(0.0f);
        last_sent_.fill(0.0f);

        has_target_ = false;
        has_sent_ = false;

        timer_ = this->create_wall_timer(
            20ms,
            std::bind(&PositionToAnglesMin::timer_callback, this)
        );

        RCLCPP_INFO(this->get_logger(), "position_to_angles_min started");
        RCLCPP_INFO(this->get_logger(), "unit: rad");
    }

private:
    void callback(const std_msgs::msg::Float32MultiArray::SharedPtr msg)
    {
        if (msg->data.size() < 63)
        {
            return;
        }

        std::array<Vec2, 21> lm;

        for (int i = 0; i < 21; ++i)
        {
            lm[i].x = static_cast<double>(msg->data[i * 3 + 0]);
            lm[i].y = static_cast<double>(msg->data[i * 3 + 1]);
        }

        std::array<float, 20> q;
        q.fill(0.0f);

        /*
          大拇指
        */
        q[0] = static_cast<float>(horizontal_rad(lm[1], lm[2]));
        q[1] = 0.0f;
        q[2] = static_cast<float>(flex_rad(lm[1], lm[2], lm[3]));
        q[3] = static_cast<float>(flex_rad(lm[2], lm[3], lm[4]));

        /*
          食指
        */
        q[4] = -static_cast<float>(horizontal_rad(lm[5], lm[6]));
        q[5] = static_cast<float>(flex_rad(lm[0], lm[5], lm[6]));
        q[6] = static_cast<float>(flex_rad(lm[5], lm[6], lm[7]));
        q[7] = static_cast<float>(flex_rad(lm[6], lm[7], lm[8]));

        /*
          中指
        */
        q[8] = -static_cast<float>(horizontal_rad(lm[9], lm[10]));
        q[9] = static_cast<float>(flex_rad(lm[0], lm[9], lm[10]));
        q[10] = static_cast<float>(flex_rad(lm[9], lm[10], lm[11]));
        q[11] = static_cast<float>(flex_rad(lm[10], lm[11], lm[12]));

        /*
          无名指
        */
        q[12] = -static_cast<float>(horizontal_rad(lm[13], lm[14]));
        q[13] = static_cast<float>(flex_rad(lm[0], lm[13], lm[14]));
        q[14] = static_cast<float>(flex_rad(lm[13], lm[14], lm[15]));
        q[15] = static_cast<float>(flex_rad(lm[14], lm[15], lm[16]));

        /*
          小拇指
          16 = 立置 / 根部
          17 = 横向
        */
        q[16] = 0.0f;
        q[17] = 0.0f;
        q[18] = static_cast<float>(flex_rad(lm[17], lm[18], lm[19]));
        q[19] = static_cast<float>(flex_rad(lm[18], lm[19], lm[20]));

        {
            std::lock_guard<std::mutex> lock(target_mutex_);
             target_ = q;
        }
        has_target_ = true;
    }

    void timer_callback()
    {
        if (!has_target_)
        {
            return;
        }

        /*
        ALPHA 越大，反应越快，但越容易抖
        ALPHA 越小，越稳，但延迟更大
        */
        const float ALPHA = 0.3f;

        /*
        0.1 对应的 rad 值。
        小于这个变化量就不发送。
        */
        const float SEND_THRESHOLD = 0.001f;

        std::array<float, 20> next_output;

        float max_delta = 0.0f;

        for (int i = 0; i < 20; ++i)
        {
            {
                std::lock_guard<std::mutex> lock(target_mutex_);
                next_output[i] = output_[i] + ALPHA * (target_[i] - output_[i]);
            }

            float delta = 0.0f;

            if (!has_sent_)
            {
                delta = std::abs(next_output[i]);
            }
            else
            {
                delta = std::abs(next_output[i] - last_sent_[i]);
            }

            if (delta > max_delta)
            {
                max_delta = delta;
            }
        }

        /*
        所有电机变化都小于 0.001745 rad，就不发送
        */
        if (has_sent_ && max_delta < SEND_THRESHOLD)
        {
            return;
        }

        std_msgs::msg::Float32MultiArray msg;
        msg.data.resize(20);

        for (int i = 0; i < 20; ++i)
        {
            output_[i] = next_output[i];
            msg.data[i] = output_[i];
            last_sent_[i] = output_[i];
        }

        has_sent_ = true;

        pub_->publish(msg);
    }

    

private:

    std::string landmarks_topic_;
    std::string target_joint_topic_;
    std::array<float, 20> target_;
    std::array<float, 20> output_;
    std::array<float, 20> last_sent_;

    bool has_target_;
    bool has_sent_;

    rclcpp::TimerBase::SharedPtr timer_;

    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr sub_;
    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr pub_;
    std::mutex target_mutex_; 
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<PositionToAnglesMin>());
    rclcpp::shutdown();
    return 0;
}