#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>

#include <array>
#include <cmath>

using std::placeholders::_1;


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

    if (cos_value > 1.0) cos_value = 1.0;
    if (cos_value < -1.0) cos_value = -1.0;

    double inner = std::acos(cos_value);

    return M_PI - inner;
}

class PositionToAnglesSimple : public rclcpp::Node
{
public:
    PositionToAnglesSimple()
    : Node("position_to_angles_simple")
    {
        pub_ = this->create_publisher<std_msgs::msg::Float32MultiArray>(
            "/target_joint",
            10
        );

        sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
            "/hand_landmarks",
            10,
            std::bind(&PositionToAnglesSimple::callback, this, _1)
        );

        RCLCPP_INFO(this->get_logger(), "started");
    }

private:
    void callback(const std_msgs::msg::Float32MultiArray::SharedPtr msg)
    {
        if (msg->data.size() != 63)
        {
            return;
        }

        std::array<Vec2, 21> lm;

        for (int i = 0; i < 21; i++)
        {
            lm[i].x = msg->data[i * 3 + 0];
            lm[i].y = msg->data[i * 3 + 1];
        }

        std_msgs::msg::Float32MultiArray out;
        out.data.resize(20, 0.0f);

        /*
          大拇指
        */
        out.data[2] =
            flex_rad(lm[1], lm[2], lm[3]);

        out.data[3] =
            flex_rad(lm[2], lm[3], lm[4]);

        /*
          食指
        */
        out.data[5] =
            flex_rad(lm[0], lm[5], lm[6]);

        out.data[6] =
            flex_rad(lm[5], lm[6], lm[7]);

        out.data[7] =
            flex_rad(lm[6], lm[7], lm[8]);

        /*
          中指
        */
        out.data[9] =
            flex_rad(lm[0], lm[9], lm[10]);

        out.data[10] =
            flex_rad(lm[9], lm[10], lm[11]);

        out.data[11] =
            flex_rad(lm[10], lm[11], lm[12]);

        /*
          无名指
        */
        out.data[13] =
            flex_rad(lm[0], lm[13], lm[14]);

        out.data[14] =
            flex_rad(lm[13], lm[14], lm[15]);

        out.data[15] =
            flex_rad(lm[14], lm[15], lm[16]);

        /*
          小拇指
        */
        out.data[18] =
            flex_rad(lm[17], lm[18], lm[19]);

        out.data[19] =
            flex_rad(lm[18], lm[19], lm[20]);

        pub_->publish(out);
    }

private:
    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr pub_;

    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr sub_;
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);

    

    rclcpp::spin(
        std::make_shared<PositionToAnglesSimple>()
    );

    rclcpp::shutdown();

    return 0;
}