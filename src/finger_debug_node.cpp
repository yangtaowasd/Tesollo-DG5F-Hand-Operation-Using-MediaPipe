#include <rclcpp/rclcpp.hpp>

#include <std_msgs/msg/float32_multi_array.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include <array>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <memory>

using std::placeholders::_1;

/*
================================================================================
 finger_debug_node.cpp

 这个版本是按你的三个 topic 改过的：

   1. /hand_landmarks
      类型: std_msgs::msg::Float32MultiArray
      内容: 21个 MediaPipe landmark，每个点 xyz
      data = [x0,y0,z0, x1,y1,z1, ... x20,y20,z20]

   2. /joint_state
      类型: sensor_msgs::msg::JointState
      内容: 当前机械手角度反馈
      用途: 调试时其它手指保持当前位置，不要归零

   3. /target_joint
      类型: std_msgs::msg::Float32MultiArray
      内容: 20个目标角度
      顺序: finger_id * 4 + motor_id

 手指编号：
   finger 0 = 大拇指
   finger 1 = 食指
   finger 2 = 中指
   finger 3 = 无名指
   finger 4 = 小拇指

 电机编号：
   motor 0
   motor 1
   motor 2
   motor 3

 调试原则：
   先只调一根手指。
   例如 debug_finger_id = 1，只调食指。
   其它手指从 /joint_state 读取当前角度并保持。
================================================================================
*/

class FingerDebugNode : public rclcpp::Node
{
public:
    FingerDebugNode()
    : Node("finger_debug_node")
    {
        /*
        ========================================================================
         [修改 1] topic 改成你的三个 topic
        ========================================================================
        */
        this->declare_parameter<std::string>("joint_state_topic", "/joint_state");
        this->declare_parameter<std::string>("landmarks_topic", "/hand_landmarks");
        this->declare_parameter<std::string>("target_joint_topic", "/target_joint");

        /*
        ========================================================================
         [修改 2] 单手指调试参数
        ========================================================================
        */
        this->declare_parameter<int>("debug_finger_id", 2);
        this->declare_parameter<bool>("only_debug_finger", true);

        /*
        ========================================================================
         [修改 3] 单位参数

         joint_state_use_rad:
           true  = /joint_state 是弧度
           false = /joint_state 是角度

         target_joint_use_rad:
           true  = /target_joint 发布弧度
           false = /target_joint 发布角度

         如果你的 hand_driver 里面用的是 set_position_rad，
         那 target_joint_use_rad 应该是 true。
        ========================================================================
        */
        this->declare_parameter<bool>("joint_state_use_rad", true);
        this->declare_parameter<bool>("target_joint_use_rad", true);

        /*
        ========================================================================
         [修改 4] 安全和坐标参数
        ========================================================================
        */
        this->declare_parameter<double>("scale", 1.0);
        this->declare_parameter<double>("max_abs_deg", 30.0);
        this->declare_parameter<bool>("use_relative_mcp", true);

        joint_state_topic_ = this->get_parameter("joint_state_topic").as_string();
        landmarks_topic_ = this->get_parameter("landmarks_topic").as_string();
        target_joint_topic_ = this->get_parameter("target_joint_topic").as_string();

        load_runtime_params();

        current_joint_deg_.fill(0.0);
        last_target_deg_.fill(0.0);

        /*
        ========================================================================
         [修改 5] /hand_landmarks 的类型改成 Float32MultiArray
        ========================================================================
        */
        landmark_sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
            landmarks_topic_,
            10,
            std::bind(&FingerDebugNode::landmark_callback, this, _1)
        );

        /*
        ========================================================================
         [修改 6] /joint_state 还是 JointState
        ========================================================================
        */
        joint_state_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
            joint_state_topic_,
            10,
            std::bind(&FingerDebugNode::joint_state_callback, this, _1)
        );

        /*
        ========================================================================
         [修改 7] /target_joint 的类型改成 Float32MultiArray
        ========================================================================
        */
        target_joint_pub_ = this->create_publisher<std_msgs::msg::Float32MultiArray>(
            target_joint_topic_,
            10
        );

        RCLCPP_WARN(this->get_logger(), "finger_debug_node started");
        RCLCPP_WARN(this->get_logger(), "landmarks_topic    = %s", landmarks_topic_.c_str());
        RCLCPP_WARN(this->get_logger(), "joint_state_topic  = %s", joint_state_topic_.c_str());
        RCLCPP_WARN(this->get_logger(), "target_joint_topic = %s", target_joint_topic_.c_str());
        RCLCPP_WARN(this->get_logger(), "debug_finger_id    = %d", debug_finger_id_);
        RCLCPP_WARN(this->get_logger(), "joint_state_use_rad  = %s", joint_state_use_rad_ ? "true" : "false");
        RCLCPP_WARN(this->get_logger(), "target_joint_use_rad = %s", target_joint_use_rad_ ? "true" : "false");
    }

private:
    struct Vec3
    {
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
    };

    struct MotorCalib
    {
        std::array<double, 4> sign;
        std::array<double, 4> zero;
    };

private:
    std::string joint_state_topic_;
    std::string landmarks_topic_;
    std::string target_joint_topic_;

    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr landmark_sub_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr target_joint_pub_;

    int debug_finger_id_ = 1;
    bool only_debug_finger_ = true;

    bool joint_state_use_rad_ = true;
    bool target_joint_use_rad_ = true;

    bool use_relative_mcp_ = true;
    double scale_ = 1.0;
    double max_abs_deg_ = 30.0;

    bool have_joint_state_ = false;

    // 当前机械手角度，内部统一保存为 deg
    std::array<double, 20> current_joint_deg_{};

    // 上一次输出目标角度，内部统一保存为 deg
    std::array<double, 20> last_target_deg_{};

    /*
    ================================================================================
     这里调方向和零位。

     sign:
       +1 = 方向不变
       -1 = 方向反转

     zero:
       零位补偿，单位 deg

     例如：
       食指 motor 0 方向反了：
         finger 1 的 sign[0] 改成 -1

       食指 motor 1 并拢时偏了 +5度：
         finger 1 的 zero[1] 改成 -5
    ================================================================================
    */
    std::array<MotorCalib, 5> motor_calib_ = {{
        // finger 0: 大拇指
        MotorCalib{
            std::array<double, 4>{+1.0, +1.0, +1.0, +1.0},
            std::array<double, 4>{ 0.0,  0.0,  0.0,  0.0}
        },

        // finger 1: 食指
        MotorCalib{
            std::array<double, 4>{+1.0, +1.0, +1.0, +1.0},
            std::array<double, 4>{ 0.0,  0.0,  0.0,  0.0}
        },

        // finger 2: 中指
        MotorCalib{
            std::array<double, 4>{+1.0, +1.0, +1.0, +1.0},
            std::array<double, 4>{ 0.0,  0.0,  0.0,  0.0}
        },

        // finger 3: 无名指
        MotorCalib{
            std::array<double, 4>{+1.0, +1.0, +1.0, +1.0},
            std::array<double, 4>{ 0.0,  0.0,  0.0,  0.0}
        },

        // finger 4: 小拇指
        MotorCalib{
            std::array<double, 4>{+1.0, +1.0, +1.0, +1.0},
            std::array<double, 4>{ 0.0,  0.0,  0.0,  0.0}
        }
    }};

private:
    void load_runtime_params()
    {
        debug_finger_id_ = this->get_parameter("debug_finger_id").as_int();
        only_debug_finger_ = this->get_parameter("only_debug_finger").as_bool();

        joint_state_use_rad_ = this->get_parameter("joint_state_use_rad").as_bool();
        target_joint_use_rad_ = this->get_parameter("target_joint_use_rad").as_bool();

        scale_ = this->get_parameter("scale").as_double();
        max_abs_deg_ = this->get_parameter("max_abs_deg").as_double();
        use_relative_mcp_ = this->get_parameter("use_relative_mcp").as_bool();

        debug_finger_id_ = std::clamp(debug_finger_id_, 0, 4);
    }

    static double deg2rad(double deg)
    {
        constexpr double PI = 3.14159265358979323846;
        return deg * PI / 180.0;
    }

    static double rad2deg(double rad)
    {
        constexpr double PI = 3.14159265358979323846;
        return rad * 180.0 / PI;
    }

    double clamp_deg(double value) const
    {
        if (value > max_abs_deg_) return max_abs_deg_;
        if (value < -max_abs_deg_) return -max_abs_deg_;
        return value;
    }

    int get_mcp_index(int finger_id) const
    {
        switch (finger_id)
        {
            case 0: return 2;   // thumb_mcp
            case 1: return 5;   // index_mcp
            case 2: return 9;   // middle_mcp
            case 3: return 13;  // ring_mcp
            case 4: return 17;  // pinky_mcp
            default: return 5;
        }
    }

    int get_tip_index(int finger_id) const
    {
        switch (finger_id)
        {
            case 0: return 4;   // thumb_tip
            case 1: return 8;   // index_tip
            case 2: return 12;  // middle_tip
            case 3: return 16;  // ring_tip
            case 4: return 20;  // pinky_tip
            default: return 8;
        }
    }
        /*
    ================================================================================
     获取每根手指的 MediaPipe 关节点编号

     四指：
       MCP - PIP - DIP - TIP

     拇指：
       CMC - MCP - IP - TIP
       这里为了统一，也返回 1,2,3,4
    ================================================================================
    */
    bool get_finger_joint_indices(
        int finger_id,
        int& a_id,
        int& b_id,
        int& c_id,
        int& d_id
    ) const
    {
        switch (finger_id)
        {
            case 0:
                // 大拇指: CMC, MCP, IP, TIP
                a_id = 1;
                b_id = 2;
                c_id = 3;
                d_id = 4;
                return true;

            case 1:
                // 食指: MCP, PIP, DIP, TIP
                a_id = 5;
                b_id = 6;
                c_id = 7;
                d_id = 8;
                return true;

            case 2:
                // 中指: MCP, PIP, DIP, TIP
                a_id = 9;
                b_id = 10;
                c_id = 11;
                d_id = 12;
                return true;

            case 3:
                // 无名指: MCP, PIP, DIP, TIP
                a_id = 13;
                b_id = 14;
                c_id = 15;
                d_id = 16;
                return true;

            case 4:
                // 小拇指: MCP, PIP, DIP, TIP
                a_id = 17;
                b_id = 18;
                c_id = 19;
                d_id = 20;
                return true;

            default:
                return false;
        }
    }

    Vec3 read_landmark(
        const std_msgs::msg::Float32MultiArray::SharedPtr msg,
        int landmark_id
    ) const
    {
        Vec3 p;

        int base = landmark_id * 3;

        p.x = static_cast<double>(msg->data[base + 0]);
        p.y = static_cast<double>(msg->data[base + 1]);
        p.z = static_cast<double>(msg->data[base + 2]);

        return p;
    }

        /*
    ================================================================================
     计算 a-b-c 的夹角，单位 deg

     也就是计算 b 点处的角度。

     手指伸直：
       angle 接近 180 deg

     手指弯曲：
       angle 变小

     所以弯曲角可以用：
       bend = 180 - angle
    ================================================================================
    */
    double angle_abc_deg(
        const Vec3& a,
        const Vec3& b,
        const Vec3& c
    ) const
    {
        const double v1x = a.x - b.x;
        const double v1y = a.y - b.y;
        const double v1z = a.z - b.z;

        const double v2x = c.x - b.x;
        const double v2y = c.y - b.y;
        const double v2z = c.z - b.z;

        const double dot = v1x * v2x + v1y * v2y + v1z * v2z;

        const double n1 = std::sqrt(v1x * v1x + v1y * v1y + v1z * v1z);
        const double n2 = std::sqrt(v2x * v2x + v2y * v2y + v2z * v2z);

        if (n1 < 1e-6 || n2 < 1e-6)
        {
            return 180.0;
        }

        double cos_value = dot / (n1 * n2);
        cos_value = std::clamp(cos_value, -1.0, 1.0);

        return rad2deg(std::acos(cos_value));
    }

    /*
    ================================================================================
     普通范围限制
    ================================================================================
    */
    double clamp_range(
        double value,
        double min_value,
        double max_value
    ) const
    {
        if (value < min_value) return min_value;
        if (value > max_value) return max_value;
        return value;
    }

    Vec3 calc_target_from_landmark(
        const std_msgs::msg::Float32MultiArray::SharedPtr msg,
        int finger_id
    ) const
    {
        int mcp_id = get_mcp_index(finger_id);
        int tip_id = get_tip_index(finger_id);

        Vec3 mcp = read_landmark(msg, mcp_id);
        Vec3 tip = read_landmark(msg, tip_id);

        Vec3 target;

        /*
        ========================================================================
         关键：
         MediaPipe 的绝对 xyz 不能直接给 IK。
         调试时先用 tip - mcp。
        ========================================================================
        */
        if (use_relative_mcp_)
        {
            target.x = tip.x - mcp.x;
            target.y = tip.y - mcp.y;
            target.z = tip.z - mcp.z;
        }
        else
        {
            target = tip;
        }

        /*
        ========================================================================
         坐标轴转换区

         现在先保持：
           robot.x = mediapipe.x
           robot.y = mediapipe.y
           robot.z = mediapipe.z

         如果左右反了，改：
           robot.y = -target.y * scale_;

         如果前后反了，改：
           robot.x = -target.x * scale_;

         如果上下反了，改：
           robot.z = -target.z * scale_;
        ========================================================================
        */
        Vec3 robot;

        robot.x =  target.x * scale_;
        robot.y =  target.y * scale_;
        robot.z =  target.z * scale_;

        return robot;
    }

    /*
    ================================================================================
     临时 IK。

     注意：
       这个不是最终 IK。
       只是为了先调 topic、方向、零位、单手指控制。

     后面你把这里替换成你自己的 HandModel + InverseKinematics。
    ================================================================================
    */
    /*
    ================================================================================
     debug_simple_ik

     目标：
       不是最终 IK。
       这个版本是为了确保：
         选中的一根手指 j1/j2/j3/j4 都能动。

     j1：
       用 tip - mcp 的方向估计横摆角。

     j2/j3/j4：
       用 MediaPipe 的 MCP/PIP/DIP/TIP 三点夹角估计抓握角。
    ================================================================================
    */
    std::array<double, 4> debug_simple_ik(
        int finger_id,
        const Vec3& target,
        const std_msgs::msg::Float32MultiArray::SharedPtr msg
    ) const
    {
        std::array<double, 4> q_deg = {0.0, 0.0, 0.0, 0.0};

        /*
        ========================================================================
         j1 横摆角

         target 是 tip - mcp。
         用 y / z 估计左右偏转。

         注意：
           j1 最后会在 apply_motor_calib() 里面限制到 -30 ~ +30。
        ========================================================================
        */
        double side_angle = std::atan2(
            target.y,
            std::abs(target.z) + 1e-6
        ) * 180.0 / 3.14159265358979323846;

        q_deg[0] = side_angle;

        /*
        ========================================================================
         读取当前手指的四个 MediaPipe 点
        ========================================================================
        */
        int id0 = 0;
        int id1 = 0;
        int id2 = 0;
        int id3 = 0;

        bool ok = get_finger_joint_indices(
            finger_id,
            id0,
            id1,
            id2,
            id3
        );

        if (!ok)
        {
            return q_deg;
        }

        Vec3 p0 = read_landmark(msg, id0);
        Vec3 p1 = read_landmark(msg, id1);
        Vec3 p2 = read_landmark(msg, id2);
        Vec3 p3 = read_landmark(msg, id3);

        /*
        ========================================================================
         计算两个主要弯曲角

         angle1:
           四指时是 PIP 角，也就是 MCP-PIP-DIP
           拇指时是 MCP 角，也就是 CMC-MCP-IP

         angle2:
           四指时是 DIP 角，也就是 PIP-DIP-TIP
           拇指时是 IP 角，也就是 MCP-IP-TIP
        ========================================================================
        */
        double angle1 = angle_abc_deg(p0, p1, p2);
        double angle2 = angle_abc_deg(p1, p2, p3);

        double bend1 = 180.0 - angle1;
        double bend2 = 180.0 - angle2;

        /*
        ========================================================================
         限制异常值

         MediaPipe 有时候点会抖，或者识别错。
         所以 bend 不能无限大。
        ========================================================================
        */
        bend1 = clamp_range(bend1, 0.0, 100.0);
        bend2 = clamp_range(bend2, 0.0, 100.0);

        /*
        ========================================================================
         去掉小抖动

         5 度以内认为没动。
        ========================================================================
        */
        if (bend1 < 5.0) bend1 = 0.0;
        if (bend2 < 5.0) bend2 = 0.0;

        /*
        ========================================================================
         每根手指的临时映射

         四指：
           j1 = 左右摆动
           j2 = 根部抓握
           j3 = 中部抓握
           j4 = 末端抓握

         拇指：
           j1 = 横向摆动
           j2 = 立置电机，控制朝前/朝左右
           j3 = 抓握
           j4 = 抓握
        ========================================================================
        */
        if (finger_id == 0)
        {
            /*
             大拇指结构特殊：
               id0 = CMC
               id1 = MCP
               id2 = IP
               id3 = TIP

             j2 这里先用 target.x 做一个临时前后方向控制。
             如果方向反了，改 q_deg[1] 前面的正负号。
            */
            double forward_angle = std::atan2(
                target.x,
                std::sqrt(target.y * target.y + target.z * target.z) + 1e-6
            ) * 180.0 / 3.14159265358979323846;

            q_deg[1] = forward_angle;
            q_deg[2] = bend1 * 0.80;
            q_deg[3] = bend2 * 0.80;
        }
        else
        {
            /*
             食指 / 中指 / 无名指 / 小拇指

             bend1 主要来自 PIP 弯曲。
             bend2 主要来自 DIP 弯曲。

             这里先让 j2/j3/j4 都动起来。
             后面觉得不自然，再单独调比例。
            */
            q_deg[1] = bend1 * 0.55;
            q_deg[2] = bend1 * 0.75;
            q_deg[3] = bend2 * 0.75;
        }

        return q_deg;
    }

    /*
    ================================================================================
     电机方向、零位、限位处理

     这里改成：
       j1       : -30 ~ +30 deg
       j2/j3/j4 : 0 ~ 90 deg

     原因：
       j1 是横摆轴，范围太大会导致手指乱偏。
       j2/j3/j4 是抓握轴，需要更大范围。
    ================================================================================
    */
    std::array<double, 4> apply_motor_calib(
        int finger_id,
        const std::array<double, 4>& q_deg
    ) const
    {
        std::array<double, 4> motor_deg = {0.0, 0.0, 0.0, 0.0};

        for (int j = 0; j < 4; ++j)
        {
            motor_deg[j] =
                motor_calib_[finger_id].zero[j] +
                motor_calib_[finger_id].sign[j] * q_deg[j];

            if (j == 0)
            {
                // j1 横摆轴
                motor_deg[j] = clamp_range(motor_deg[j], -30.0, 30.0);
            }
            else
            {
                // j2/j3/j4 抓握轴
                motor_deg[j] = clamp_range(motor_deg[j], 0.0, 90.0);
            }
        }

        return motor_deg;
    }

private:
    /*
    ================================================================================
     /joint_state 回调

     作用：
       保存当前机械手角度。
       这样只调一根手指时，其它手指不会归零。
    ================================================================================
    */
    void joint_state_callback(
        const sensor_msgs::msg::JointState::SharedPtr msg
    )
    {
        if (msg->position.size() < 20)
        {
            RCLCPP_WARN(
                this->get_logger(),
                "/joint_state position size < 20: %zu",
                msg->position.size()
            );
            return;
        }

        for (int i = 0; i < 20; ++i)
        {
            if (joint_state_use_rad_)
            {
                current_joint_deg_[i] = rad2deg(msg->position[i]);
            }
            else
            {
                current_joint_deg_[i] = msg->position[i];
            }
        }

        have_joint_state_ = true;
    }

    /*
    ================================================================================
     /hand_landmarks 回调

     作用：
       只计算 debug_finger_id 这一根手指。
       其它手指保持 /joint_state 当前角度。
       最后发布到 /target_joint。
    ================================================================================
    */
    void landmark_callback(
        const std_msgs::msg::Float32MultiArray::SharedPtr msg
    )
    {
        load_runtime_params();

        if (msg->data.size() < 63)
        {
            RCLCPP_WARN(
                this->get_logger(),
                "/hand_landmarks data size < 63: %zu",
                msg->data.size()
            );
            return;
        }

        /*
        ========================================================================
         输出基础：

         有 /joint_state：
           其它手指保持当前机械手角度。

         没有 /joint_state：
           用上一帧目标。
        ========================================================================
        */
        std::array<double, 20> target_deg;

        if (have_joint_state_)
        {
            target_deg = current_joint_deg_;
        }
        else
        {
            target_deg = last_target_deg_;
        }

        for (int finger_id = 0; finger_id < 5; ++finger_id)
        {
            if (only_debug_finger_ && finger_id != debug_finger_id_)
            {
                continue;
            }

            Vec3 target = calc_target_from_landmark(msg, finger_id);

            /*
            ====================================================================
             这里是以后接你真正 IK 的地方。

             现在：
               q_deg = debug_simple_ik(...)

             以后替换成类似：
               q_deg = ik_.solveFingerIK(finger_id, target);

             要求：
               q_deg 必须是角度 deg。
            ====================================================================
            */
            std::array<double, 4> q_deg = debug_simple_ik(finger_id, target, msg);

            std::array<double, 4> motor_deg =
                apply_motor_calib(finger_id, q_deg);

            for (int j = 0; j < 4; ++j)
            {
                int out_index = finger_id * 4 + j;
                target_deg[out_index] = motor_deg[j];
            }

            RCLCPP_INFO(
                this->get_logger(),
                "DEBUG finger=%d target=[%.4f %.4f %.4f] q_deg=[%.2f %.2f %.2f %.2f] motor_deg=[%.2f %.2f %.2f %.2f]",
                finger_id,
                target.x, target.y, target.z,
                q_deg[0], q_deg[1], q_deg[2], q_deg[3],
                motor_deg[0], motor_deg[1], motor_deg[2], motor_deg[3]
            );
        }

        last_target_deg_ = target_deg;

        std_msgs::msg::Float32MultiArray out;
        out.data.resize(20);

        for (int i = 0; i < 20; ++i)
        {
            if (target_joint_use_rad_)
            {
                out.data[i] = static_cast<float>(deg2rad(target_deg[i]));
            }
            else
            {
                out.data[i] = static_cast<float>(target_deg[i]);
            }
        }

        target_joint_pub_->publish(out);
    }
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<FingerDebugNode>());
    rclcpp::shutdown();
    return 0;
}