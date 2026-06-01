#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <demo/hand_model.hpp>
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

class pub_and_sub : public rclcpp::Node {
public:
    pub_and_sub()
    : Node("PositionToAngles")
    {
        // 参数声明 - 注意默认话题名与 hand_driver 发布的一致
        this->declare_parameter<std::string>("joint_state_topic", "/joint_states");
        this->declare_parameter<std::string>("landmarks_topic", "/hand_world_landmarks");
        this->declare_parameter<std::string>("target_joint_topic", "/target_joint");
        this->declare_parameter<int>("debug_finger_id", -1);  // -1 表示所有手指

        landmarks_topic_ = this->get_parameter("landmarks_topic").as_string();
        target_joint_topic_ = this->get_parameter("target_joint_topic").as_string();
        joint_state_topic_ = this->get_parameter("joint_state_topic").as_string();

        // 订阅 MediaPipe 世界坐标 (world landmarks)
        landmark_sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
            landmarks_topic_, 10,
            std::bind(&pub_and_sub::landmark_callback, this, _1));

        // 订阅当前关节状态（弧度）
        joint_state_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
            joint_state_topic_, 10,
            std::bind(&pub_and_sub::joint_state_callback, this, _1));

        // 发布目标关节角度（弧度）
        target_joint_pub_ = this->create_publisher<std_msgs::msg::Float32MultiArray>(
            target_joint_topic_, 10);

        RCLCPP_INFO(this->get_logger(), "MediaPipe to hand angle node started.");
        RCLCPP_INFO(this->get_logger(), "Subscribing landmarks: %s", landmarks_topic_.c_str());
        RCLCPP_INFO(this->get_logger(), "Subscribing joint state: %s", joint_state_topic_.c_str());
        RCLCPP_INFO(this->get_logger(), "Publishing target joint: %s", target_joint_topic_.c_str());

        // 初始化所有手指历史角度
        for (int i = 0; i < 5; ++i) {
            last_q_[i] = Eigen::VectorXd(4);
            current_q_[i] = Eigen::VectorXd(4);

            last_q_[i] << HandMath::deg2rad(0.0),
                          HandMath::deg2rad(0.0),
                          HandMath::deg2rad(0.0),
                          HandMath::deg2rad(0.0);

            current_q_[i] = last_q_[i];
        }
    }

private:
    std::string landmarks_topic_;
    std::string target_joint_topic_;
    std::string joint_state_topic_;

    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr landmark_sub_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr target_joint_pub_;
    rclcpp::TimerBase::SharedPtr timer_;

    bool has_valid_landmarks_{false};
    HandModel hand_;
    InverseKinematics ik_;
    std::array<Eigen::VectorXd, 5> last_q_;
    bool has_last_q_{false};
    std::array<Eigen::VectorXd, 5> current_q_;
    bool has_joint_state_{false};

    // ===================================================================
    // 订阅 MediaPipe 世界 landmark，解析并调用 IK，发布目标关节弧度
    // ===================================================================
    void landmark_callback(const std_msgs::msg::Float32MultiArray::SharedPtr msg)
    {
        std::array<Point3D, LANDMARKS_PER_HAND> points;
        const size_t size = msg->data.size();

        // 至少需要 63 个值（21个点 * 3），且允许双手（126）
        if (size < VALUES_PER_HAND || size % VALUES_PER_HAND != 0) {
            RCLCPP_WARN(this->get_logger(),
                "Invalid hand landmark size: %zu. Expected 63 or 126.", size);
            return;
        }

        if (!extractHandPoints(msg->data, points)) {
            RCLCPP_WARN(this->get_logger(), "Could not extract hand landmarks.");
            return;
        }

        has_valid_landmarks_ = true;
        std::vector<float> joints = calculateJoint(points);

        if (joints.size() == 20) {
            std_msgs::msg::Float32MultiArray out_msg;
            out_msg.data = joints;
            target_joint_pub_->publish(out_msg);
        } else {
            RCLCPP_WARN(this->get_logger(), "calculateJoint returned %zu values (expected 20).", joints.size());
        }
    }

    // ===================================================================
    // 订阅当前关节状态（弧度），转换为模型角并存储
    // ===================================================================
    void joint_state_callback(const sensor_msgs::msg::JointState::SharedPtr msg)
    {
        if (msg->position.size() < 20) {
            RCLCPP_WARN(this->get_logger(),
                "Invalid joint_state position size: %zu. Expected 20.", msg->position.size());
            return;
        }

        for (int finger_id = 0; finger_id < 5; ++finger_id) {
            Eigen::VectorXd motor_rad(4);  // 驱动反馈的是电机弧度
            for (int j = 0; j < 4; ++j) {
                motor_rad[j] = msg->position[finger_id * 4 + j];
            }

            // 将电机弧度转换为度，再通过 motorDegToModelRad 映射到模型弧度
            Eigen::VectorXd motor_deg = motor_rad * (180.0 / M_PI);
            current_q_[finger_id] = hand_.getFinger(finger_id).motorDegToModelRad(motor_deg);
        }

        has_joint_state_ = true;
    }

    void timerCallback()
    {
        if (!has_valid_landmarks_) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                "No valid hand landmarks received.");
        }
    }

    // ===================================================================
    // 从一维数据中提取 21 个点
    // ===================================================================
    bool extractHandPoints(const std::vector<float>& data,
                           std::array<Point3D, LANDMARKS_PER_HAND>& points) const
    {
        for (int landmark_id = 0; landmark_id < LANDMARKS_PER_HAND; ++landmark_id) {
            const int base = landmark_id * VALUES_PER_LANDMARK;
            if (base + 2 >= static_cast<int>(data.size())) {
                return false;
            }
            points[landmark_id] = Point3D{
                data[base + 0],
                data[base + 1],
                data[base + 2]
            };
        }
        return true;
    }

    Eigen::Vector3d pointToEigen(const Point3D& p) const
    {
        return Eigen::Vector3d(static_cast<double>(p.x),
                               static_cast<double>(p.y),
                               static_cast<double>(p.z));
    }

    // ===================================================================
    // 坐标转换：MediaPipe 世界坐标系 -> 机械手模型坐标系
    // （可根据实际相机安装姿态调整）
    // ===================================================================
    Eigen::Vector3d mediapipeToHandTarget(const Eigen::Vector3d& mp_point,
                                          const Eigen::Vector3d& mp_origin,
                                          double scale) const
    {
        Eigen::Vector3d rel = mp_point - mp_origin;
        Eigen::Vector3d target;
        target.x() = -rel.z() * scale;
        target.y() =  rel.x() * scale;
        target.z() = -rel.y() * scale;
        return target;
    }

    // ===================================================================
    // 估算缩放因子：用 MediaPipe 手腕到中指尖距离 vs 机械手中指总长
    // ===================================================================
    double estimateScale(const std::array<Point3D, LANDMARKS_PER_HAND>& p) const
    {
        Eigen::Vector3d wrist = pointToEigen(p[0]);
        Eigen::Vector3d middle_tip = pointToEigen(p[12]);
        double mp_len = (middle_tip - wrist).norm();
        if (mp_len < 1e-6) return 1.0;

        // ❗️ 注意：这个值必须与 hand_model.cpp 中中指参数保持一致
        double robot_middle_len = 0.50 + 0.40 + 0.28 + 0.16;  // L1+L2+L3+Ltip

        return robot_middle_len / mp_len;
    }

    // ===================================================================
    // 核心：对每根手指执行 IK，输出 20 个电机目标弧度
    // ===================================================================
    std::vector<float> calculateJoint(const std::array<Point3D, LANDMARKS_PER_HAND>& p)
    {
        std::vector<float> output;
        output.reserve(20);

        const std::array<int, 5> tip_ids = {4, 8, 12, 16, 20};

        int debug_finger_id = this->get_parameter("debug_finger_id").as_int();

        Eigen::Vector3d mp_origin = pointToEigen(p[0]);  // 手腕
        double scale = estimateScale(p);

        for (int finger_id = 0; finger_id < 5; ++finger_id) {
            // 调试模式：只移动指定手指，其他手指保持当前角度
            if (debug_finger_id >= 0 && finger_id != debug_finger_id) {
                Eigen::VectorXd q_hold;

                if (has_joint_state_) {
                    q_hold = current_q_[finger_id];
                } else {
                    q_hold = last_q_[finger_id];
                }

                // 模型角 -> 电机度
                Eigen::VectorXd motor_deg_hold = hand_.getFinger(finger_id).modelRadToMotorDeg(q_hold);

                for (int j = 0; j < 4; ++j) {
                    double motor_rad = HandMath::deg2rad(motor_deg_hold[j]);  // 度转弧度
                    output.push_back(static_cast<float>(motor_rad));
                }
                continue;
            }

            // 正常 IK 流程
            Eigen::Vector3d mp_tip = pointToEigen(p[tip_ids[finger_id]]);
            Eigen::Vector3d target_pos = mediapipeToHandTarget(mp_tip, mp_origin, scale);

            Eigen::VectorXd q_init;
            if (has_joint_state_) {
                q_init = current_q_[finger_id];
            } else {
                q_init = last_q_[finger_id];
            }

            IKResult result = ik_.solveHandFingerPosition(hand_, finger_id, target_pos, q_init);

            Eigen::VectorXd q_solution = result.q_solution;
            last_q_[finger_id] = q_solution;

            // 模型角 -> 电机度 -> 电机弧度
            Eigen::VectorXd motor_deg = hand_.getFinger(finger_id).modelRadToMotorDeg(q_solution);

            for (int j = 0; j < 4; ++j) {
                double motor_rad = HandMath::deg2rad(motor_deg[j]);
                output.push_back(static_cast<float>(motor_rad));
            }

            RCLCPP_INFO(this->get_logger(),
                "Finger %d  IK success=%d  error=%.6f  target=[%.3f %.3f %.3f]  motor_deg=[%.2f %.2f %.2f %.2f]",
                finger_id,
                result.success ? 1 : 0,
                result.final_error,
                target_pos.x(), target_pos.y(), target_pos.z(),
                motor_deg[0], motor_deg[1], motor_deg[2], motor_deg[3]);
        }

        has_last_q_ = true;
        return output;
    }
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<pub_and_sub>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}