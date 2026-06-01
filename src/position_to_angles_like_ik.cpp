#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>

#include <array>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <functional>

static constexpr double EPS = 1e-9;
static constexpr double PI = 3.14159265358979323846;

struct Vec3
{
    double x;
    double y;
    double z;
};

static Vec3 operator+(const Vec3& a, const Vec3& b)
{
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

static Vec3 operator-(const Vec3& a, const Vec3& b)
{
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

static Vec3 operator*(double s, const Vec3& v)
{
    return {s * v.x, s * v.y, s * v.z};
}

static double dot3(const Vec3& a, const Vec3& b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static double norm3(const Vec3& v)
{
    return std::sqrt(dot3(v, v));
}

static Vec3 normalize3(const Vec3& v)
{
    const double n = norm3(v);

    if (n < EPS) {
        return {0.0, 0.0, 0.0};
    }

    return {
        v.x / n,
        v.y / n,
        v.z / n
    };
}

static double clamp_double(double x, double lo, double hi)
{
    return std::max(lo, std::min(x, hi));
}

static double wrap_pi(double x)
{
    while (x > PI) {
        x -= 2.0 * PI;
    }

    while (x < -PI) {
        x += 2.0 * PI;
    }

    return x;
}

struct Axes
{
    Vec3 side;
    Vec3 forward;
    Vec3 normal;
};

struct FingerConfig
{
    std::string name;

    // MediaPipe landmark id
    // thumb  : 1, 2, 3, 4
    // index  : 5, 6, 7, 8
    // middle : 9, 10, 11, 12
    // ring   : 13, 14, 15, 16
    // pinky  : 17, 18, 19, 20
    std::array<int, 4> ids;

    // 机械手三段长度，单位 m
    // 这里先用近似值，后面你要换成真实机械手长度
    std::array<double, 3> lengths;

    // q1 q2 q3 q4 限位，单位 rad
    std::array<std::pair<double, double>, 4> limits;
};

class PositionToAnglesLikeIK : public rclcpp::Node
{
public:
    PositionToAnglesLikeIK()
    : Node("position_to_angles_like_ik")
    {
        // =========================================================
        // ROS 参数
        // =========================================================
        this->declare_parameter<std::string>("landmark_topic", "/hand_landmarks");
        this->declare_parameter<std::string>("target_joint_topic", "/target_joint");

        // 输出频率
        // MediaPipe 只有 15Hz / 30Hz 也没关系，这里会平滑发布到 200Hz
        this->declare_parameter<double>("publish_hz", 200.0);

        // 每个发布周期最大变化量，单位 rad
        // 小一点更稳，大一点更跟手
        this->declare_parameter<double>("max_step_rad", 0.01);

        // 侧摆和弯曲增益
        this->declare_parameter<double>("q1_gain", 1.0);
        this->declare_parameter<double>("flex_gain", 1.0);

        // 弯曲方向
        // 如果张开/握拳方向反了，运行时改成 -1.0
        this->declare_parameter<double>("bend_sign", 1.0);

        // 侧摆方向
        // 如果左右反了，运行时改成 -1.0
        this->declare_parameter<double>("side_sign", 1.0);

        // 手指前方方向
        // 对 /hand_landmarks 来说，y 向下为正，所以手指向上是 -y
        // 如果上下反了，运行时改成 1.0
        this->declare_parameter<double>("forward_y_sign", -1.0);

        // 启动时自动记录 q1 零位
        // 启动时把手自然张开，正对摄像头
        this->declare_parameter<bool>("auto_zero_q1", true);
        this->declare_parameter<int>("auto_zero_samples", 25);

        landmark_topic_ = this->get_parameter("landmark_topic").as_string();
        target_joint_topic_ = this->get_parameter("target_joint_topic").as_string();

        publish_hz_ = this->get_parameter("publish_hz").as_double();
        max_step_rad_ = this->get_parameter("max_step_rad").as_double();

        q1_gain_ = this->get_parameter("q1_gain").as_double();
        flex_gain_ = this->get_parameter("flex_gain").as_double();

        bend_sign_ = this->get_parameter("bend_sign").as_double();
        side_sign_ = this->get_parameter("side_sign").as_double();
        forward_y_sign_ = this->get_parameter("forward_y_sign").as_double();

        auto_zero_q1_ = this->get_parameter("auto_zero_q1").as_bool();
        auto_zero_samples_ = this->get_parameter("auto_zero_samples").as_int();

        // =========================================================
        // 不建立手掌坐标系，直接用摄像头坐标系
        //
        // MediaPipe hand_landmarks：
        // x：画面左右
        // y：画面上下，向下为正
        // z：深度方向
        //
        // 这里假设：
        // side    = x
        // forward = -y
        // normal  = z
        // =========================================================
        axes_.side = {side_sign_, 0.0, 0.0};
        axes_.forward = {0.0, forward_y_sign_, 0.0};
        axes_.normal = {0.0, 0.0, 1.0};

        // =========================================================
        // 手指配置
        //
        // 输出 /target_joint:
        // thumb  : data[0],  data[1],  data[2],  data[3]
        // index  : data[4],  data[5],  data[6],  data[7]
        // middle : data[8],  data[9],  data[10], data[11]
        // ring   : data[12], data[13], data[14], data[15]
        // pinky  : data[16], data[17], data[18], data[19]
        //
        // 全部单位 rad
        // =========================================================
        fingers_ = {
            FingerConfig{
                "thumb",
                {1, 2, 3, 4},
                {0.035, 0.025, 0.020},
                {{
                    {-0.80, 0.80},
                    {0.00, 1.40},
                    {0.00, 1.40},
                    {0.00, 1.40}
                }}
            },
            FingerConfig{
                "index",
                {5, 6, 7, 8},
                {0.045, 0.030, 0.020},
                {{
                    {-0.60, 0.60},
                    {0.00, 1.50},
                    {0.00, 1.50},
                    {0.00, 1.50}
                }}
            },
            FingerConfig{
                "middle",
                {9, 10, 11, 12},
                {0.050, 0.035, 0.025},
                {{
                    {-0.60, 0.60},
                    {0.00, 1.50},
                    {0.00, 1.50},
                    {0.00, 1.50}
                }}
            },
            FingerConfig{
                "ring",
                {13, 14, 15, 16},
                {0.047, 0.032, 0.022},
                {{
                    {-0.60, 0.60},
                    {0.00, 1.50},
                    {0.00, 1.50},
                    {0.00, 1.50}
                }}
            },
            FingerConfig{
                "pinky",
                {17, 18, 19, 20},
                {0.040, 0.025, 0.018},
                {{
                    {-0.70, 0.70},
                    {0.00, 1.50},
                    {0.00, 1.50},
                    {0.00, 1.50}
                }}
            }
        };

        q1_zero_.fill(0.0);
        q1_zero_acc_.fill(0.0);
        q1_zero_count_ = 0;
        q1_zero_ready_ = !auto_zero_q1_;

        target_q_.fill(0.0);
        current_q_.fill(0.0);
        has_target_ = false;

        // =========================================================
        // ROS subscriber / publisher
        // =========================================================
        sub_ = this->create_subscription<std_msgs::msg::Float32MultiArray>(
            landmark_topic_,
            10,
            std::bind(&PositionToAnglesLikeIK::landmarkCallback, this, std::placeholders::_1)
        );

        pub_ = this->create_publisher<std_msgs::msg::Float32MultiArray>(
            target_joint_topic_,
            10
        );

        const double timer_period = 1.0 / publish_hz_;

        timer_ = this->create_wall_timer(
            std::chrono::duration<double>(timer_period),
            std::bind(&PositionToAnglesLikeIK::publishTimerCallback, this)
        );

        RCLCPP_INFO(this->get_logger(), "============================================");
        RCLCPP_INFO(this->get_logger(), "position_to_angles_like_ik started");
        RCLCPP_INFO(this->get_logger(), "mode               : camera axes only");
        RCLCPP_INFO(this->get_logger(), "landmark_topic     : %s", landmark_topic_.c_str());
        RCLCPP_INFO(this->get_logger(), "target_joint_topic : %s", target_joint_topic_.c_str());
        RCLCPP_INFO(this->get_logger(), "publish_hz         : %.1f", publish_hz_);
        RCLCPP_INFO(this->get_logger(), "max_step_rad       : %.4f", max_step_rad_);
        RCLCPP_INFO(this->get_logger(), "q1_gain            : %.3f", q1_gain_);
        RCLCPP_INFO(this->get_logger(), "flex_gain          : %.3f", flex_gain_);
        RCLCPP_INFO(this->get_logger(), "bend_sign          : %.3f", bend_sign_);
        RCLCPP_INFO(this->get_logger(), "side_sign          : %.3f", side_sign_);
        RCLCPP_INFO(this->get_logger(), "forward_y_sign     : %.3f", forward_y_sign_);
        RCLCPP_INFO(this->get_logger(), "auto_zero_q1       : %s", auto_zero_q1_ ? "true" : "false");
        RCLCPP_INFO(this->get_logger(), "output unit        : rad");
        RCLCPP_INFO(this->get_logger(), "============================================");
    }

private:
    // =============================================================
    // MediaPipe landmark callback
    // =============================================================
    void landmarkCallback(const std_msgs::msg::Float32MultiArray::SharedPtr msg)
    {
        if (msg->data.size() < 63) {
            RCLCPP_WARN(
                this->get_logger(),
                "landmark data too short: %zu, expected 63",
                msg->data.size()
            );
            return;
        }

        std::array<Vec3, 21> lm;

        for (int i = 0; i < 21; ++i) {
            lm[i] = {
                static_cast<double>(msg->data[i * 3 + 0]),
                static_cast<double>(msg->data[i * 3 + 1]),
                static_cast<double>(msg->data[i * 3 + 2])
            };
        }

        const std::array<double, 5> q1_raw_list = computeAllQ1Raw(lm);

        // =========================================================
        // 自动记录 q1 零位
        // 启动时手保持自然张开，正对摄像头
        // 前 auto_zero_samples 帧用于侧摆零位
        // =========================================================
        if (auto_zero_q1_ && !q1_zero_ready_) {
            for (size_t i = 0; i < 5; ++i) {
                q1_zero_acc_[i] += q1_raw_list[i];
            }

            q1_zero_count_++;

            if (q1_zero_count_ >= auto_zero_samples_) {
                for (size_t i = 0; i < 5; ++i) {
                    q1_zero_[i] = q1_zero_acc_[i] / static_cast<double>(q1_zero_count_);
                }

                q1_zero_ready_ = true;

                RCLCPP_INFO(
                    this->get_logger(),
                    "q1 auto zero finished: %.3f %.3f %.3f %.3f %.3f",
                    q1_zero_[0],
                    q1_zero_[1],
                    q1_zero_[2],
                    q1_zero_[3],
                    q1_zero_[4]
                );
            }

            // 零位没完成前，先输出 0，避免乱动
            target_q_.fill(0.0);
            has_target_ = true;
            return;
        }

        std::array<double, 20> q_all;
        q_all.fill(0.0);

        for (size_t finger_id = 0; finger_id < fingers_.size(); ++finger_id) {
            const std::array<double, 4> q = computeFingerIK(
                static_cast<int>(finger_id),
                fingers_[finger_id],
                lm,
                q1_raw_list[finger_id]
            );

            const size_t base_index = finger_id * 4;

            q_all[base_index + 0] = q[0];
            q_all[base_index + 1] = q[1];
            q_all[base_index + 2] = q[2];
            q_all[base_index + 3] = q[3];
        }

        target_q_ = q_all;
        has_target_ = true;
    }

    // =============================================================
    // 平滑发布 /target_joint
    // =============================================================
    void publishTimerCallback()
    {
        if (!has_target_) {
            return;
        }

        for (size_t i = 0; i < current_q_.size(); ++i) {
            const double diff = target_q_[i] - current_q_[i];

            // 每个周期最多变化 max_step_rad
            const double step = clamp_double(diff, -max_step_rad_, max_step_rad_);

            current_q_[i] += step;
        }

        std_msgs::msg::Float32MultiArray msg;
        msg.data.resize(20);

        for (size_t i = 0; i < 20; ++i) {
            msg.data[i] = static_cast<float>(current_q_[i]);
        }

        pub_->publish(msg);
    }

    // =============================================================
    // 计算 q1 原始侧摆角
    // =============================================================
    std::array<double, 5> computeAllQ1Raw(const std::array<Vec3, 21>& lm)
    {
        std::array<double, 5> q1_raw;
        q1_raw.fill(0.0);

        for (size_t finger_id = 0; finger_id < fingers_.size(); ++finger_id) {
            const auto& cfg = fingers_[finger_id];

            const Vec3 base = lm[cfg.ids[0]];
            const Vec3 first = lm[cfg.ids[1]];

            const Vec3 v = first - base;

            const double side = dot3(v, axes_.side);
            const double forward = dot3(v, axes_.forward);

            // q1_raw:
            // 手指第一段在相机平面内的左右偏角
            q1_raw[finger_id] = std::atan2(side, forward);
        }

        return q1_raw;
    }

    // =============================================================
    // 单根手指类 IK
    // =============================================================
    std::array<double, 4> computeFingerIK(
        int finger_id,
        const FingerConfig& cfg,
        const std::array<Vec3, 21>& lm,
        double q1_raw
    )
    {
        const auto& ids = cfg.ids;
        const auto& limits = cfg.limits;

        const double L2 = cfg.lengths[0];
        const double L3 = cfg.lengths[1];
        const double L4 = cfg.lengths[2];

        const Vec3 base = lm[ids[0]];
        const Vec3 joint1 = lm[ids[1]];
        const Vec3 joint2 = lm[ids[2]];
        const Vec3 tip = lm[ids[3]];

        (void)joint1;

        // =========================================================
        // 1. q1：侧摆
        // =========================================================
        double q1 = wrap_pi(q1_raw - q1_zero_[finger_id]);
        q1 *= q1_gain_;
        q1 = clamp_double(q1, limits[0].first, limits[0].second);

        // =========================================================
        // 2. 构造当前手指弯曲平面方向
        //
        // 不建立手掌坐标系，所以直接基于相机平面：
        // plane_forward = cos(q1_raw) * forward + sin(q1_raw) * side
        // =========================================================
        Vec3 plane_forward =
            std::cos(q1_raw) * axes_.forward +
            std::sin(q1_raw) * axes_.side;

        plane_forward = normalize3(plane_forward);

        if (norm3(plane_forward) < EPS) {
            return {q1, 0.0, 0.0, 0.0};
        }

        const Vec3 plane_normal = axes_.normal;

        // =========================================================
        // 3. 目标指尖位置投影到弯曲平面
        //
        // u：沿手指伸直方向
        // v：沿深度方向，也就是弯曲方向
        // =========================================================
        const Vec3 v_tip = tip - base;

        const double u_raw = dot3(v_tip, plane_forward);
        const double v_raw = bend_sign_ * dot3(v_tip, plane_normal);

        // =========================================================
        // 4. 人手尺寸缩放到机械手尺寸
        //
        // 如果输入是 /hand_landmarks，x/y/z 是归一化量；
        // 如果输入是 /hand_world_landmarks，则单位近似 m。
        // 这里统一使用长度比例缩放。
        // =========================================================
        const double human_len =
            norm3(lm[ids[1]] - lm[ids[0]]) +
            norm3(lm[ids[2]] - lm[ids[1]]) +
            norm3(lm[ids[3]] - lm[ids[2]]);

        const double robot_len = L2 + L3 + L4;

        if (human_len < EPS) {
            return {q1, 0.0, 0.0, 0.0};
        }

        const double scale = robot_len / human_len;

        const double u = u_raw * scale;
        const double v = v_raw * scale;

        // =========================================================
        // 5. 指尖方向 phi
        //
        // 用最后一节 joint2 -> tip 的方向估计指尖方向
        // =========================================================
        const Vec3 last_vec = tip - joint2;

        const double last_u = dot3(last_vec, plane_forward);
        const double last_v = bend_sign_ * dot3(last_vec, plane_normal);

        const double phi = std::atan2(last_v, last_u);

        // =========================================================
        // 6. 平面 3R 解析 IK
        // =========================================================
        const std::array<std::pair<double, double>, 3> ik_limits = {
            limits[1],
            limits[2],
            limits[3]
        };

        const int base_index = finger_id * 4;

        const std::array<double, 3> prev = {
            target_q_[base_index + 1],
            target_q_[base_index + 2],
            target_q_[base_index + 3]
        };

        auto q234 = planar3RIK(
            u,
            v,
            phi,
            {L2, L3, L4},
            ik_limits,
            prev
        );

        double q2 = q234[0] * flex_gain_;
        double q3 = q234[1] * flex_gain_;
        double q4 = q234[2] * flex_gain_;

        q2 = clamp_double(q2, limits[1].first, limits[1].second);
        q3 = clamp_double(q3, limits[2].first, limits[2].second);
        q4 = clamp_double(q4, limits[3].first, limits[3].second);

        return {q1, q2, q3, q4};
    }

    // =============================================================
    // 平面 3R 解析 IK
    //
    // 已知：
    //   指尖目标位置 (u, v)
    //   指尖方向 phi
    //   三段长度 L2, L3, L4
    //
    // 求：
    //   q2 q3 q4
    //
    // 全部单位 rad
    // =============================================================
    std::array<double, 3> planar3RIK(
        double u,
        double v,
        double phi,
        const std::array<double, 3>& lengths,
        const std::array<std::pair<double, double>, 3>& limits,
        const std::array<double, 3>& prev
    )
    {
        const double L2 = lengths[0];
        const double L3 = lengths[1];
        const double L4 = lengths[2];

        // 虚拟腕点
        double uw = u - L4 * std::cos(phi);
        double vw = v - L4 * std::sin(phi);

        double r = std::sqrt(uw * uw + vw * vw);

        const double r_max = L2 + L3 - 1e-6;
        const double r_min = std::abs(L2 - L3) + 1e-6;

        // 目标太远，压到最大可达范围
        if (r > r_max) {
            const double scale = r_max / std::max(r, EPS);
            uw *= scale;
            vw *= scale;
            r = r_max;
        }

        // 目标太近，压到最小可达范围
        if (r < r_min) {
            const double scale = r_min / std::max(r, EPS);
            uw *= scale;
            vw *= scale;
            r = r_min;
        }

        double D = (uw * uw + vw * vw - L2 * L2 - L3 * L3) / (2.0 * L2 * L3);
        D = clamp_double(D, -1.0, 1.0);

        struct Candidate
        {
            double score;
            double q2;
            double q3;
            double q4;
        };

        std::vector<Candidate> candidates;

        // 两组解，类似肘上/肘下
        for (double s : {1.0, -1.0}) {
            const double q3 = std::atan2(
                s * std::sqrt(std::max(0.0, 1.0 - D * D)),
                D
            );

            const double q2 =
                std::atan2(vw, uw) -
                std::atan2(
                    L3 * std::sin(q3),
                    L2 + L3 * std::cos(q3)
                );

            const double q4 = phi - q2 - q3;

            const std::array<double, 3> q = {q2, q3, q4};

            double violation = 0.0;

            for (size_t i = 0; i < 3; ++i) {
                if (q[i] < limits[i].first) {
                    violation += std::abs(limits[i].first - q[i]);
                } else if (q[i] > limits[i].second) {
                    violation += std::abs(q[i] - limits[i].second);
                }
            }

            // 优先选择：
            // 1. 不超限
            // 2. 跟上一帧更接近
            const double smooth_cost =
                std::abs(q2 - prev[0]) +
                std::abs(q3 - prev[1]) +
                std::abs(q4 - prev[2]);

            const double score = violation * 100.0 + smooth_cost;

            candidates.push_back({score, q2, q3, q4});
        }

        std::sort(
            candidates.begin(),
            candidates.end(),
            [](const Candidate& a, const Candidate& b) {
                return a.score < b.score;
            }
        );

        double q2 = candidates[0].q2;
        double q3 = candidates[0].q3;
        double q4 = candidates[0].q4;

        q2 = clamp_double(q2, limits[0].first, limits[0].second);
        q3 = clamp_double(q3, limits[1].first, limits[1].second);
        q4 = clamp_double(q4, limits[2].first, limits[2].second);

        return {q2, q3, q4};
    }

private:
    std::string landmark_topic_;
    std::string target_joint_topic_;

    double publish_hz_;
    double max_step_rad_;

    double q1_gain_;
    double flex_gain_;

    double bend_sign_;
    double side_sign_;
    double forward_y_sign_;

    bool auto_zero_q1_;
    int auto_zero_samples_;

    Axes axes_;

    std::vector<FingerConfig> fingers_;

    std::array<double, 5> q1_zero_;
    std::array<double, 5> q1_zero_acc_;
    int q1_zero_count_;
    bool q1_zero_ready_;

    std::array<double, 20> target_q_;
    std::array<double, 20> current_q_;
    bool has_target_;

    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr sub_;
    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr pub_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);

    auto node = std::make_shared<PositionToAnglesLikeIK>();

    try {
        rclcpp::spin(node);
    } catch (const std::exception& e) {
        RCLCPP_ERROR(node->get_logger(), "exception: %s", e.what());
    }

    rclcpp::shutdown();
    return 0;
}