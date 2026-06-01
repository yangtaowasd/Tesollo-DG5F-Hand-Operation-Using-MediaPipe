#ifndef HAND_MODEL_H
#define HAND_MODEL_H

#include <eigen3/Eigen/Dense>
#include <array>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <algorithm>


namespace HandMath {

inline double deg2rad(double deg) {
    return deg * M_PI / 180.0;
}

inline double rad2deg(double rad) {
    return rad * 180.0 / M_PI;
}

inline double clampDouble(double value, double lower, double upper) {
    return std::max(lower, std::min(value, upper));
}
} 


/**
 * @brief DH 参数（标准 DH 约定，theta 为关节变量）
 *        变换顺序：绕z旋转theta，沿z平移d，沿x平移a，绕x旋转alpha
 */
struct DHParam {
    double a;       ///< 连杆长度（沿 x_i）
    double alpha;   ///< 连杆扭转角（绕 x_i，弧度）
    double d;       ///< 连杆偏距（沿 z_{i-1}）
    double theta_offset; ///< 关节零位偏移（实际转角 = theta + offset）
    double min;     ///< 关节角度下限（弧度）
    double max;     ///< 关节角度上限（弧度）
    int direction;
    double motor_zero_deg; ///< 电机零位，单位：度
    double model_zero_rad; ///< 模型零位，单位：弧度

    double motor_min_deg;  ///< 电机命令下限，单位：度
    double motor_max_deg;  ///< 电机命令上限，单位：度



    DHParam(double a_ = 0,
            double alpha_ = 0,
            double d_ = 0,
            double offset_ = 0,
            double min_ = -M_PI,
            double max_ = M_PI,
            int direction_ = 1,
            double motor_zero_deg_ = 0.0,
            double model_zero_rad_ = 0.0,
            double motor_min_deg_ = -180.0,
            double motor_max_deg_ = 180.0)
        : a(a_),
          alpha(alpha_),
          d(d_),
          theta_offset(offset_),
          min(min_),
          max(max_),
          direction(direction_),
          motor_zero_deg(motor_zero_deg_),
          model_zero_rad(model_zero_rad_),
          motor_min_deg(motor_min_deg_),
          motor_max_deg(motor_max_deg_) {}
};

/**
 * @brief 单个手指的 DH 运动学模型
 *
 * 每根手指包含一组 DH 参数，以及相对于手掌的基座变换和指尖工具偏移。
 */
class Finger {
public:
    Finger() = default;

    /// 设置手指的基座在手掌坐标系下的变换（固定）
    void setBaseTransform(const Eigen::Matrix4d& T_base);

    /// 设置指尖工具偏移（从最后一个关节坐标系到指尖点的变换）
    void setToolTransform(const Eigen::Matrix4d& T_tool);

    /// 添加一个 DH 关节（从基座开始依次添加）
    void addJoint(const DHParam& param);

    /// 清除已有关节
    void clearJoints();

    /// 获取关节数量
    size_t numJoints() const { return dh_params_.size(); }

    /// 读取关节限位
    void getJointLimits(std::vector<double>& lower, std::vector<double>& upper) const;

    /**
     * @brief 正向运动学：计算指尖在手掌坐标系下的位姿
     * @param theta  关节角度向量（弧度），长度 = 关节数
     * @return 4x4 齐次变换矩阵
     */
    Eigen::Matrix4d forwardKinematics(const Eigen::VectorXd& theta) const;

    /**
     * @brief 正向运动学：仅返回指尖位置（前三维）
     */
    Eigen::Vector3d tipPosition(const Eigen::VectorXd& theta) const;

    /**
     * @brief 设置某个关节的电机映射参数
     *
     * @param joint_index      关节编号，从 0 开始
     * @param direction        电机方向，+1 同向，-1 反向
     * @param motor_zero_deg   电机零位，单位：度
     * @param model_zero_rad   模型零位，单位：弧度
     * @param motor_min_deg    电机命令下限，单位：度
     * @param motor_max_deg    电机命令上限，单位：度
     */
    
    void setJointMotorConfig(size_t joint_index,
                             int direction,
                             double motor_zero_deg,
                             double model_zero_rad,
                             double motor_min_deg,
                             double motor_max_deg);

    /**
     * @brief 把电机角度，单位：度，转换成模型角度，单位：弧度
     */
    Eigen::VectorXd motorDegToModelRad(const Eigen::VectorXd& motor_deg) const;

    /**
     * @brief 把模型角度，单位：弧度，转换成电机角度，单位：度
     */
    Eigen::VectorXd modelRadToMotorDeg(const Eigen::VectorXd& model_rad) const;

    /**
     * @brief 对模型角度做限位，单位：弧度
     */
    Eigen::VectorXd clampModelRad(const Eigen::VectorXd& model_rad) const;

    /**
     * @brief 对电机角度做限位，单位：度
     */
    Eigen::VectorXd clampMotorDeg(const Eigen::VectorXd& motor_deg) const;

    /**
     * @brief 输入电机角度，单位：度，直接计算正运动学
     */
    Eigen::Matrix4d forwardKinematicsFromMotorDeg(const Eigen::VectorXd& motor_deg) const;

private:
    std::vector<DHParam> dh_params_;   ///< DH 参数表
    Eigen::Matrix4d T_base_ = Eigen::Matrix4d::Identity();   ///< 手掌 -> 手指基座
    Eigen::Matrix4d T_tool_ = Eigen::Matrix4d::Identity();   ///< 最后一关节 -> 指尖
};

/**
 * @brief 整手模型，包含 5 根手指
 *
 * 手指索引：0-拇指，1-食指，2-中指，3-无名指，4-小指
 */
class HandModel {
public:
    HandModel();

    /// 初始化所有手指的 DH 参数和基座位置（默认结构）
    void initializeDefault();

    /// 获取手指的引用
    Finger& getFinger(int index);
    const Finger& getFinger(int index) const;

    /**
     * @brief 给定 20 个关节角度，计算所有指尖在手掌坐标系下的位置
     * @param all_angles  长度 20 的向量，按 [拇指0..3, 食指0..3, 中指0..3, 无名指0..3, 小指0..3] 排列
     * @param positions   输出 5 个指尖位置
     */
    void getAllTipPositions(const Eigen::VectorXd& all_angles,
                            std::array<Eigen::Vector3d, 5>& positions) const;

private:
    std::array<Finger, 5> fingers_;

    /// 为中三指设置相同的 DH 结构（食指、中指、无名指）
    void setMiddleThreeFinger(Finger& finger, double L1, double L2, double L3, double Ltip, double d1, double d2);

    /// 拇指 DH
    void setThumbFinger(Finger& finger, double L1, double L2, double L3, double Ltip, double d1, double d2);

    /// 小指 DH
    void setPinkyFinger(Finger& finger, double L1, double L2, double L3, double Ltip, double d1, double d2);
};

struct IKResult {
    bool success = false;        ///< 是否收敛到目标误差范围内
    int iterations = 0;          ///< 实际迭代次数
    double final_error = 0.0;    ///< 最终指尖位置误差
    Eigen::VectorXd q_solution;  ///< 求解得到的模型角，单位：弧度
};

class InverseKinematics{
    public:
    InverseKinematics();

    /**
     * @brief 设置最大迭代次数
     */
    void setMaxIterations(int max_iter);

    /**
     * @brief 设置收敛误差，单位和模型长度单位一致
     */
    void setTolerance(double tolerance);

    /**
     * @brief 设置阻尼系数
     *
     * 数值越大越稳定，但是收敛会慢。
     * 数值越小越灵敏，但是靠近奇异点时可能抖动。
     */
    void setDamping(double damping);

    /**
     * @brief 设置单次迭代最大角度变化，单位：弧度
     */
    void setMaxStepRad(double max_step_rad);

    /**
     * @brief 单根手指 IK
     *
     * @param finger      要求解的手指模型
     * @param target_pos  目标指尖位置，手掌全局坐标系下
     * @param q_init      初始关节角，单位：弧度
     * @return IKResult   求解结果
     */
    IKResult solveFingerPosition(const Finger& finger,
                                 const Eigen::Vector3d& target_pos,
                                 const Eigen::VectorXd& q_init) const;

    /**
     * @brief 从 HandModel 中指定一根手指做 IK
     *
     * @param hand          手模型
     * @param finger_index  手指编号：0 拇指，1 食指，2 中指，3 无名指，4 小指
     * @param target_pos    目标指尖位置，手掌全局坐标系下
     * @param q_init        初始关节角，单位：弧度
     * @return IKResult     求解结果
     */
    IKResult solveHandFingerPosition(const HandModel& hand,
                                     int finger_index,
                                     const Eigen::Vector3d& target_pos,
                                     const Eigen::VectorXd& q_init) const;


    private:
    int max_iter_;          ///< 最大迭代次数
    double tolerance_;      ///< 收敛误差
    double damping_;        ///< 阻尼系数 lambda
    double eps_;            ///< 数值雅可比微小扰动
    double step_scale_;     ///< 步长缩放
    double max_step_rad_;   ///< 单次最大角度更新量
};

#endif // HAND_MODEL_H