#include <demo/hand_model.hpp>
#include <eigen3/Eigen/Dense>
#include <array>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <algorithm>

using HandMath::deg2rad;
using HandMath::rad2deg;
using HandMath::clampDouble;

// ========================= Finger 实现 =========================

static Eigen::Matrix4d makeFingerBase(double x, double y, double z) {
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();

    // ============================================================
    // 目标：
    // DH 局部 x 轴 -> 手掌全局 z 轴，也就是手指伸直朝上
    // DH 局部 y 轴 -> 手掌全局 y 轴，也就是大拇指到小拇指方向
    // DH 局部 z 轴 -> 手掌全局 x 轴，也就是穿过掌心方向
    //
    // 这样：
    // a 沿局部 x 方向，就等价于沿手的 +z 方向伸出去
    // j1 的旋转轴局部 z，就等价于全局 x 轴，适合侧摆
    // ============================================================

    T.block<3, 3>(0, 0) <<
        0.0, 0.0, 1.0,
        0.0, 1.0, 0.0,
        1.0, 0.0, 0.0;

    T(0, 3) = x;
    T(1, 3) = y;
    T(2, 3) = z;

    return T;
}

void Finger::setBaseTransform(const Eigen::Matrix4d& T_base) {
    T_base_ = T_base;
}

void Finger::setToolTransform(const Eigen::Matrix4d& T_tool) {
    T_tool_ = T_tool;
}

void Finger::addJoint(const DHParam& param) {
    dh_params_.push_back(param);
}

void Finger::clearJoints() {
    dh_params_.clear();
}

void Finger::getJointLimits(std::vector<double>& lower, std::vector<double>& upper) const {
    lower.resize(dh_params_.size());
    upper.resize(dh_params_.size());
    for (size_t i = 0; i < dh_params_.size(); ++i) {
        lower[i] = dh_params_[i].min;
        upper[i] = dh_params_[i].max;
    }
}

void Finger::setJointMotorConfig(size_t joint_index,
                                 int direction,
                                 double motor_zero_deg,
                                 double model_zero_rad,
                                 double motor_min_deg,
                                 double motor_max_deg) {
    if (joint_index >= dh_params_.size()) {
        throw std::runtime_error("Finger::setJointMotorConfig: joint index out of range");
    }

    if (direction != 1 && direction != -1) {
        throw std::runtime_error("Finger::setJointMotorConfig: direction must be +1 or -1");
    }

    dh_params_[joint_index].direction = direction;
    dh_params_[joint_index].motor_zero_deg = motor_zero_deg;
    dh_params_[joint_index].model_zero_rad = model_zero_rad;
    dh_params_[joint_index].motor_min_deg = motor_min_deg;
    dh_params_[joint_index].motor_max_deg = motor_max_deg;
}

Eigen::VectorXd Finger::motorDegToModelRad(const Eigen::VectorXd& motor_deg) const {
    if (motor_deg.size() != static_cast<Eigen::Index>(dh_params_.size())) {
        throw std::runtime_error("Finger::motorDegToModelRad: wrong number of joints");
    }

    Eigen::VectorXd model_rad(motor_deg.size());

    for (size_t i = 0; i < dh_params_.size(); ++i) {
        const DHParam& p = dh_params_[i];

        double motor_clamped_deg =
            clampDouble(motor_deg[i], p.motor_min_deg, p.motor_max_deg);

        double delta_motor_deg = motor_clamped_deg - p.motor_zero_deg;

        double model_deg =
            rad2deg(p.model_zero_rad) + p.direction * delta_motor_deg;

        model_rad[i] = deg2rad(model_deg);

        // 再做一次模型角限位，防止电机角虽然没超限，但模型角超出运动学范围
        model_rad[i] = clampDouble(model_rad[i], p.min, p.max);
    }

    return model_rad;
}

Eigen::VectorXd Finger::modelRadToMotorDeg(const Eigen::VectorXd& model_rad) const {
    if (model_rad.size() != static_cast<Eigen::Index>(dh_params_.size())) {
        throw std::runtime_error("Finger::modelRadToMotorDeg: wrong number of joints");
    }

    Eigen::VectorXd motor_deg(model_rad.size());

    for (size_t i = 0; i < dh_params_.size(); ++i) {
        const DHParam& p = dh_params_[i];

        double model_clamped_rad =
            clampDouble(model_rad[i], p.min, p.max);

        double delta_model_deg =
            rad2deg(model_clamped_rad - p.model_zero_rad);

        double motor =
            p.motor_zero_deg + p.direction * delta_model_deg;

        motor_deg[i] =
            clampDouble(motor, p.motor_min_deg, p.motor_max_deg);
    }

    return motor_deg;
}

Eigen::VectorXd Finger::clampModelRad(const Eigen::VectorXd& model_rad) const {
    if (model_rad.size() != static_cast<Eigen::Index>(dh_params_.size())) {
        throw std::runtime_error("Finger::clampModelRad: wrong number of joints");
    }

    Eigen::VectorXd result(model_rad.size());

    for (size_t i = 0; i < dh_params_.size(); ++i) {
        result[i] = clampDouble(model_rad[i], dh_params_[i].min, dh_params_[i].max);
    }

    return result;
}

Eigen::VectorXd Finger::clampMotorDeg(const Eigen::VectorXd& motor_deg) const {
    if (motor_deg.size() != static_cast<Eigen::Index>(dh_params_.size())) {
        throw std::runtime_error("Finger::clampMotorDeg: wrong number of joints");
    }

    Eigen::VectorXd result(motor_deg.size());

    for (size_t i = 0; i < dh_params_.size(); ++i) {
        result[i] = clampDouble(motor_deg[i],
                                dh_params_[i].motor_min_deg,
                                dh_params_[i].motor_max_deg);
    }

    return result;
}

Eigen::Matrix4d Finger::forwardKinematicsFromMotorDeg(const Eigen::VectorXd& motor_deg) const {
    Eigen::VectorXd model_rad = motorDegToModelRad(motor_deg);
    return forwardKinematics(model_rad);
}

Eigen::Matrix4d Finger::forwardKinematics(const Eigen::VectorXd& theta) const {
    if (theta.size() != static_cast<Eigen::Index>(dh_params_.size()))
        throw std::runtime_error("Finger::forwardKinematics: wrong number of joints");

    Eigen::Matrix4d T = T_base_;   // 从手掌坐标系开始

    for (size_t i = 0; i < dh_params_.size(); ++i) {
        double joint_angle = clampDouble(theta[i], dh_params_[i].min, dh_params_[i].max);
        double th = joint_angle + dh_params_[i].theta_offset;
        double d  = dh_params_[i].d;
        double a  = dh_params_[i].a;
        double alpha = dh_params_[i].alpha;

        // 标准 DH 变换矩阵（先绕 z 转 th，平移 d，再平移 a，绕 x 转 alpha）
        Eigen::Matrix4d M;
        M << cos(th), -sin(th)*cos(alpha),  sin(th)*sin(alpha), a*cos(th),
             sin(th),  cos(th)*cos(alpha), -cos(th)*sin(alpha), a*sin(th),
             0,        sin(alpha),          cos(alpha),         d,
             0,        0,                   0,                 1;

        T = T * M;
    }

    T = T * T_tool_;   // 加上指尖偏移
    return T;
}

Eigen::Vector3d Finger::tipPosition(const Eigen::VectorXd& theta) const {
    return forwardKinematics(theta).block<3,1>(0,3);
}

// ========================= HandModel 实现 =========================

HandModel::HandModel() {
    initializeDefault();
}

void HandModel::initializeDefault() {
    // ---------- 拇指 (0) ----------
    setThumbFinger(fingers_[0], 0.45, 0.35, 0.25, 0.15, 0.0, 0.0);
    // 拇指基座：在手掌左侧（假设手背向上，手掌平放，x前，y上，z右；拇指在负z区域）
    Eigen::Matrix4d T_thumb = makeFingerBase(
        0.0,     // x：穿过掌心方向的位置
       -0.08,    // y：拇指侧
        0.0      // z：根部高度
    ); // 向左偏移
    fingers_[0].setBaseTransform(T_thumb);

    // ---------- 食指 (1) ----------
    setMiddleThreeFinger(fingers_[1], 0.45, 0.35, 0.25, 0.15, 0.0, 0.0); // 指节长度（可调）
    Eigen::Matrix4d T_index= makeFingerBase(
        0.0,     // x：穿过掌心方向的位置
       -0.08,    // y：拇指侧
        0.0      // z：根部高度
    ); // 食指在拇指侧稍偏
    fingers_[1].setBaseTransform(T_index);

    // ---------- 中指 (2) ----------
    setMiddleThreeFinger(fingers_[2], 0.50, 0.40, 0.28, 0.16, 0.0, 0.0);
    Eigen::Matrix4d T_middle = makeFingerBase(
        0.0,     // x：穿过掌心方向的位置
       -0.08,    // y：拇指侧
        0.0      // z：根部高度
    );
    fingers_[2].setBaseTransform(T_middle);

    // ---------- 无名指 (3) ----------
    setMiddleThreeFinger(fingers_[3], 0.47, 0.37, 0.26, 0.15, 0.0, 0.0);
    Eigen::Matrix4d T_ring = makeFingerBase(
        0.0,     // x：穿过掌心方向的位置
       -0.08,    // y：拇指侧
        0.0      // z：根部高度
    );
    fingers_[3].setBaseTransform(T_ring);

    // ---------- 小指 (4) ----------
    setPinkyFinger(fingers_[4], 0.45, 0.35, 0.25, 0.15, 0.0, 0.0);
    Eigen::Matrix4d T_pinky = makeFingerBase(
        0.0,     // x：穿过掌心方向的位置
       -0.08,    // y：拇指侧
        0.0      // z：根部高度
    );
    fingers_[4].setBaseTransform(T_pinky);
}

Finger& HandModel::getFinger(int index) {
    return fingers_.at(index);
}

const Finger& HandModel::getFinger(int index) const {
    return fingers_.at(index);
}

void HandModel::getAllTipPositions(const Eigen::VectorXd& all_angles,
                                   std::array<Eigen::Vector3d, 5>& positions) const {
    if (all_angles.size() != 20)
        throw std::runtime_error("getAllTipPositions: need exactly 20 joint angles");

    for (int f = 0; f < 5; ++f) {
        Eigen::VectorXd theta(4);
        for (int j = 0; j < 4; ++j) {
            theta[j] = all_angles[f*4 + j];
        }
        positions[f] = fingers_[f].tipPosition(theta);
    }
}

void HandModel::setMiddleThreeFinger(Finger& finger, double L1, double L2, double L3, double Ltip, double d1, double d2) {
    finger.clearJoints();

    DHParam j1(0.0, M_PI_2, 0.0, 0.0, deg2rad(-15.0), deg2rad(20.0), 1, 0.0, 0.0, -15.0, 20.0);
    finger.addJoint(j1);
    DHParam j2(L1, 0.0, d1, 0.0, deg2rad(0.0), deg2rad(110.0), 1, 0.0, 0.0, 0.0, 110.0);
    finger.addJoint(j2);
    DHParam j3(L2, 0.0, d2, 0.0, deg2rad(-90.0), deg2rad(90.0), 1, 0.0, 0.0, -90.0, 90.0);
    finger.addJoint(j3);
    DHParam j4(L3, 0.0, 0.0, 0.0, deg2rad(-90.0), deg2rad(90.0), 1, 0.0, 0.0, -90.0, 90.0);
    finger.addJoint(j4);

    // 指尖工具偏移（沿关节4坐标系的 x 轴）
    Eigen::Matrix4d T_tool = Eigen::Matrix4d::Identity();
    T_tool(0,3) = Ltip;
    finger.setToolTransform(T_tool);
}

void HandModel::setThumbFinger(Finger& finger, double L1, double L2, double L3, double Ltip, double d1, double d2) {
    finger.clearJoints();

    DHParam j1(0.0, M_PI_2, 0.0, 0.0, deg2rad(-22.0), deg2rad(77.0), 1, 0.0, 0.0, -22.0, 77.0);
    finger.addJoint(j1);
    DHParam j2(L1, M_PI_2, d1, 0.0, deg2rad(0.0), deg2rad(155.0), 1, 0.0, 0.0, 0.0, 155.0);
    finger.addJoint(j2);
    DHParam j3(L2, 0.0, d2, 0.0, deg2rad(-90.0), deg2rad(90.0), 1, 0.0, 0.0, -90.0, 90.0);
    finger.addJoint(j3);
    DHParam j4(L3, 0.0, 0.0, 0.0, deg2rad(-90.0), deg2rad(90.0), 1, 0.0, 0.0, -90.0, 90.0);
    finger.addJoint(j4);

    Eigen::Matrix4d T_tool = Eigen::Matrix4d::Identity();
    T_tool(0,3) = Ltip;
    finger.setToolTransform(T_tool);
}

void HandModel::setPinkyFinger(Finger& finger, double L1, double L2, double L3, double Ltip, double d1, double d2) {
    finger.clearJoints();

    DHParam j1(0.0, M_PI_2, 0.0, 0.0, deg2rad(0.0), deg2rad(60.0), 1, 0.0, 0.0, 0.0, 60.0);
    finger.addJoint(j1);
    DHParam j2(L1, M_PI_2, d1, 0.0, deg2rad(-15.0), deg2rad(90.0), 1, 0.0, 0.0, -15.0, 90.0);
    finger.addJoint(j2);
    DHParam j3(L2, 0.0, d2, 0.0, deg2rad(-90.0), deg2rad(90.0), 1, 0.0, 0.0, -90.0, 90.0);
    finger.addJoint(j3);
    DHParam j4(L3, 0.0, 0.0, 0.0, deg2rad(-90.0), deg2rad(90.0), 1, 0.0, 0.0, -90.0, 90.0);
    finger.addJoint(j4);

    // 指尖工具偏移（沿关节4坐标系的 x 轴）
    Eigen::Matrix4d T_tool = Eigen::Matrix4d::Identity();
    T_tool(0,3) = Ltip;
    finger.setToolTransform(T_tool);
}


// ========================= IKSolver 实现 =========================

InverseKinematics::InverseKinematics()
    : max_iter_(100),
      tolerance_(1e-4),
      damping_(1e-2),
      eps_(1e-5),
      step_scale_(0.6),
      max_step_rad_(deg2rad(5.0)) {
}

void InverseKinematics::setMaxIterations(int max_iter) {
    if (max_iter <= 0) {
        throw std::runtime_error("IKSolver::setMaxIterations: max_iter must be positive");
    }

    max_iter_ = max_iter;
}

void InverseKinematics::setTolerance(double tolerance) {
    if (tolerance <= 0.0) {
        throw std::runtime_error("IKSolver::setTolerance: tolerance must be positive");
    }

    tolerance_ = tolerance;
}

void InverseKinematics::setDamping(double damping) {
    if (damping <= 0.0) {
        throw std::runtime_error("IKSolver::setDamping: damping must be positive");
    }

    damping_ = damping;
}

void InverseKinematics::setMaxStepRad(double max_step_rad) {
    if (max_step_rad <= 0.0) {
        throw std::runtime_error("IKSolver::setMaxStepRad: max_step_rad must be positive");
    }

    max_step_rad_ = max_step_rad;
}

IKResult InverseKinematics::solveFingerPosition(const Finger& finger,
                                       const Eigen::Vector3d& target_pos,
                                       const Eigen::VectorXd& q_init) const {
    IKResult result;

    const int n = static_cast<int>(q_init.size());

    if (n <= 0) {
        throw std::runtime_error("IKSolver::solveFingerPosition: q_init is empty");
    }

    // 当前迭代角度，单位：弧度
    Eigen::VectorXd q = finger.clampModelRad(q_init);

    result.q_solution = q;
    result.success = false;
    result.iterations = 0;
    result.final_error = 0.0;

    for (int iter = 0; iter < max_iter_; ++iter) {
        // 当前指尖位置
        Eigen::Vector3d current_pos = finger.tipPosition(q);

        // 位置误差
        Eigen::Vector3d error = target_pos - current_pos;
        double error_norm = error.norm();

        result.iterations = iter + 1;
        result.final_error = error_norm;
        result.q_solution = q;

        // 收敛判断
        if (error_norm < tolerance_) {
            result.success = true;
            result.q_solution = finger.clampModelRad(q);
            return result;
        }

        // ========================================================
        // 数值雅可比 J
        //
        // J 的大小是 3 x n：
        // 行：x, y, z 方向的位置变化
        // 列：每一个关节角变化对指尖位置的影响
        // ========================================================
        Eigen::MatrixXd J(3, n);

        for (int i = 0; i < n; ++i) {
            Eigen::VectorXd q_plus = q;
            Eigen::VectorXd q_minus = q;

            q_plus[i] += eps_;
            q_minus[i] -= eps_;

            q_plus = finger.clampModelRad(q_plus);
            q_minus = finger.clampModelRad(q_minus);

            Eigen::Vector3d p_plus = finger.tipPosition(q_plus);
            Eigen::Vector3d p_minus = finger.tipPosition(q_minus);

            J.col(i) = (p_plus - p_minus) / (2.0 * eps_);
        }

        // ========================================================
        // 阻尼最小二乘 DLS
        //
        // dq = J^T * (J * J^T + lambda^2 * I)^-1 * error
        //
        // 这个形式适合 3D 位置 IK。
        // 比普通伪逆稳定，不容易在奇异位姿附近炸掉。
        // ========================================================
        Eigen::Matrix3d A =
            J * J.transpose()
            + damping_ * damping_ * Eigen::Matrix3d::Identity();

        Eigen::Vector3d y = A.ldlt().solve(error);
        Eigen::VectorXd dq = J.transpose() * y;

        // 限制单次角度更新量，避免一步跳太大
        for (int i = 0; i < dq.size(); ++i) {
            dq[i] = clampDouble(dq[i], -max_step_rad_, max_step_rad_);
        }

        // 更新角度
        q = q + step_scale_ * dq;

        // 每一步都做模型角限位
        q = finger.clampModelRad(q);
    }

    // 没有完全收敛，也返回最后一次结果
    result.success = false;
    result.q_solution = finger.clampModelRad(q);
    result.final_error = (target_pos - finger.tipPosition(result.q_solution)).norm();

    return result;
}

IKResult InverseKinematics::solveHandFingerPosition(const HandModel& hand,
                                           int finger_index,
                                           const Eigen::Vector3d& target_pos,
                                           const Eigen::VectorXd& q_init) const {
    if (finger_index < 0 || finger_index >= 5) {
        throw std::runtime_error("IKSolver::solveHandFingerPosition: finger_index out of range");
    }

    const Finger& finger = hand.getFinger(finger_index);

    return solveFingerPosition(finger, target_pos, q_init);
}