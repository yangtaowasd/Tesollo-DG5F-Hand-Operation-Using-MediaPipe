#include <iostream>
#include <demo/hand_model.hpp>

int main() {
    HandModel hand;
    InverseKinematics ik;

    for (int finger_index = 0; finger_index < 5; ++finger_index) {
        const Finger& finger = hand.getFinger(finger_index);

        Eigen::VectorXd q_true(4);
        q_true << HandMath::deg2rad(0.0),
                HandMath::deg2rad(30.0),
                HandMath::deg2rad(20.0),
                HandMath::deg2rad(10.0);

        Eigen::Vector3d target = finger.tipPosition(q_true);

        Eigen::VectorXd q_init(4);
        q_init << HandMath::deg2rad(0.0),
                HandMath::deg2rad(5.0),
                HandMath::deg2rad(5.0),
                HandMath::deg2rad(5.0);

        IKResult result = ik.solveHandFingerPosition(
            hand,
            finger_index,
            target,
            q_init
        );

        Eigen::Vector3d check = finger.tipPosition(result.q_solution);
        double error = (target - check).norm();

        std::cout << "===== finger " << finger_index << " =====" << std::endl;
        std::cout << "success: " << result.success << std::endl;
        std::cout << "iterations: " << result.iterations << std::endl;
        std::cout << "error: " << error << std::endl;
        std::cout << "q_result deg: "
                << HandMath::rad2deg(result.q_solution[0]) << " "
                << HandMath::rad2deg(result.q_solution[1]) << " "
                << HandMath::rad2deg(result.q_solution[2]) << " "
                << HandMath::rad2deg(result.q_solution[3]) << std::endl;

        Eigen::VectorXd motor_deg = finger.modelRadToMotorDeg(result.q_solution);
        std::cout << "motor_deg: " << motor_deg.transpose() << std::endl;
    }

    return 0;
}