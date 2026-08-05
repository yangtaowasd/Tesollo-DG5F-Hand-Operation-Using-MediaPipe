#!/usr/bin/env python3
"""Combine left and right retargeting outputs for the Gazebo controller."""

import math

import rclpy
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


JOINTS_PER_HAND = 20


def joint_names(prefix):
    return [
        f"{prefix}_dg_{finger}_{joint}"
        for finger in range(1, 6)
        for joint in range(1, 5)
    ]


def validated_target(values):
    if len(values) != JOINTS_PER_HAND:
        raise ValueError(f"expected {JOINTS_PER_HAND} joints, got {len(values)}")
    target = [float(value) for value in values]
    if not all(math.isfinite(value) for value in target):
        raise ValueError("joint target contains a non-finite value")
    return target


def make_trajectory(names, positions, trajectory_duration):
    """Build a command that starts immediately in the controller's clock.

    A zero header stamp means "start now". Using this node's wall-clock stamp
    would schedule the command far in the future when Gazebo uses simulation
    time.
    """
    message = JointTrajectory()
    message.joint_names = list(names)

    point = JointTrajectoryPoint()
    point.positions = list(positions)
    duration_ns = round(trajectory_duration * 1_000_000_000)
    point.time_from_start = Duration(
        sec=duration_ns // 1_000_000_000,
        nanosec=duration_ns % 1_000_000_000,
    )
    message.points.append(point)
    return message


class Dg5fGazeboBridge(Node):
    def __init__(self):
        super().__init__("dg5f_gazebo_bridge")
        left_topic = self.declare_parameter(
            "left_target_topic", "/left_target_joint"
        ).value
        right_topic = self.declare_parameter(
            "right_target_topic", "/right_target_joint"
        ).value
        trajectory_topic = self.declare_parameter(
            "trajectory_topic",
            "/joint_trajectory_controller/joint_trajectory",
        ).value
        self.trajectory_duration = float(
            self.declare_parameter("trajectory_duration", 1.0).value
        )
        if self.trajectory_duration <= 0.0:
            raise ValueError("trajectory_duration must be positive")

        self.targets = {
            "left": [0.0] * JOINTS_PER_HAND,
            "right": [0.0] * JOINTS_PER_HAND,
        }
        self.names = joint_names("rj") + joint_names("lj")
        self.publisher = self.create_publisher(JointTrajectory, trajectory_topic, 10)
        self.left_subscription = self.create_subscription(
            Float32MultiArray,
            left_topic,
            lambda message: self.target_callback("left", message),
            10,
        )
        self.right_subscription = self.create_subscription(
            Float32MultiArray,
            right_topic,
            lambda message: self.target_callback("right", message),
            10,
        )
        self.get_logger().info(
            f"Gazebo bridge: {left_topic} + {right_topic} -> {trajectory_topic}"
        )

    def target_callback(self, hand, message):
        try:
            self.targets[hand] = validated_target(message.data)
        except ValueError as error:
            self.get_logger().warning(f"忽略无效的{hand}手目标: {error}")
            return
        self.publish_trajectory()

    def publish_trajectory(self):
        message = make_trajectory(
            self.names,
            self.targets["right"] + self.targets["left"],
            self.trajectory_duration,
        )
        self.publisher.publish(message)


def main(args=None):
    rclpy.init(args=args)
    node = Dg5fGazeboBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
