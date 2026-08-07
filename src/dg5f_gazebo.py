#!/usr/bin/env python3
"""Drive the Gazebo hands from MediaPipe targets or a built-in demo motion."""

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


def closed_pose(side):
    pose = [0.0] * JOINTS_PER_HAND
    thumb_sign = 1.0 if side == "right" else -1.0
    pose[2:4] = [thumb_sign * math.radians(40.0)] * 2
    for finger in range(1, 5):
        offset = finger * 4
        pose[offset + 2:offset + 4] = [math.radians(70.0)] * 2
    return pose


def make_trajectory(names, positions, trajectory_duration):
    """Build a trajectory with a zero stamp so Gazebo starts it immediately."""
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


class Dg5fGazebo(Node):
    def __init__(self):
        super().__init__("dg5f_gazebo")
        self.demo_motion = bool(
            self.declare_parameter("demo_motion", False).value
        )
        default_duration = 2.0 if self.demo_motion else 1.0
        self.trajectory_duration = float(
            self.declare_parameter(
                "trajectory_duration", default_duration
            ).value
        )
        if self.trajectory_duration <= 0.0:
            raise ValueError("trajectory_duration must be positive")

        trajectory_topic = self.declare_parameter(
            "trajectory_topic",
            "/joint_trajectory_controller/joint_trajectory",
        ).value
        self.names = joint_names("rj") + joint_names("lj")
        self.publisher = self.create_publisher(
            JointTrajectory, trajectory_topic, 10
        )

        if self.demo_motion:
            self.poses = [
                [0.0] * (JOINTS_PER_HAND * 2),
                closed_pose("right") + closed_pose("left"),
            ]
            self.pose_index = 0
            motion_period = float(
                self.declare_parameter("motion_period", 2.5).value
            )
            if motion_period <= 0.0:
                raise ValueError("motion_period must be positive")
            self.timer = self.create_timer(motion_period, self.publish_demo_pose)
            self.get_logger().info(
                f"Gazebo demo motion -> {trajectory_topic}"
            )
            return

        left_topic = self.declare_parameter(
            "left_target_topic", "/left_target_joint"
        ).value
        right_topic = self.declare_parameter(
            "right_target_topic", "/right_target_joint"
        ).value
        self.targets = {
            "left": [0.0] * JOINTS_PER_HAND,
            "right": [0.0] * JOINTS_PER_HAND,
        }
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
            f"Gazebo targets: {left_topic} + {right_topic} -> {trajectory_topic}"
        )

    def target_callback(self, hand, message):
        try:
            self.targets[hand] = validated_target(message.data)
        except ValueError as error:
            self.get_logger().warning(f"忽略无效的{hand}手目标: {error}")
            return
        self.publisher.publish(
            make_trajectory(
                self.names,
                self.targets["right"] + self.targets["left"],
                self.trajectory_duration,
            )
        )

    def publish_demo_pose(self):
        self.publisher.publish(
            make_trajectory(
                self.names,
                self.poses[self.pose_index],
                self.trajectory_duration,
            )
        )
        pose_name = "张开" if self.pose_index == 0 else "握合"
        self.get_logger().info(f"发送双手{pose_name}姿态")
        self.pose_index = (self.pose_index + 1) % len(self.poses)


def main(args=None):
    rclpy.init(args=args)
    node = Dg5fGazebo()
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
