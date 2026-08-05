#!/usr/bin/env python3
"""Send a small, symmetric open/close demonstration to both DG5F hands."""

import math

import rclpy
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


def joint_names(prefix):
    return [f"{prefix}_dg_{finger}_{joint}" for finger in range(1, 6) for joint in range(1, 5)]


def closed_pose(side):
    pose = [0.0] * 20
    thumb_sign = 1.0 if side == "right" else -1.0
    pose[2:4] = [thumb_sign * math.radians(40.0)] * 2
    for finger in range(1, 5):
        offset = finger * 4
        pose[offset + 2:offset + 4] = [math.radians(70.0)] * 2
    return pose


class Dg5fGazeboDemo(Node):
    def __init__(self):
        super().__init__("dg5f_gazebo_demo")
        self.publisher = self.create_publisher(
            JointTrajectory,
            "/joint_trajectory_controller/joint_trajectory",
            10,
        )
        self.names = joint_names("rj") + joint_names("lj")
        self.poses = [[0.0] * 40, closed_pose("right") + closed_pose("left")]
        self.pose_index = 0
        self.timer = self.create_timer(2.5, self.publish_pose)

    def publish_pose(self):
        message = JointTrajectory()
        message.joint_names = self.names
        point = JointTrajectoryPoint()
        point.positions = self.poses[self.pose_index]
        point.time_from_start = Duration(sec=2)
        message.points.append(point)
        self.publisher.publish(message)
        pose_name = "张开" if self.pose_index == 0 else "握合"
        self.get_logger().info(f"发送双手{pose_name}姿态")
        self.pose_index = (self.pose_index + 1) % len(self.poses)


def main(args=None):
    rclpy.init(args=args)
    node = Dg5fGazeboDemo()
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
