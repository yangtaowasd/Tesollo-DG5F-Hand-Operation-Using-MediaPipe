#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray


class TargetJointTest(Node):
    def __init__(self):
        super().__init__("target_joint_test")

        self.pub = self.create_publisher(
            Float32MultiArray,
            "/target_joint",
            10
        )

        self.hz = 30.0
        self.period = 1.0 / self.hz

        self.state = False
        self.count = 0

        self.timer = self.create_timer(
            self.period,
            self.timer_callback
        )

        self.get_logger().info("target_joint test started")
        self.get_logger().info("publish /target_joint at 30Hz")
        self.get_logger().info("toggle target every 2 seconds")

    def timer_callback(self):
        self.count += 1

        # 30Hz * 2秒 = 60帧
        if self.count % 30== 0:
            self.state = not self.state

        msg = Float32MultiArray()

        if self.state:
            # 目标：全部弯曲到 0.5 rad
            msg.data = [0.5] * 20
        else:
            # 目标：全部回到 0.0 rad
            msg.data = [0.0] * 20

        self.pub.publish(msg)

        # 每30帧打印一次，不要每帧打印
        if self.count % 10 == 0:
            self.get_logger().info(
                f"publish target first={msg.data[0]:.3f}"
            )


def main(args=None):
    rclpy.init(args=args)

    node = TargetJointTest()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()

    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()