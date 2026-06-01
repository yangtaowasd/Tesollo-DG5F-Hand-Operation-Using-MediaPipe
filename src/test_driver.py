#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

class SlowTest(Node):
    def __init__(self):
        super().__init__('slow_test')
        self.pub = self.create_publisher(Float32MultiArray, '/target_joint', 1)

        self.q = [0.0] * 20

        self.joint_index = 0    # 食指第一个电机：1*4+0=4
        self.min_rad = 0.0
        self.max_rad = 1.0
        self.step_rad = 0.1 # 每次只变 0.01 rad

        self.cur = self.min_rad
        self.dir = 1.0

        self.timer = self.create_timer(0.01, self.timer_cb)  # 20ms 一次

    def timer_cb(self):
        self.cur += self.dir * self.step_rad

        if self.cur >= self.max_rad:
            self.cur = self.max_rad
            self.dir = -1.0

        if self.cur <= self.min_rad:
            self.cur = self.min_rad
            self.dir = 1.0

        self.q = [0.0] * 20
        self.q[self.joint_index] = self.cur

        msg = Float32MultiArray()
        msg.data = self.q
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = SlowTest()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()