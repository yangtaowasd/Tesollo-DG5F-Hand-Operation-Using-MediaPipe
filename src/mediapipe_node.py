#!/usr/bin/env python3
import cv2
import mediapipe as mp
import rclpy

from rclpy.node import Node
from std_msgs.msg import Float32MultiArray


class SimpleMediaPipeNode(Node):
    def __init__(self):
        super().__init__('mediapipe_node')

        self.pub = self.create_publisher(
            Float32MultiArray,
            '/hand_landmarks',
            10
        )

        self.cap = cv2.VideoCapture(0)

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.timer = self.create_timer(0.1, self.timer_callback)

    def timer_callback(self):
        ret, frame = self.cap.read()
        if not ret:
            return

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        result = self.hands.process(rgb)

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]

            msg = Float32MultiArray()

            data = []
            for lm in hand.landmark:
                data.append(float(lm.x))
                data.append(float(lm.y))
                data.append(float(lm.z))

            msg.data = data
            self.pub.publish(msg)

            self.get_logger().info(
                f'publish landmarks: {len(msg.data)} values'
            )

        cv2.imshow('mediapipe', frame)
        cv2.waitKey(1)

    def destroy_node(self):
        self.cap.release()
        cv2.destroyAllWindows()
        super().destroy_node()



def main(args=None):
    rclpy.init(args=args)

    node = SimpleMediaPipeNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()