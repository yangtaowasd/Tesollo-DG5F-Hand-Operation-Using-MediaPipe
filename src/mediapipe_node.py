#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
mediapipe_node.py

这个 node 的作用：

1. 直接打开 OpenCV 摄像头，或订阅相机图像：
     /dev/video0
     /camera/image_raw

2. 使用 MediaPipe HandLandmarker
   并且运行模式是 LIVE_STREAM

3. 输出 MediaPipe 关键点：
     /hand_world_landmarks
     /hand_image_landmarks
     /hand_landmarks

   数据格式：
     [x0, y0, z0,
      x1, y1, z1,
      ...
      x20, y20, z20]

4. 使用 MediaPipe 自带 drawing_utils.draw_landmarks()
   画出手部关键点、骨架和掌心坐标系，然后发布：
     /mediapipe/debug_image
"""

import os
import threading
from collections import OrderedDict

import cv2
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, MultiArrayDimension
from cv_bridge import CvBridge
from ament_index_python.packages import get_package_share_directory

from hand_tracking_filters import (
    AdaptiveLandmarkSmoother,
    landmarks_to_numpy,
    select_left_and_right_hands,
)
from hand_tracking_visualizer import HandTrackingVisualizer


PARAMETER_DEFAULTS = {
    'use_camera_topic': False,
    'camera_id': 0,
    'camera_width': 640,
    'camera_height': 480,
    'camera_fps': 30.0,
    'image_topic': '/camera/image_raw',
    'world_landmark_topic': '/hand_world_landmarks',
    'image_landmark_topic': '/hand_image_landmarks',
    'left_world_landmark_topic': '/left_hand_world_landmarks',
    'left_image_landmark_topic': '/left_hand_image_landmarks',
    'right_world_landmark_topic': '/right_hand_world_landmarks',
    'right_image_landmark_topic': '/right_hand_image_landmarks',
    'landmark_topic': '/hand_landmarks',
    'debug_image_topic': '/mediapipe/debug_image',
    'show_gui': True,
    'num_hands': 2,
    'min_hand_detection_confidence': 0.5,
    'min_hand_presence_confidence': 0.5,
    'min_tracking_confidence': 0.5,
    'enable_landmark_smoothing': True,
    'landmark_smoothing_alpha': 0.45,
    'fast_motion_threshold': 0.12,
    'smoothing_reset_missed_frames': 5,
    'occlusion_threshold': 0.45,
    'occlusion_distance_ratio': 0.08,
    'max_finger_jump_ratio': 0.16,
    'max_bone_length_change': 0.35,
    'maximum_occlusion_frames': 8,
    'draw_palm_coordinate_system': True,
    'palm_axis_scale': 0.65,
}


def parameter_to_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ('1', 'true', 'yes', 'on')
    return bool(value)


class MediaPipeNode(Node):
    def __init__(self):
        super().__init__('mediapipe_node')
        self.shutting_down = threading.Event()

        default_model_path = os.path.join(
            get_package_share_directory('demo'),
            'models',
            'hand_landmarker.task'
        )
        for name, default in PARAMETER_DEFAULTS.items():
            self.declare_parameter(name, default)
        self.declare_parameter('model_path', default_model_path)

        self.use_camera_topic = parameter_to_bool(self.parameter('use_camera_topic'))
        self.camera_id = int(self.parameter('camera_id'))
        self.camera_width = int(self.parameter('camera_width'))
        self.camera_height = int(self.parameter('camera_height'))
        self.camera_fps = float(self.parameter('camera_fps'))
        self.image_topic = self.parameter('image_topic')
        self.world_landmark_topic = self.parameter('world_landmark_topic')
        self.image_landmark_topic = self.parameter('image_landmark_topic')
        self.hand_topics = {
            'Left': (
                self.parameter('left_world_landmark_topic'),
                self.parameter('left_image_landmark_topic')
            ),
            'Right': (
                self.parameter('right_world_landmark_topic'),
                self.parameter('right_image_landmark_topic')
            )
        }
        self.landmark_topic = self.parameter('landmark_topic')
        self.debug_image_topic = self.parameter('debug_image_topic')
        self.show_gui = parameter_to_bool(self.parameter('show_gui'))
        self.model_path = self.parameter('model_path')

        self.num_hands = int(self.parameter('num_hands'))
        self.min_hand_detection_confidence = float(
            self.parameter('min_hand_detection_confidence')
        )
        self.min_hand_presence_confidence = float(
            self.parameter('min_hand_presence_confidence')
        )
        self.min_tracking_confidence = float(
            self.parameter('min_tracking_confidence')
        )
        self.enable_landmark_smoothing = parameter_to_bool(
            self.parameter('enable_landmark_smoothing')
        )
        self.draw_palm_coordinate_system = parameter_to_bool(
            self.parameter('draw_palm_coordinate_system')
        )
        self.visualizer = HandTrackingVisualizer(
            self.draw_palm_coordinate_system,
            self.parameter('palm_axis_scale')
        )
        self.landmark_smoother = AdaptiveLandmarkSmoother(
            self.parameter('landmark_smoothing_alpha'),
            self.parameter('fast_motion_threshold'),
            self.parameter('smoothing_reset_missed_frames'),
            self.parameter('occlusion_threshold'),
            self.parameter('occlusion_distance_ratio'),
            self.parameter('max_finger_jump_ratio'),
            self.parameter('max_bone_length_change'),
            self.parameter('maximum_occlusion_frames')
        )

        if not self.model_path:
            raise RuntimeError('model_path 为空，请在 launch 文件里指定 hand_landmarker.task')

        if not os.path.exists(self.model_path):
            raise RuntimeError(f'MediaPipe 模型文件不存在: {self.model_path}')

        self.bridge = CvBridge()
        self.gui_window_name = 'MediaPipe Hand'
        self.gui_available = self.show_gui and bool(os.environ.get('DISPLAY'))
        self.gui_error_reported = False

        if self.show_gui and not self.gui_available:
            self.get_logger().warn(
                'show_gui=true, but DISPLAY is not set. OpenCV window is disabled.'
            )

        # ============================================================
        # QoS
        # 相机图像一般是 BEST_EFFORT，否则可能订阅不到
        # ============================================================
        image_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5
        )

        # ============================================================
        # Publisher
        # ============================================================
        self.world_pub = self.create_publisher(
            Float32MultiArray,
            self.world_landmark_topic,
            10
        )

        self.image_landmark_pub = self.create_publisher(
            Float32MultiArray,
            self.image_landmark_topic,
            10
        )

        self.hand_publishers = {
            name: tuple(
                self.create_publisher(Float32MultiArray, topic, 10)
                for topic in topics
            )
            for name, topics in self.hand_topics.items()
        }

        self.compat_landmark_pub = self.create_publisher(
            Float32MultiArray,
            self.landmark_topic,
            10
        )

        self.debug_image_pub = self.create_publisher(
            Image,
            self.debug_image_topic,
            10
        )

        self.received_image_count = 0
        self.no_image_warned = False
        self.image_sub = None
        self.image_status_timer = None
        self.cap = None
        self.capture_timer = None

        # ============================================================
        # Image input
        # ============================================================
        if self.use_camera_topic:
            self.image_sub = self.create_subscription(
                Image,
                self.image_topic,
                self.image_callback,
                image_qos
            )
            self.image_status_timer = self.create_timer(
                3.0,
                self.check_image_input
            )
        else:
            self.start_camera_capture()

        # ============================================================
        # MediaPipe HandLandmarker, LIVE_STREAM 模式
        # ============================================================
        BaseOptions = python.BaseOptions
        HandLandmarker = vision.HandLandmarker
        HandLandmarkerOptions = vision.HandLandmarkerOptions
        VisionRunningMode = vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=self.model_path
            ),

            # 关键：使用 LIVE_STREAM
            running_mode=VisionRunningMode.LIVE_STREAM,

            num_hands=self.num_hands,
            min_hand_detection_confidence=self.min_hand_detection_confidence,
            min_hand_presence_confidence=self.min_hand_presence_confidence,
            min_tracking_confidence=self.min_tracking_confidence,

            # LIVE_STREAM 的结果从这个 callback 回来
            result_callback=self.mediapipe_result_callback
        )

        self.landmarker = HandLandmarker.create_from_options(options)

        # MediaPipe LIVE_STREAM 要求 timestamp_ms 单调递增
        self.last_timestamp_ms = -1

        # 保存图像 header，等 MediaPipe callback 回来后给 debug image 用
        self.header_lock = threading.Lock()
        self.header_buffer = OrderedDict()
        self.header_buffer_max_size = 30
        self.gui_frame_lock = threading.Lock()
        self.latest_gui_frame = None
        self.gui_timer = None

        if self.gui_available:
            self.gui_timer = self.create_timer(1.0 / 30.0, self.update_gui)

        self.get_logger().info('============================================')
        self.get_logger().info('mediapipe_node started')
        self.get_logger().info(f'image_topic          : {self.image_topic}')
        self.get_logger().info(f'world_landmark_topic : {self.world_landmark_topic}')
        self.get_logger().info(f'image_landmark_topic : {self.image_landmark_topic}')
        for name, topics in self.hand_topics.items():
            self.get_logger().info(
                f'{name.lower()} hand topics     : {topics[0]}, {topics[1]}'
            )
        self.get_logger().info(f'landmark_topic       : {self.landmark_topic}')
        self.get_logger().info(f'debug_image_topic    : {self.debug_image_topic}')
        self.get_logger().info(f'use_camera_topic     : {self.use_camera_topic}')
        if self.use_camera_topic:
            self.get_logger().info(f'image_topic          : {self.image_topic}')
        else:
            self.get_logger().info(f'camera_id            : {self.camera_id}')
        self.get_logger().info(f'model_path           : {self.model_path}')
        self.get_logger().info(f'num_hands            : {self.num_hands}')
        self.get_logger().info(
            f'landmark_smoothing   : {self.enable_landmark_smoothing}'
        )
        self.get_logger().info(
            f'draw_palm_axes       : {self.draw_palm_coordinate_system}'
        )
        self.get_logger().info(f'show_gui             : {self.show_gui}')
        self.get_logger().info('MediaPipe mode       : LIVE_STREAM')
        self.get_logger().info('============================================')

    def parameter(self, name):
        return self.get_parameter(name).value

    def image_callback(self, msg: Image):
        """
        相机图像回调。

        这里不直接拿结果。
        LIVE_STREAM 模式下，调用 detect_async() 后，
        结果会从 mediapipe_result_callback() 回来。
        """

        if self.shutting_down.is_set() or not rclpy.ok():
            return

        try:
            self.received_image_count += 1

            # ROS Image -> OpenCV BGR
            bgr_image = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )
            self.process_bgr_image(bgr_image, msg.header)

        except Exception as e:
            if not self.shutting_down.is_set() and rclpy.ok():
                self.get_logger().error(f'image_callback error: {e}')

    def start_camera_capture(self):
        self.cap = cv2.VideoCapture(self.camera_id)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera_height)
        self.cap.set(cv2.CAP_PROP_FPS, self.camera_fps)

        if not self.cap.isOpened():
            raise RuntimeError(f'Cannot open camera_id={self.camera_id}')

        interval = 1.0 / max(self.camera_fps, 1.0)
        self.capture_timer = self.create_timer(interval, self.capture_camera_frame)
        self.get_logger().info(
            f'OpenCV camera started: camera_id={self.camera_id}, '
            f'{self.camera_width}x{self.camera_height}@{self.camera_fps:g}'
        )

    def capture_camera_frame(self):
        if self.shutting_down.is_set() or not rclpy.ok():
            return

        try:
            ok, bgr_image = self.cap.read()
            if not ok or bgr_image is None:
                if not self.no_image_warned:
                    self.get_logger().warn(
                        f'Camera {self.camera_id} opened, but no frame was read yet.'
                    )
                    self.no_image_warned = True
                return

            self.received_image_count += 1
            self.process_bgr_image(bgr_image, None)

        except Exception as e:
            if not self.shutting_down.is_set() and rclpy.ok():
                self.get_logger().error(f'capture_camera_frame error: {e}')

    def process_bgr_image(self, bgr_image, header):
        if self.shutting_down.is_set() or not rclpy.ok():
            return

        try:
            # OpenCV BGR -> MediaPipe RGB
            rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
            rgb_image = np.ascontiguousarray(rgb_image)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_image
            )

            timestamp_ms = 0
            if header is not None:
                timestamp_ms = int(
                    header.stamp.sec * 1000 +
                    header.stamp.nanosec / 1_000_000
                )

            # 如果相机 stamp 为空，或者是 OpenCV 直连摄像头，就用当前 ROS 时间
            if timestamp_ms <= 0:
                timestamp_ms = int(
                    self.get_clock().now().nanoseconds / 1_000_000
                )

            # MediaPipe 要求 timestamp_ms 严格递增
            if timestamp_ms <= self.last_timestamp_ms:
                timestamp_ms = self.last_timestamp_ms + 1

            self.last_timestamp_ms = timestamp_ms

            # 保存 header
            with self.header_lock:
                self.header_buffer[timestamp_ms] = header

                while len(self.header_buffer) > self.header_buffer_max_size:
                    self.header_buffer.popitem(last=False)

            # 关键：LIVE_STREAM 用 detect_async
            self.landmarker.detect_async(mp_image, timestamp_ms)

        except Exception as e:
            if not self.shutting_down.is_set() and rclpy.ok():
                self.get_logger().error(f'process_bgr_image error: {e}')

    def check_image_input(self):
        if self.received_image_count > 0:
            if self.image_status_timer is not None:
                self.image_status_timer.cancel()
                self.image_status_timer = None
            return

        if not self.no_image_warned:
            self.get_logger().warn(
                f'No images received yet. Waiting for sensor_msgs/Image on {self.image_topic}'
            )
            self.no_image_warned = True

    def mediapipe_result_callback(self, result, output_image: mp.Image, timestamp_ms: int):
        """
        MediaPipe LIVE_STREAM 结果回调。

        result.hand_landmarks:
            图像归一化坐标，用来画图。

        result.hand_world_landmarks:
            world 坐标，用来发给后面的角度转换节点。
        """

        if self.shutting_down.is_set() or not rclpy.ok():
            return

        try:
            with self.header_lock:
                header = self.header_buffer.pop(timestamp_ms, None)

            # 没检测到手
            if not result.hand_landmarks or not result.hand_world_landmarks:
                self.publish_missing_hand_frame(output_image, header)
                return

            hands = select_left_and_right_hands(
                result.hand_landmarks,
                result.hand_world_landmarks,
                result.handedness
            )
            if not hands:
                self.publish_missing_hand_frame(output_image, header)
                return

            image_landmarks = [hand.image_landmarks for hand in hands]
            world_landmarks = [hand.world_landmarks for hand in hands]

            if self.enable_landmark_smoothing:
                image_landmarks, world_landmarks = self.landmark_smoother.filter(
                    image_landmarks,
                    world_landmarks
                )

            if self.shutting_down.is_set() or not rclpy.ok():
                return

            # ========================================================
            # 1. 发布 world 坐标
            # ========================================================
            world_msg = self.make_landmark_msg(
                world_landmarks
            )
            image_msg = self.make_landmark_msg(
                image_landmarks
            )

            self.world_pub.publish(world_msg)
            self.image_landmark_pub.publish(image_msg)

            for hand_index, hand in enumerate(hands):
                publishers = self.hand_publishers[hand.name]
                publishers[0].publish(self.make_landmark_msg(
                    [world_landmarks[hand_index]]
                ))
                publishers[1].publish(self.make_landmark_msg(
                    [image_landmarks[hand_index]]
                ))

            # 兼容旧程序：
            # /hand_landmarks 也发同样的 world 坐标
            self.compat_landmark_pub.publish(world_msg)

            # ========================================================
            # 2. 用 MediaPipe 自带 draw 画点
            # ========================================================
            annotated_bgr = self.visualizer.draw(
                output_image,
                image_landmarks,
                [hand.categories for hand in hands],
                self.landmark_smoother.occlusion_percentages,
                self.landmark_smoother.protected_fingers
            )

            self.publish_debug_image(annotated_bgr, header)

        except Exception as e:
            if not self.shutting_down.is_set() and rclpy.ok():
                self.get_logger().error(f'mediapipe_result_callback error: {e}')

    def make_landmark_msg(self, hand_landmarks) -> Float32MultiArray:
        """
        把 MediaPipe landmarks 转成 Float32MultiArray。

        单手时：
          data 长度 = 21 * 3 = 63

        格式：
          data[0] = landmark 0 的 x
          data[1] = landmark 0 的 y
          data[2] = landmark 0 的 z

          data[3] = landmark 1 的 x
          data[4] = landmark 1 的 y
          data[5] = landmark 1 的 z

          ...
        """

        msg = Float32MultiArray()

        hand_count = len(hand_landmarks)

        msg.layout.dim = [
            MultiArrayDimension(
                label='hands',
                size=hand_count,
                stride=hand_count * 21 * 3
            ),
            MultiArrayDimension(
                label='landmarks',
                size=21,
                stride=21 * 3
            ),
            MultiArrayDimension(
                label='xyz',
                size=3,
                stride=3
            ),
        ]

        data = []

        for one_hand in hand_landmarks:
            landmark_array = landmarks_to_numpy(one_hand)
            data.extend(landmark_array.reshape(-1).astype(float).tolist())

        msg.data = data
        return msg

    def publish_missing_hand_frame(self, output_image: mp.Image, header):
        """Publish the original frame and advance the smoother miss count."""
        self.landmark_smoother.mark_missed()
        rgb_image = output_image.numpy_view().copy()
        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        self.publish_debug_image(bgr_image, header)

    def publish_debug_image(self, image, header):
        """Publish one BGR debug frame and forward it to the optional GUI."""
        if self.shutting_down.is_set() or not rclpy.ok():
            return

        debug_msg = self.bridge.cv2_to_imgmsg(image, encoding='bgr8')
        if header is not None:
            debug_msg.header = header
        else:
            debug_msg.header.stamp = self.get_clock().now().to_msg()

        self.debug_image_pub.publish(debug_msg)
        self.show_debug_image(image)

    def show_debug_image(self, bgr_image):
        if not self.gui_available:
            return

        with self.gui_frame_lock:
            self.latest_gui_frame = bgr_image.copy()

    def update_gui(self):
        if not self.gui_available:
            return

        try:
            with self.gui_frame_lock:
                frame = (
                    self.latest_gui_frame.copy()
                    if self.latest_gui_frame is not None
                    else self.make_waiting_gui_image()
                )

            cv2.imshow(self.gui_window_name, frame)
            cv2.waitKey(1)
        except Exception as e:
            self.gui_available = False
            if self.gui_timer is not None:
                self.gui_timer.cancel()
                self.gui_timer = None
            if not self.gui_error_reported:
                self.get_logger().error(
                    f'OpenCV GUI failed, disabling window: {e}'
                )
                self.gui_error_reported = True

    def make_waiting_gui_image(self):
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(
            image,
            'Waiting for image...',
            (115, 235),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (220, 220, 220),
            2,
            cv2.LINE_AA
        )
        cv2.putText(
            image,
            self.image_topic,
            (115, 275),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (160, 160, 160),
            1,
            cv2.LINE_AA
        )
        return image

    def destroy_node(self):
        """
        节点关闭时释放 MediaPipe。
        """

        self.shutting_down.set()

        for timer in (self.capture_timer, self.image_status_timer, self.gui_timer):
            if timer is not None:
                timer.cancel()

        try:
            if hasattr(self, 'landmarker') and self.landmarker is not None:
                self.landmarker.close()
        except Exception as e:
            self.get_logger().warn(f'landmarker close failed: {e}')

        if getattr(self, 'cap', None) is not None:
            try:
                self.cap.release()
            except Exception as e:
                self.get_logger().warn(f'camera release failed: {e}')

        if getattr(self, 'gui_available', False):
            try:
                cv2.destroyWindow(self.gui_window_name)
            except Exception as e:
                self.get_logger().warn(f'GUI window close failed: {e}')

        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)

    node = MediaPipeNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
