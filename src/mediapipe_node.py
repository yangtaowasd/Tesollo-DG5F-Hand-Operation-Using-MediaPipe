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
   画出手部关键点和骨架，然后发布：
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
from mediapipe.framework.formats import landmark_pb2

# 你刚才说的这几个，用在画图部分
from mediapipe.python.solutions import drawing_styles
from mediapipe.python.solutions import drawing_utils as mp_drawing
from mediapipe.python.solutions import hands as mp_hands

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, MultiArrayDimension
from cv_bridge import CvBridge
from ament_index_python.packages import get_package_share_directory


def parameter_to_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ('1', 'true', 'yes', 'on')
    return bool(value)


class MediaPipeNode(Node):
    def __init__(self):
        super().__init__('mediapipe_node')

        # ============================================================
        # 参数声明
        # ============================================================
        self.declare_parameter('use_camera_topic', False)
        self.declare_parameter('camera_id', 0)
        self.declare_parameter('camera_width', 640)
        self.declare_parameter('camera_height', 480)
        self.declare_parameter('camera_fps', 30.0)
        self.declare_parameter('image_topic', '/camera/image_raw')

        # 正式输出：world 坐标
        self.declare_parameter('world_landmark_topic', '/hand_world_landmarks')
        self.declare_parameter('image_landmark_topic', '/hand_image_landmarks')

        # 兼容你之前 position_to_angles 用的 /hand_landmarks
        # 注意：这里也输出 world 坐标，不是 image 坐标
        self.declare_parameter('landmark_topic', '/hand_landmarks')

        # 画完关键点后的图像
        self.declare_parameter('debug_image_topic', '/mediapipe/debug_image')

        # 是否弹出 OpenCV 预览窗口
        self.declare_parameter('show_gui', True)

        default_model_path = os.path.join(
            get_package_share_directory('demo'),
            'models',
            'hand_landmarker.task'
        )
        self.declare_parameter('model_path', default_model_path)

        # MediaPipe 参数
        self.declare_parameter('num_hands', 1)
        self.declare_parameter('min_hand_detection_confidence', 0.5)
        self.declare_parameter('min_hand_presence_confidence', 0.5)
        self.declare_parameter('min_tracking_confidence', 0.5)

        self.use_camera_topic = parameter_to_bool(
            self.get_parameter('use_camera_topic').value
        )
        self.camera_id = int(self.get_parameter('camera_id').value)
        self.camera_width = int(self.get_parameter('camera_width').value)
        self.camera_height = int(self.get_parameter('camera_height').value)
        self.camera_fps = float(self.get_parameter('camera_fps').value)
        self.image_topic = self.get_parameter('image_topic').value
        self.world_landmark_topic = self.get_parameter('world_landmark_topic').value
        self.image_landmark_topic = self.get_parameter('image_landmark_topic').value
        self.landmark_topic = self.get_parameter('landmark_topic').value
        self.debug_image_topic = self.get_parameter('debug_image_topic').value
        self.show_gui = parameter_to_bool(self.get_parameter('show_gui').value)
        self.model_path = self.get_parameter('model_path').value

        self.num_hands = int(self.get_parameter('num_hands').value)
        self.min_hand_detection_confidence = float(
            self.get_parameter('min_hand_detection_confidence').value
        )
        self.min_hand_presence_confidence = float(
            self.get_parameter('min_hand_presence_confidence').value
        )
        self.min_tracking_confidence = float(
            self.get_parameter('min_tracking_confidence').value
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
        self.get_logger().info(f'landmark_topic       : {self.landmark_topic}')
        self.get_logger().info(f'debug_image_topic    : {self.debug_image_topic}')
        self.get_logger().info(f'use_camera_topic     : {self.use_camera_topic}')
        if self.use_camera_topic:
            self.get_logger().info(f'image_topic          : {self.image_topic}')
        else:
            self.get_logger().info(f'camera_id            : {self.camera_id}')
        self.get_logger().info(f'model_path           : {self.model_path}')
        self.get_logger().info(f'num_hands            : {self.num_hands}')
        self.get_logger().info(f'show_gui             : {self.show_gui}')
        self.get_logger().info('MediaPipe mode       : LIVE_STREAM')
        self.get_logger().info('============================================')

    def image_callback(self, msg: Image):
        """
        相机图像回调。

        这里不直接拿结果。
        LIVE_STREAM 模式下，调用 detect_async() 后，
        结果会从 mediapipe_result_callback() 回来。
        """

        try:
            self.received_image_count += 1

            # ROS Image -> OpenCV BGR
            bgr_image = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )
            self.process_bgr_image(bgr_image, msg.header)

        except Exception as e:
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
            self.get_logger().error(f'capture_camera_frame error: {e}')

    def process_bgr_image(self, bgr_image, header):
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

        try:
            with self.header_lock:
                header = self.header_buffer.pop(timestamp_ms, None)

            # 没检测到手
            if not result.hand_landmarks or not result.hand_world_landmarks:
                self.publish_debug_image_without_landmarks(output_image, header)
                return

            # ========================================================
            # 1. 发布 world 坐标
            # ========================================================
            world_msg = self.make_landmark_msg(
                result.hand_world_landmarks
            )
            image_msg = self.make_landmark_msg(
                result.hand_landmarks
            )

            self.world_pub.publish(world_msg)
            self.image_landmark_pub.publish(image_msg)

            # 兼容旧程序：
            # /hand_landmarks 也发同样的 world 坐标
            self.compat_landmark_pub.publish(world_msg)

            # ========================================================
            # 2. 用 MediaPipe 自带 draw 画点
            # ========================================================
            annotated_bgr = self.draw_mediapipe_landmarks(
                output_image,
                result.hand_landmarks
            )

            debug_msg = self.bridge.cv2_to_imgmsg(
                annotated_bgr,
                encoding='bgr8'
            )

            if header is not None:
                debug_msg.header = header
            else:
                debug_msg.header.stamp = self.get_clock().now().to_msg()

            self.debug_image_pub.publish(debug_msg)
            self.show_debug_image(annotated_bgr)

        except Exception as e:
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
            for lm in one_hand:
                data.append(float(lm.x))
                data.append(float(lm.y))
                data.append(float(lm.z))

        msg.data = data
        return msg

    def draw_mediapipe_landmarks(self, output_image: mp.Image, hand_landmarks):

        rgb_image = output_image.numpy_view().copy()

        for one_hand_landmarks in hand_landmarks:
            landmark_list_proto = landmark_pb2.NormalizedLandmarkList()

            landmark_list_proto.landmark.extend([
                landmark_pb2.NormalizedLandmark(
                    x=float(lm.x),
                    y=float(lm.y),
                    z=float(lm.z)
                )
                for lm in one_hand_landmarks
            ])

            mp_drawing.draw_landmarks(
                rgb_image,
                landmark_list_proto,
                mp_hands.HAND_CONNECTIONS,
                drawing_styles.get_default_hand_landmarks_style(),
                drawing_styles.get_default_hand_connections_style()
            )

        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        return bgr_image

    def publish_debug_image_without_landmarks(self, output_image: mp.Image, header):
        """
        没检测到手时，仍然发布原图。
        这样你可以通过 rqt_image_view 确认摄像头画面正常。
        """

        rgb_image = output_image.numpy_view().copy()
        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

        debug_msg = self.bridge.cv2_to_imgmsg(
            bgr_image,
            encoding='bgr8'
        )

        if header is not None:
            debug_msg.header = header
        else:
            debug_msg.header.stamp = self.get_clock().now().to_msg()

        self.debug_image_pub.publish(debug_msg)
        self.show_debug_image(bgr_image)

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
        rclpy.shutdown()


if __name__ == '__main__':
    main()
