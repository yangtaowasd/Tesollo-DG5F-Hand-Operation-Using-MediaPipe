"""Debug overlay rendering for MediaPipe hand tracking."""

import cv2
import numpy as np

from mediapipe.framework.formats import landmark_pb2
from mediapipe.python.solutions import drawing_styles
from mediapipe.python.solutions import drawing_utils as mp_drawing
from mediapipe.python.solutions import hands as mp_hands

from hand_tracking_filters import FINGER_CHAINS, landmarks_to_numpy


class HandTrackingVisualizer:
    """Draw hand skeletons, occlusion state, and palm coordinate frames."""

    def __init__(self, draw_palm_axes=True, palm_axis_scale=0.65):
        self.draw_palm_axes_enabled = bool(draw_palm_axes)
        self.palm_axis_scale = max(float(palm_axis_scale), 0.1)

    def draw(
            self,
            output_image,
            hand_landmarks,
            handedness=None,
            occlusion_percentages=None,
            protected_fingers=None):
        rgb_image = output_image.numpy_view().copy()
        for hand in hand_landmarks:
            mp_drawing.draw_landmarks(
                rgb_image,
                self._normalized_landmark_list(hand),
                mp_hands.HAND_CONNECTIONS,
                drawing_styles.get_default_hand_landmarks_style(),
                drawing_styles.get_default_hand_connections_style()
            )

        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        if self.draw_palm_axes_enabled:
            self._draw_palm_axes(bgr_image, hand_landmarks, handedness)
        self._draw_occlusion_status(
            bgr_image,
            hand_landmarks,
            occlusion_percentages,
            protected_fingers
        )
        return bgr_image

    @staticmethod
    def _normalized_landmark_list(hand):
        landmark_list = landmark_pb2.NormalizedLandmarkList()
        landmark_list.landmark.extend(
            landmark_pb2.NormalizedLandmark(
                x=float(point[0]),
                y=float(point[1]),
                z=float(point[2])
            )
            for point in landmarks_to_numpy(hand)
        )
        return landmark_list

    @staticmethod
    def _draw_occlusion_status(
            image,
            hand_landmarks,
            occlusion_percentages,
            protected_fingers):
        if not occlusion_percentages:
            return

        height, width = image.shape[:2]
        protected_fingers = protected_fingers or []
        for hand_index, hand in enumerate(hand_landmarks):
            if hand_index >= len(occlusion_percentages):
                continue
            points = landmarks_to_numpy(hand)
            protected = (
                protected_fingers[hand_index]
                if hand_index < len(protected_fingers)
                else set()
            )
            for finger_name, chain in FINGER_CHAINS.items():
                percentage = occlusion_percentages[hand_index].get(
                    finger_name,
                    0.0
                )
                if percentage < 20.0:
                    continue
                tip = points[chain[-1]]
                position = (
                    int(np.clip(tip[0] * width + 5, 0, width - 70)),
                    int(np.clip(tip[1] * height - 5, 15, height - 5))
                )
                is_protected = finger_name in protected
                cv2.putText(
                    image,
                    f'{finger_name}:{percentage:.0f}%',
                    position,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 80, 255) if is_protected else (0, 190, 255),
                    2 if is_protected else 1,
                    cv2.LINE_AA
                )

    def _draw_palm_axes(self, image, hand_landmarks, handedness):
        height, width = image.shape[:2]
        for hand_index, hand in enumerate(hand_landmarks):
            points = landmarks_to_numpy(hand)
            frame = self._palm_frame(points)
            if frame is None:
                continue
            origin, x_axis, y_axis, z_axis = frame

            origin_px = np.asarray(
                [origin[0] * width, origin[1] * height],
                dtype=np.float32
            )
            palm_width_px = float(np.linalg.norm(
                (points[5, :2] - points[17, :2]) * [width, height]
            ))
            axis_length = float(np.clip(
                palm_width_px * self.palm_axis_scale,
                28.0,
                110.0
            ))

            self._draw_projected_axis(
                image, origin_px, x_axis, axis_length, (0, 0, 255), 'X'
            )
            self._draw_projected_axis(
                image, origin_px, y_axis, axis_length, (0, 200, 0), 'Y'
            )
            self._draw_projected_axis(
                image,
                origin_px,
                z_axis,
                axis_length,
                (255, 80, 0),
                'Z',
                normal_axis=True
            )
            cv2.circle(
                image,
                tuple(np.rint(origin_px).astype(int)),
                4,
                (255, 255, 255),
                -1,
                cv2.LINE_AA
            )

            label = self._handedness_label(handedness, hand_index)
            if label:
                cv2.putText(
                    image,
                    label,
                    tuple(np.rint(origin_px + [-45, 24]).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

    @staticmethod
    def _palm_frame(points):
        if points.shape != (21, 3) or not np.all(np.isfinite(points)):
            return None

        origin = np.mean(points[[0, 5, 9, 13, 17]], axis=0)
        y_axis = points[9] - points[0]
        y_norm = float(np.linalg.norm(y_axis))
        if y_norm < 1e-6:
            return None
        y_axis /= y_norm

        x_axis = points[5] - points[17]
        x_axis -= y_axis * float(np.dot(x_axis, y_axis))
        x_norm = float(np.linalg.norm(x_axis))
        if x_norm < 1e-6:
            return None
        x_axis /= x_norm

        z_axis = np.cross(x_axis, y_axis)
        z_norm = float(np.linalg.norm(z_axis))
        if z_norm < 1e-6:
            return None
        z_axis /= z_norm
        return origin, x_axis, y_axis, z_axis

    @staticmethod
    def _draw_projected_axis(
            image,
            origin_px,
            axis,
            axis_length,
            color,
            label,
            normal_axis=False):
        direction = np.asarray([axis[0], axis[1]], dtype=np.float32)
        direction_norm = float(np.linalg.norm(direction))
        start = tuple(np.rint(origin_px).astype(int))

        if normal_axis and direction_norm < 0.18:
            cv2.circle(image, start, 9, color, 2, cv2.LINE_AA)
            if axis[2] >= 0.0:
                cv2.circle(image, start, 2, color, -1, cv2.LINE_AA)
            else:
                cv2.line(
                    image,
                    (start[0] - 4, start[1] - 4),
                    (start[0] + 4, start[1] + 4),
                    color,
                    2,
                    cv2.LINE_AA
                )
                cv2.line(
                    image,
                    (start[0] - 4, start[1] + 4),
                    (start[0] + 4, start[1] - 4),
                    color,
                    2,
                    cv2.LINE_AA
                )
            cv2.putText(
                image,
                label,
                (start[0] + 11, start[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA
            )
            return

        if direction_norm < 1e-6:
            return
        direction /= direction_norm
        end = tuple(np.rint(origin_px + direction * axis_length).astype(int))
        cv2.arrowedLine(
            image, start, end, color, 2, cv2.LINE_AA, tipLength=0.2
        )
        cv2.putText(
            image,
            label,
            (end[0] + 4, end[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA
        )

    @staticmethod
    def _handedness_label(handedness, hand_index):
        if handedness is None or hand_index >= len(handedness):
            return ''
        categories = handedness[hand_index]
        if not categories:
            return ''
        category = categories[0]
        name = getattr(category, 'category_name', '') or 'Hand'
        score = float(getattr(category, 'score', 0.0))
        return f'{name} {score:.2f}'
