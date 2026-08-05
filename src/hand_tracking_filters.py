"""Selection and temporal filtering for MediaPipe hand landmarks."""

from dataclasses import dataclass

import numpy as np


FINGER_CHAINS = {
    'T': (1, 2, 3, 4),
    'I': (5, 6, 7, 8),
    'M': (9, 10, 11, 12),
    'R': (13, 14, 15, 16),
    'P': (17, 18, 19, 20),
}


@dataclass(frozen=True)
class DetectedHand:
    """Landmarks and classification that belong to one detected hand."""

    name: str
    score: float
    image_landmarks: object
    world_landmarks: object
    categories: object


def category_hand_name(categories):
    """Return MediaPipe handedness as the canonical ``Left``/``Right`` name."""
    if not categories:
        return ''
    name = getattr(categories[0], 'category_name', '')
    if not isinstance(name, str):
        return ''
    normalized = name.strip().lower()
    return normalized.title() if normalized in ('left', 'right') else ''


def select_left_and_right_hands(image_hands, world_hands, handedness):
    """Select the best detection per side and return it in Left/Right order."""
    selected = {}
    for image, world, categories in zip(image_hands, world_hands, handedness):
        name = category_hand_name(categories)
        if not name:
            continue
        score = float(getattr(categories[0], 'score', 0.0))
        if name not in selected or score > selected[name].score:
            selected[name] = DetectedHand(
                name,
                score,
                image,
                world,
                categories
            )
    return [selected[name] for name in ('Left', 'Right') if name in selected]


def landmarks_to_numpy(hand_landmarks):
    """Convert one MediaPipe hand (or an ndarray) to a float array."""
    if isinstance(hand_landmarks, np.ndarray):
        return np.asarray(hand_landmarks, dtype=np.float32)
    return np.asarray(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks],
        dtype=np.float32
    )


def finger_occlusion_percentages(points, distance_ratio=0.08):
    """Estimate how much of each 2-D finger centreline overlaps another.

    Each bone is sampled at five positions. A sample is considered occluded
    when it lies within an estimated finger radius of another finger.
    """
    points = landmarks_to_numpy(points)
    palm_width = max(
        float(np.linalg.norm(points[5, :2] - points[17, :2])),
        1e-4
    )
    overlap_distance = palm_width * max(float(distance_ratio), 0.01)
    percentages = {}

    for name, chain in FINGER_CHAINS.items():
        samples = []
        for start_index, end_index in zip(chain[:-1], chain[1:]):
            for mix in np.linspace(0.15, 0.95, 5):
                samples.append(
                    (1.0 - mix) * points[start_index, :2] +
                    mix * points[end_index, :2]
                )

        other_segments = []
        for other_name, other_chain in FINGER_CHAINS.items():
            if other_name == name:
                continue
            other_segments.extend(
                (points[start, :2], points[end, :2])
                for start, end in zip(other_chain[:-1], other_chain[1:])
            )

        samples = np.asarray(samples, dtype=np.float32)
        segment_starts = np.asarray(
            [segment[0] for segment in other_segments],
            dtype=np.float32
        )
        segment_vectors = np.asarray(
            [segment[1] - segment[0] for segment in other_segments],
            dtype=np.float32
        )
        length_squared = np.maximum(
            np.sum(segment_vectors * segment_vectors, axis=1),
            1e-12
        )
        sample_offsets = samples[:, None, :] - segment_starts[None, :, :]
        projections = np.sum(
            sample_offsets * segment_vectors[None, :, :],
            axis=2
        ) / length_squared[None, :]
        projections = np.clip(projections, 0.0, 1.0)
        closest_points = (
            segment_starts[None, :, :] +
            projections[:, :, None] * segment_vectors[None, :, :]
        )
        distances = np.linalg.norm(
            samples[:, None, :] - closest_points,
            axis=2
        )
        overlap_count = int(np.count_nonzero(
            np.min(distances, axis=1) <= overlap_distance
        ))
        percentages[name] = 100.0 * overlap_count / max(len(samples), 1)

    return percentages


class AdaptiveLandmarkSmoother:
    """Reduce jitter and reject local landmark swaps caused by occlusion."""

    def __init__(
            self,
            base_alpha,
            fast_motion_threshold,
            reset_after_misses,
            occlusion_threshold=0.45,
            occlusion_distance_ratio=0.08,
            max_finger_jump_ratio=0.16,
            max_bone_length_change=0.35,
            maximum_occlusion_frames=8):
        self.base_alpha = float(np.clip(base_alpha, 0.0, 1.0))
        self.fast_motion_threshold = max(float(fast_motion_threshold), 1e-4)
        self.reset_after_misses = max(int(reset_after_misses), 1)
        self.occlusion_threshold = float(np.clip(occlusion_threshold, 0.0, 1.0))
        self.occlusion_distance_ratio = max(float(occlusion_distance_ratio), 0.01)
        self.max_finger_jump_ratio = max(float(max_finger_jump_ratio), 0.01)
        self.max_bone_length_change = max(float(max_bone_length_change), 0.05)
        self.maximum_occlusion_frames = max(int(maximum_occlusion_frames), 1)
        self.previous_image = None
        self.previous_world = None
        self.missed_frames = 0
        self.occluded_frames = []
        self.occlusion_percentages = []
        self.protected_fingers = []

    def reset(self):
        self.previous_image = None
        self.previous_world = None
        self.missed_frames = 0
        self.occluded_frames = []
        self.occlusion_percentages = []
        self.protected_fingers = []

    def mark_missed(self):
        self.missed_frames += 1
        if self.missed_frames >= self.reset_after_misses:
            self.reset()

    def filter(self, image_hands, world_hands):
        current_image = [landmarks_to_numpy(hand) for hand in image_hands]
        current_world = [landmarks_to_numpy(hand) for hand in world_hands]
        self.missed_frames = 0

        shapes_match = (
            self.previous_image is not None and
            self.previous_world is not None and
            len(current_image) == len(self.previous_image) and
            len(current_world) == len(self.previous_world) and
            all(
                current.shape == previous.shape
                for current, previous in zip(current_image, self.previous_image)
            ) and
            all(
                current.shape == previous.shape
                for current, previous in zip(current_world, self.previous_world)
            )
        )
        if not shapes_match:
            self.previous_image = [hand.copy() for hand in current_image]
            self.previous_world = [hand.copy() for hand in current_world]
            self.occluded_frames = [dict.fromkeys(FINGER_CHAINS, 0) for _ in current_image]
            self.occlusion_percentages = [
                finger_occlusion_percentages(hand, self.occlusion_distance_ratio)
                for hand in current_image
            ]
            self.protected_fingers = [set() for _ in current_image]
            return current_image, current_world

        filtered_image = []
        filtered_world = []
        frame_percentages = []
        frame_protected = []
        for hand_index, (image, world, previous_image, previous_world) in enumerate(zip(
                current_image,
                current_world,
                self.previous_image,
                self.previous_world)):
            palm_size = max(
                float(np.linalg.norm(image[9, :2] - image[0, :2])),
                float(np.linalg.norm(image[5, :2] - image[17, :2])),
                1e-4
            )
            percentages = finger_occlusion_percentages(
                image,
                self.occlusion_distance_ratio
            )
            repaired_image = image.copy()
            repaired_world = world.copy()
            protected = set()

            for finger_name, chain in FINGER_CHAINS.items():
                overlap = percentages[finger_name] / 100.0
                anomalous = self.finger_is_anomalous(
                    image,
                    previous_image,
                    chain,
                    palm_size
                )
                hold_count = self.occluded_frames[hand_index][finger_name]
                overlap_active = (
                    overlap >= self.occlusion_threshold or
                    (
                        hold_count > 0 and
                        overlap >= self.occlusion_threshold * 0.65
                    )
                )
                recovering_from_occlusion = (
                    hold_count > 0 and
                    not overlap_active and
                    anomalous
                )
                should_protect = (
                    overlap_active and (anomalous or hold_count > 0) or
                    recovering_from_occlusion
                )
                if should_protect:
                    predicted_image = self.follow_palm_motion(
                        previous_image[list(chain)],
                        previous_image,
                        image,
                        chain[0],
                        2
                    )
                    predicted_world = self.follow_palm_motion(
                        previous_world[list(chain)],
                        previous_world,
                        world,
                        chain[0],
                        3
                    )
                    # After a long occlusion, very slowly approach the
                    # measurement instead of freezing forever or snapping.
                    if recovering_from_occlusion:
                        uncertain_mix = 0.10
                    elif hold_count >= self.maximum_occlusion_frames:
                        uncertain_mix = 0.08
                    else:
                        uncertain_mix = 0.0
                    repaired_image[list(chain)] = (
                        (1.0 - uncertain_mix) * predicted_image +
                        uncertain_mix * image[list(chain)]
                    )
                    repaired_world[list(chain)] = (
                        (1.0 - uncertain_mix) * predicted_world +
                        uncertain_mix * world[list(chain)]
                    )
                    self.occluded_frames[hand_index][finger_name] += 1
                    protected.add(finger_name)
                else:
                    self.occluded_frames[hand_index][finger_name] = 0

            motion = float(np.median(
                np.linalg.norm(
                    repaired_image[:, :2] - previous_image[:, :2],
                    axis=1
                )
            )) / palm_size
            motion_mix = float(np.clip(
                motion / self.fast_motion_threshold,
                0.0,
                1.0
            ))
            alpha = self.base_alpha + (1.0 - self.base_alpha) * motion_mix
            filtered_image.append(
                alpha * repaired_image + (1.0 - alpha) * previous_image
            )
            filtered_world.append(
                alpha * repaired_world + (1.0 - alpha) * previous_world
            )
            frame_percentages.append(percentages)
            frame_protected.append(protected)

        self.previous_image = [hand.copy() for hand in filtered_image]
        self.previous_world = [hand.copy() for hand in filtered_world]
        self.occlusion_percentages = frame_percentages
        self.protected_fingers = frame_protected
        return filtered_image, filtered_world

    def finger_is_anomalous(self, current, previous, chain, palm_size):
        current_chain = current[list(chain)]
        previous_chain = previous[list(chain)]
        palm_translation = current[0] - previous[0]
        residual = current_chain - previous_chain - palm_translation
        jump_ratio = float(np.max(
            np.linalg.norm(residual[:, :2], axis=1)
        )) / palm_size

        bone_change = 0.0
        for start, end in zip(chain[:-1], chain[1:]):
            previous_length = max(
                float(np.linalg.norm(previous[end] - previous[start])),
                1e-5
            )
            current_length = float(np.linalg.norm(current[end] - current[start]))
            bone_change = max(
                bone_change,
                abs(current_length / previous_length - 1.0)
            )
        return (
            jump_ratio > self.max_finger_jump_ratio or
            bone_change > self.max_bone_length_change
        )

    @staticmethod
    def follow_palm_motion(
            previous_points,
            previous_hand,
            current_hand,
            excluded_anchor,
            dimensions):
        """Move trusted points using unaffected palm anchors.

        The MCP belonging to the protected finger is excluded, so a corrupted
        middle/index/ring/pinky base cannot contaminate its own prediction.
        """
        anchor_indices = [
            index for index in (0, 5, 9, 13, 17)
            if index != excluded_anchor
        ]
        previous_anchors = previous_hand[anchor_indices, :dimensions]
        current_anchors = current_hand[anchor_indices, :dimensions]
        previous_center = np.mean(previous_anchors, axis=0)
        current_center = np.mean(current_anchors, axis=0)
        previous_centered = previous_anchors - previous_center
        current_centered = current_anchors - current_center

        covariance = previous_centered.T.dot(current_centered)
        left, singular_values, right_transpose = np.linalg.svd(covariance)
        rotation = right_transpose.T.dot(left.T)
        if np.linalg.det(rotation) < 0.0:
            right_transpose[-1, :] *= -1.0
            rotation = right_transpose.T.dot(left.T)
        denominator = max(float(np.sum(previous_centered ** 2)), 1e-9)
        scale = float(np.clip(np.sum(singular_values) / denominator, 0.8, 1.25))

        result = previous_points.copy()
        relative = previous_points[:, :dimensions] - previous_center
        result[:, :dimensions] = (
            current_center + scale * relative.dot(rotation.T)
        )
        if dimensions == 2:
            previous_z = float(np.mean(previous_hand[anchor_indices, 2]))
            current_z = float(np.mean(current_hand[anchor_indices, 2]))
            result[:, 2] = (
                current_z + scale * (previous_points[:, 2] - previous_z)
            )
        return result
