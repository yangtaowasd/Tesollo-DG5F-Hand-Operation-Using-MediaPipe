import unittest
from types import SimpleNamespace

import numpy as np

from hand_tracking_filters import (
    AdaptiveLandmarkSmoother,
    category_hand_name,
    select_left_and_right_hands,
)


def open_hand():
    hand = np.zeros((21, 3), dtype=np.float32)
    hand[0] = [0.50, 0.75, 0.0]
    chains = {
        1: [[0.57, 0.68, 0], [0.64, 0.61, 0], [0.70, 0.55, 0], [0.76, 0.50, 0]],
        5: [[0.62, 0.55, 0], [0.63, 0.43, 0], [0.64, 0.33, 0], [0.65, 0.24, 0]],
        9: [[0.52, 0.52, 0], [0.52, 0.39, 0], [0.52, 0.28, 0], [0.52, 0.18, 0]],
        13: [[0.43, 0.54, 0], [0.42, 0.42, 0], [0.41, 0.32, 0], [0.40, 0.23, 0]],
        17: [[0.35, 0.59, 0], [0.33, 0.49, 0], [0.31, 0.41, 0], [0.29, 0.34, 0]],
    }
    for base, landmarks in chains.items():
        hand[base:base + 4] = landmarks
    return hand


def category(name, score):
    return [SimpleNamespace(category_name=name, score=score)]


class HandSelectionTest(unittest.TestCase):
    def test_orders_left_before_right(self):
        image_hands = ['right-image', 'left-image']
        world_hands = ['right-world', 'left-world']
        handedness = [category('Right', 0.8), category('Left', 0.7)]

        selected = select_left_and_right_hands(
            image_hands,
            world_hands,
            handedness
        )

        self.assertEqual([hand.name for hand in selected], ['Left', 'Right'])
        self.assertEqual(selected[0].image_landmarks, 'left-image')
        self.assertEqual(selected[1].world_landmarks, 'right-world')

    def test_keeps_highest_confidence_detection_per_side(self):
        selected = select_left_and_right_hands(
            ['low', 'high'],
            ['low-world', 'high-world'],
            [category('Left', 0.5), category('left', 0.9)]
        )

        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].image_landmarks, 'high')
        self.assertEqual(selected[0].score, 0.9)

    def test_ignores_unpaired_and_unknown_detections(self):
        selected = select_left_and_right_hands(
            ['right', 'unpaired'],
            ['right-world'],
            [category('unknown', 1.0), category('Left', 1.0)]
        )

        self.assertEqual(selected, [])
        self.assertEqual(category_hand_name([]), '')


class OcclusionAwareSmootherTest(unittest.TestCase):
    def setUp(self):
        self.hand = open_hand()
        self.world = self.hand * 0.2
        self.smoother = AdaptiveLandmarkSmoother(0.45, 0.12, 5)
        self.smoother.filter([self.hand], [self.world])

    def test_holds_finger_that_jumps_onto_another_finger(self):
        occluded = self.hand.copy()
        occluded[5:9] = self.hand[9:13]

        filtered, _ = self.smoother.filter([occluded], [occluded * 0.2])
        palm_width = np.linalg.norm(self.hand[5, :2] - self.hand[17, :2])
        tip_error = np.linalg.norm(filtered[0][8, :2] - self.hand[8, :2])

        self.assertLess(tip_error / palm_width, 0.08)
        self.assertGreaterEqual(self.smoother.occlusion_percentages[0]['I'], 80.0)
        self.assertIn('I', self.smoother.protected_fingers[0])

    def test_protects_each_of_the_five_fingers(self):
        cases = {
            'T': ((1, 2, 3, 4), (5, 6, 7, 8)),
            'I': ((5, 6, 7, 8), (9, 10, 11, 12)),
            'M': ((9, 10, 11, 12), (5, 6, 7, 8)),
            'R': ((13, 14, 15, 16), (9, 10, 11, 12)),
            'P': ((17, 18, 19, 20), (13, 14, 15, 16)),
        }
        palm_width = np.linalg.norm(self.hand[5, :2] - self.hand[17, :2])

        for finger_name, (target, occluder) in cases.items():
            with self.subTest(finger=finger_name):
                smoother = AdaptiveLandmarkSmoother(0.45, 0.12, 5)
                smoother.filter([self.hand], [self.world])
                occluded = self.hand.copy()
                occluded[list(target)] = self.hand[list(occluder)]
                filtered, _ = smoother.filter([occluded], [occluded * 0.2])
                tip_error = np.linalg.norm(
                    filtered[0][target[-1], :2] - self.hand[target[-1], :2]
                )

                self.assertLess(tip_error / palm_width, 0.08)
                self.assertIn(finger_name, smoother.protected_fingers[0])

    def test_occluded_finger_follows_whole_palm_translation(self):
        translation = np.asarray([0.03, -0.02, 0.01], dtype=np.float32)
        occluded = self.hand + translation
        occluded[5:9] = self.hand[9:13] + translation

        filtered, _ = self.smoother.filter([occluded], [occluded * 0.2])
        expected_tip = self.hand[8] + translation

        np.testing.assert_allclose(filtered[0][8], expected_tip, atol=1e-5)

    def test_releases_finger_when_unoccluded_measurement_returns(self):
        occluded = self.hand.copy()
        occluded[5:9] = self.hand[9:13]
        self.smoother.filter([occluded], [occluded * 0.2])
        filtered, _ = self.smoother.filter([self.hand], [self.world])

        self.assertNotIn('I', self.smoother.protected_fingers[0])
        np.testing.assert_allclose(filtered[0][5:9], self.hand[5:9], atol=1e-6)

    def test_reacquires_anomalous_finger_gradually_after_fist(self):
        occluded = self.hand.copy()
        occluded[5:9] = self.hand[9:13]
        self.smoother.filter([occluded], [occluded * 0.2])

        # The first unoccluded frame can briefly place a whole finger at the
        # wrong position. It must not bypass protection just because its
        # overlap percentage has dropped.
        reacquired = self.hand.copy()
        reacquired[5:9, 0] += 0.25
        filtered, _ = self.smoother.filter([reacquired], [reacquired * 0.2])
        palm_width = np.linalg.norm(self.hand[5, :2] - self.hand[17, :2])
        tip_jump = np.linalg.norm(filtered[0][8, :2] - self.hand[8, :2])

        self.assertLess(tip_jump / palm_width, 0.12)
        self.assertIn('I', self.smoother.protected_fingers[0])

    def test_long_occlusion_never_causes_a_single_frame_snap(self):
        occluded = self.hand.copy()
        occluded[5:9] = self.hand[9:13]
        palm_width = np.linalg.norm(self.hand[5, :2] - self.hand[17, :2])
        previous_tip = self.hand[8, :2].copy()

        for _ in range(20):
            filtered, _ = self.smoother.filter([occluded], [occluded * 0.2])
            current_tip = filtered[0][8, :2]
            frame_jump = np.linalg.norm(current_tip - previous_tip) / palm_width
            self.assertLess(frame_jump, 0.04)
            previous_tip = current_tip.copy()


if __name__ == '__main__':
    unittest.main()
