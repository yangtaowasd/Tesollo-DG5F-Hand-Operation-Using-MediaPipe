#!/usr/bin/env python3

import math
import unittest

from dg5f_gazebo import (
    closed_pose,
    joint_names,
    make_trajectory,
    validated_target,
)


class GazeboBridgeTest(unittest.TestCase):
    def test_joint_names_follow_controller_order(self):
        right = joint_names("rj")
        left = joint_names("lj")

        self.assertEqual(len(right), 20)
        self.assertEqual(right[0], "rj_dg_1_1")
        self.assertEqual(right[-1], "rj_dg_5_4")
        self.assertEqual(left[0], "lj_dg_1_1")
        self.assertEqual(left[-1], "lj_dg_5_4")

    def test_target_requires_twenty_finite_values(self):
        self.assertEqual(validated_target(range(20)), [float(i) for i in range(20)])
        with self.assertRaises(ValueError):
            validated_target([0.0] * 19)
        with self.assertRaises(ValueError):
            validated_target([0.0] * 19 + [math.nan])

    def test_trajectory_uses_zero_stamp_for_immediate_sim_time_execution(self):
        names = joint_names("rj") + joint_names("lj")
        message = make_trajectory(names, [0.25] * 40, 0.08)

        self.assertEqual(message.header.stamp.sec, 0)
        self.assertEqual(message.header.stamp.nanosec, 0)
        self.assertEqual(message.joint_names, names)
        self.assertEqual(list(message.points[0].positions), [0.25] * 40)
        self.assertEqual(message.points[0].time_from_start.sec, 0)
        self.assertEqual(message.points[0].time_from_start.nanosec, 80_000_000)

    def test_demo_pose_mirrors_thumb_direction(self):
        right = closed_pose("right")
        left = closed_pose("left")

        self.assertEqual(len(right), 20)
        self.assertGreater(right[2], 0.0)
        self.assertLess(left[2], 0.0)
        self.assertEqual(right[6], left[6])


if __name__ == "__main__":
    unittest.main()
