"""Local transit correction preserves the command while clearing an obstacle."""

import unittest

import numpy as np

from cooke.human.motion_path import repair_path


class TransitTest(unittest.TestCase):
    def setUp(self):
        self.points = np.column_stack((np.linspace(-1, 1, 21), np.full(21, 0.1)))

    @staticmethod
    def distance(q, *_):
        return float(np.linalg.norm(q) - 0.2)

    def collision(self, q):
        gap = self.distance(q)
        return (1, 2, gap, 0.0) if gap < 0 else None

    def repair(self, points=None, limits=((-0.3, 0.3),)):
        return repair_path(
            self.points if points is None else points,
            [1],
            limits,
            np.array([0.02, 0.02]),
            self.collision,
            self.distance,
            0.1,
        )

    def test_detour_keeps_endpoints_timing_fixed_joints_and_speed(self):
        corrected, report = self.repair()
        self.assertEqual(report["status"], "corrected")
        self.assertEqual(corrected.shape, self.points.shape)
        np.testing.assert_array_equal(corrected[[0, -1]], self.points[[0, -1]])
        np.testing.assert_array_equal(corrected[:, 0], self.points[:, 0])
        self.assertLessEqual(np.max(np.abs(np.diff(corrected[:, 1]))), 0.1)
        for first, second in zip(corrected, corrected[1:]):
            for fraction in np.linspace(0, 1, 31):
                self.assertGreaterEqual(self.distance(first + fraction * (second - first)), -1e-8)

    def test_joint_limit_prevents_a_false_success(self):
        corrected, report = self.repair(limits=((-0.15, 0.15),))
        self.assertIsNone(corrected)
        self.assertEqual(report["status"], "local_constraints_infeasible")

    def test_blocked_endpoint_is_not_moved_to_make_the_task_pass(self):
        points = self.points.copy()
        points[-1] = [0, 0.1]
        corrected, report = self.repair(points)
        self.assertIsNone(corrected)
        self.assertEqual(report["status"], "endpoint_blocked")


if __name__ == "__main__":
    unittest.main()
