"""The human's keep-out geometry (human_retarget.Box, human_planner.hand_path): offline."""

import unittest

import numpy as np


class KeepOutTest(unittest.TestCase):
    def test_box_distance_inside_and_outside(self):
        from cooke.human.human_retarget import Box

        box = Box(np.zeros(3), np.eye(3), np.array([0.5, 0.5, 0.025]))
        d, n = box.distance(np.array([0.0, 0.0, 0.10]))
        self.assertAlmostEqual(d, 0.075, places=6)
        np.testing.assert_allclose(n, [0.0, 0.0, 1.0])
        d, n = box.distance(np.array([0.0, 0.0, 0.01]))
        self.assertAlmostEqual(d, -0.015, places=6)
        np.testing.assert_allclose(n, [0.0, 0.0, 1.0])

    def test_hand_path_rises_before_crossing_the_edge(self):
        from cooke.human.human_planner import EDGE_CLEARANCE, hand_path

        top, edge = 0.95, 0.5
        path = hand_path(np.array([0.0, 0.6, 0.86]), np.array([0.0, 0.2, 1.0]), 200, (top, edge))
        at_edge = path[np.argmin(np.abs(path[:, 1] - edge))]
        self.assertGreater(at_edge[2], top + 0.5 * EDGE_CLEARANCE)
        np.testing.assert_allclose(path[0], [0.0, 0.6, 0.86])
        np.testing.assert_allclose(path[-1], [0.0, 0.2, 1.0])

    def test_hand_path_rounds_only_near_the_explicit_corner(self):
        from cooke.human.human_planner import hand_path

        start, corner, end = np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.2]), np.array([0.4, 0.0, 0.2])
        path = hand_path(start, end, 500, None, via=corner)
        np.testing.assert_allclose(path[[0, -1]], [start, end])
        np.testing.assert_allclose(path[path[:, 2] < 0.16, 0], 0.0)
        np.testing.assert_allclose(path[path[:, 0] > 0.04, 2], 0.2)
        lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        self.assertGreater(lengths.sum(), 0.55)
        self.assertLess(lengths.sum(), 0.60)
        self.assertGreater(lengths[50:-50].min(), 1e-5)


if __name__ == "__main__":
    unittest.main()
