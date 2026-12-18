"""Pure pose math of the Human receiving-layer realignment (no simulator)."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from cooke.tasks.smores.task import layer_realign_pose, level_rotation


class LevelRotationTest(unittest.TestCase):
    def test_removes_tilt_and_keeps_yaw(self):
        yaw = Rotation.from_euler("z", 37, degrees=True)
        tilted = (Rotation.from_euler("x", 8, degrees=True) * yaw).as_matrix()
        level = level_rotation(tilted)
        self.assertTrue(np.allclose(level[:, 2], [0, 0, 1], atol=1e-9))
        heading = np.degrees(np.arctan2(level[1, 0], level[0, 0]))
        self.assertAlmostEqual(heading, 37, delta=1.0)
        self.assertAlmostEqual(np.degrees(Rotation.from_matrix(level @ tilted.T).magnitude()), 8, delta=1e-6)

    def test_upside_down_layer_levels_to_nearest_flat_face(self):
        flipped = Rotation.from_euler("x", 175, degrees=True).as_matrix()
        level = level_rotation(flipped)
        self.assertAlmostEqual(abs(level[2, 2]), 1.0, places=9)
        self.assertLess(np.degrees(Rotation.from_matrix(level @ flipped.T).magnitude()), 5.0 + 1e-6)

    def test_flat_is_unchanged_and_tilted_support_normal(self):
        flat = Rotation.from_euler("z", 12, degrees=True).as_matrix()
        self.assertTrue(np.allclose(level_rotation(flat), flat))
        normal = Rotation.from_euler("y", 4, degrees=True).as_matrix()[:, 2]
        self.assertTrue(np.allclose(level_rotation(flat, normal)[:, 2], normal, atol=1e-9))


class BlendTest(unittest.TestCase):
    def test_endpoints_midpoint_and_clamp(self):
        R0 = np.eye(3)
        R1 = Rotation.from_euler("x", 10, degrees=True).as_matrix()
        p0, p1 = np.zeros(3), np.array([0.012, -0.004, 0.001])
        for fraction, expected in ((-1, 0.0), (0, 0.0), (0.5, 0.5), (1, 1.0), (3, 1.0)):
            p, R = layer_realign_pose(p0, R0, p1, R1, fraction)
            self.assertTrue(np.allclose(p, p1 * expected))
            angle = np.degrees(Rotation.from_matrix(R).magnitude())
            self.assertAlmostEqual(angle, 10 * expected, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
