"""Geometric invariants of the second Human's already-owned rack grasp."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from cooke.tasks.smores.roast_skills import flat_grip_alignment_pose


class RetainedRackGrip(unittest.TestCase):
    def test_rotation_keeps_the_retained_grasp_point(self):
        position, rotation = np.array([.7, .2, .3]), np.eye(3)
        goal = Rotation.from_euler("y", 12, degrees=True).as_matrix()
        for fraction in (0., .25, .5, 1.):
            centre, result = flat_grip_alignment_pose(position, rotation, goal, -.165, -1., fraction)
            np.testing.assert_allclose(centre + result[:, 0] * -.165,
                                       position + rotation[:, 0] * -.165, atol=1e-12)

    def test_floor_clearance_preserves_horizontal_grasp_coordinates(self):
        position, rotation = np.array([.7, .2, .1]), np.eye(3)
        goal = Rotation.from_euler("z", 8, degrees=True).as_matrix()
        centre, result = flat_grip_alignment_pose(position, rotation, goal, -.165, .13, 1.)
        self.assertAlmostEqual(centre[2], .13)
        np.testing.assert_allclose((centre + result[:, 0] * -.165)[:2], [.535, .2], atol=1e-12)

    def test_zero_blend_has_no_pose_jump(self):
        position = np.array([.7, .2, .3])
        rotation = Rotation.from_euler("xyz", [2, 3, 4], degrees=True).as_matrix()
        centre, result = flat_grip_alignment_pose(position, rotation, np.eye(3), -.165, .4, 0.)
        np.testing.assert_allclose(centre, position, atol=1e-12)
        np.testing.assert_allclose(result, rotation, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
