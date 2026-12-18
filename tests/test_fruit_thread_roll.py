"""A wrist-roll alternative must preserve channel alignment and the held offset."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import grasp_search
from cooke.tasks.fruit_skewer import motion_settings


class ThreadRollTests(unittest.TestCase):
    def test_roll_preserves_aligned_channel_and_rigid_grasp(self):
        rotation = Rotation.from_euler('xyz', [.3, -.2, .6]).as_matrix()
        channel_local = np.array([1., 0., 0.])
        axis = rotation @ channel_local
        local_offset = np.array([.006, -.01, -.02])
        offset = rotation @ local_offset
        for angle in (-45., -30., -15., 0., 15., 30., 45.):
            rolled, translated = fs.rolled_thread_frame(rotation, offset, axis, angle)
            np.testing.assert_allclose(rolled @ channel_local, axis, atol=1e-12)
            np.testing.assert_allclose(rolled @ local_offset, translated, atol=1e-12)
            np.testing.assert_allclose(rolled.T @ rolled, np.eye(3), atol=1e-12)
            np.testing.assert_array_equal(offset, rotation @ local_offset)

    def test_execution_uses_the_same_roll_as_planning(self):
        current = Rotation.from_euler('xyz', [.1, -.3, .2]).as_matrix()
        channel = current @ [1., 0., 0.]
        axis = np.array([.1, .97, .2]); axis /= np.linalg.norm(axis)
        opposition = np.array([0., 1., 0.])
        h = SimpleNamespace(natural=SimpleNamespace(
            bowl_grasps={'r': (current, .6)},
            index_pinches={'r': SimpleNamespace(at=lambda closure: (None, opposition, None))}))
        scene = SimpleNamespace(plug_pose=lambda p: (np.zeros(3), channel),
                                stick=lambda s: (np.zeros(3), axis, .2, -.1))
        with patch.object(motion_settings, 'POSE', True), patch.object(grasp_search, 'actual_wrist', return_value=current):
            base, yaw = fs.thread_wrist_rotation(current, opposition, channel, axis, 20.)
            expected, _ = fs.rolled_thread_frame(base, np.zeros(3), axis, -30.)
            actual, actual_yaw = fs.turn_to_stick(scene, h, 'r', 'grape_red_3', 'skewer_3', 20., -30.)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        self.assertEqual(actual_yaw, yaw)


if __name__ == '__main__':
    unittest.main()
