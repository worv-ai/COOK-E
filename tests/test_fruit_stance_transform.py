"""World obstacle checks must use the arm at the proposed body stance."""
import math
from types import SimpleNamespace
import unittest

import numpy as np

from cooke.tasks.fruit_skewer import skills as fs
from cooke.human.scripted_human import HumanFrame


class StanceTransformTests(unittest.TestCase):
    def test_reach_priority_accounts_for_forward_step_and_working_shoulder(self):
        target = np.array([.6, -.127, 1.])
        self.assertAlmostEqual(fs.stance_reach_distance([0., 0., 0.], target, 'r'), .6)
        self.assertAlmostEqual(fs.stance_reach_distance([.1, 0., 0.], target, 'r'), .5)
        self.assertGreater(fs.stance_reach_distance([0., 0., 0.], target, 'l'), .6)
        self.assertAlmostEqual(fs.stance_reach_distance([0., 0., math.pi/2], [.127, .6], 'r'), .6)

    def human(self):
        return SimpleNamespace(frame=HumanFrame([1.2, -0.3], 0.4, -0.9),
                               natural=SimpleNamespace(stance=lambda: np.array([0.1, 0.7, -math.pi/2])))

    def test_requested_turns_explore_both_directions_on_either_side(self):
        home = np.array([0., .7, -math.pi / 2])
        h = SimpleNamespace(natural=SimpleNamespace(
            home=home, stance=lambda: home.copy(),
            d=SimpleNamespace(table=(.9, .5)), stance_ok=lambda goal: True))
        for x in (-.3, .3):
            target = np.array([x, .15, .95])
            positive = fs.walk_stance(h, target, 'r', snap=False, turn_deg=20.)
            negative = fs.walk_stance(h, target, 'r', snap=False, turn_deg=-20.)
            self.assertIsNotNone(positive)
            self.assertIsNotNone(negative)
            self.assertAlmostEqual(positive[2] - home[2], -(negative[2] - home[2]))
            self.assertAlmostEqual(abs(positive[2] - negative[2]), math.radians(40.))
            self.assertEqual(np.sign(positive[2] - home[2]), np.sign(x))

    def test_stationary_stance_preserves_world_point(self):
        h = self.human()
        point = np.array([0.6, 0.2, 0.15])
        np.testing.assert_allclose(fs.point_after_stance(h, point, h.natural.stance()), point, atol=1e-12)

    def test_future_arm_position_inverts_virtual_probe_transform(self):
        h = self.human()
        goal = np.array([0.45, 0.82, -0.8])
        actual_future = np.array([1.7, -0.15, 0.25])
        virtual, _ = fs.probe_from(h, 'r', actual_future, np.eye(3), goal)
        np.testing.assert_allclose(fs.point_after_stance(h, virtual, goal), actual_future, atol=1e-12)

    def test_turn_rotates_forearm_about_pelvis_not_world_origin(self):
        h = self.human()
        start = h.natural.stance()
        point = h.frame.world_point(np.r_[start[:2] + [0.2, 0.0], 1.1])
        goal = start + [0.3, -0.1, math.pi/2]
        actual = h.frame.point(fs.point_after_stance(h, point, goal))
        np.testing.assert_allclose(actual, np.r_[goal[:2] + [0.0, 0.2], 1.1], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
