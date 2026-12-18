"""SERVE_STEP_TO_SPOT (a two-Qwen silent run, seed 9): after a fallback serve of a skewer found no natural reach,
the next fallback walks toward his hand's point at the first clear spot, not toward the freest fixed lane. No scene."""

import math
import types
import unittest
from unittest import mock

import numpy as np

from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import motion_settings


class ServeStepToSpotTests(unittest.TestCase):
    def test_only_a_failed_fallback_of_the_same_skewer_counts(self):
        h = types.SimpleNamespace()
        with mock.patch.object(motion_settings, "SERVE_STEP_TO_SPOT", True):
            self.assertFalse(fs.fallback_missed(h, "skewer_3"))
            fs.note_fallback_miss(h, "skewer_3")
            self.assertTrue(fs.fallback_missed(h, "skewer_3"))
            self.assertFalse(fs.fallback_missed(h, "skewer_2"))
            fs.note_fallback_miss(h, "skewer_3")
            self.assertEqual(h.serve_fallback_misses, {"skewer_3": 2})

    def test_switch_off_keeps_the_old_fallback(self):
        h = types.SimpleNamespace(serve_fallback_misses={"skewer_3": 4})
        with mock.patch.object(motion_settings, "SERVE_STEP_TO_SPOT", False):
            self.assertFalse(fs.fallback_missed(h, "skewer_3"))

    def test_hand_point_is_the_spot_minus_the_turned_middle_offset(self):
        centre, axis, pinch = np.array([0.40, -0.15, 0.30]), np.array([1.0, 0.0, 0.0]), np.array([0.30, -0.15, 0.30])
        spot = np.array([0.54, -0.135])
        hand = fs.serve_hand_point(spot, centre, axis, pinch, -100.0)
        yaw = math.radians(-100.0)
        np.testing.assert_allclose(hand, spot - 0.10 * np.array([math.cos(yaw), math.sin(yaw)]), atol=1e-9)
        self.assertAlmostEqual(float(hand[1] - spot[1]), 0.0985, places=3)

    def test_hand_point_does_not_depend_on_the_hold_yaw(self):
        spot = np.array([0.54, -0.135])
        a = fs.serve_hand_point(spot, [0.4, 0.0, 0.3], [1.0, 0.0, 0.0], [0.3, 0.0, 0.3], -100.0)
        b = fs.serve_hand_point(spot, [0.3, 0.1, 0.3], [0.0, 1.0, 0.0], [0.3, 0.0, 0.3], -100.0)
        np.testing.assert_allclose(a, b, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
