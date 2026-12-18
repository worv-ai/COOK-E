"""Natural-motion retiming must share the preview and execution clock."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from cooke.human.scripted_human import IK_DT, ScriptedPickPlaceHuman
from cooke.human.human_skills import HumanTaskExecutor


class PlaybackTests(unittest.TestCase):
    def test_retiming_preserves_waypoints_and_grip_clock(self):
        h = ScriptedPickPlaceHuman.__new__(ScriptedPickPlaceHuman)
        h.natural = SimpleNamespace(on_play=Mock(), advance=Mock(), playing=None)
        h.body = SimpleNamespace(names=["arm"], held={"l": None, "r": None}, engaged={"l": None, "r": None})
        h.target = np.array([0.0])
        h.hold_base, h.hold_legs, h.leg_names = np.zeros(3), np.zeros(0), []
        frames = [np.array([1.0]), np.array([2.0]), np.array([3.0])]
        h._play(0.0, frames, [], "moving")
        self.assertEqual(h.play_dt, IK_DT / h.motion_rate)
        np.testing.assert_array_equal(h.frames, frames)
        t = h.play_dt * 1.5
        preview = h.preview(t)
        h._advance(t)
        self.assertAlmostEqual(preview["arm"], 1.5)
        self.assertAlmostEqual(h.target[0], preview["arm"])
        h.natural.advance.assert_called_once_with(1.5)

        executor = HumanTaskExecutor.__new__(HumanTaskExecutor)
        executor.human, executor.pnp_replay = h, None
        executor.preview = lambda t: t
        times = executor.reservation_preview(0.0, 0.01)
        self.assertIn(len(frames) * h.play_dt, times)

        h._play(1.0, frames, [(2, "attach", "l", "item")], "gripping")
        self.assertEqual(h.play_dt, IK_DT)
        self.assertEqual(h.frame_interval("moving", h.events), IK_DT)
        h.natural = None
        self.assertEqual(h.frame_interval("moving"), IK_DT)


if __name__ == "__main__":
    unittest.main()
