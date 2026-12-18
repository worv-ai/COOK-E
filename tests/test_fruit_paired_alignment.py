"""Coordinated correction preserves midpoint and limits each hand's motion."""
import unittest
from types import SimpleNamespace

import numpy as np

from cooke.tasks.fruit_skewer.skills import guarded_fruit_phase, paired_alignment_targets


class PairedAlignmentTests(unittest.TestCase):
    def test_approach_guard_requires_a_held_stick_and_excludes_intentional_grip(self):
        h = SimpleNamespace(attached={}, phase_name="the skewer: directly above")
        self.assertFalse(guarded_fruit_phase(h))
        h.attached = {"skewer_3": ("l",)}
        for phase in ("the melon: raise toward it", "the melon: directly above", "the melon: align above"):
            h.phase_name = phase
            self.assertTrue(guarded_fruit_phase(h))
        for phase in ("the melon: straight down", "the melon: thumb and index pinch"):
            h.phase_name = phase
            self.assertFalse(guarded_fruit_phase(h))

    def check_targets(self, error):
        turn = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        origin = np.array([.4, -.2, .1])
        starts = {"r": np.array([.2, .1, .3]), "l": np.array([-.1, .2, .3])}
        h = SimpleNamespace(body=SimpleNamespace(pinch=lambda side: starts[side]),
                            frame=SimpleNamespace(world_point=lambda p: turn @ p + origin,
                                                  point=lambda p: turn.T @ (p - origin)))
        result = paired_alignment_targets(h, "r", error)
        changes = {s: turn @ (np.array([result[s][a] for a in "xyz"]) - starts[s]) for s in "lr"}
        np.testing.assert_allclose(changes["l"] + changes["r"], 0., atol=1e-12)
        for delta in changes.values():
            self.assertLessEqual(np.linalg.norm(delta), .006 + 1e-12)
        return changes

    def test_small_world_error_is_shared_across_rotated_body_frame(self):
        error = np.array([.01, -.004, .003])
        changes = self.check_targets(error)
        np.testing.assert_allclose(changes["r"] - changes["l"], .6 * error, atol=1e-12)

    def test_large_error_is_bounded_and_zero_error_keeps_both_hands(self):
        changes = self.check_targets(np.array([.1, 0., 0.]))
        self.assertAlmostEqual(np.linalg.norm(changes["r"]), .006)
        for delta in self.check_targets(np.zeros(3)).values():
            np.testing.assert_allclose(delta, 0., atol=1e-12)

    def test_repeated_feedback_overcomes_solver_bias_and_bounds_unreachable_demand(self):
        reached = {s: np.zeros(3) for s in "lr"}
        h = SimpleNamespace(body=SimpleNamespace(pinch=lambda s: reached[s]),
                            frame=SimpleNamespace(world_point=lambda p: p.copy(), point=lambda p: p.copy()))
        previous = {}
        target_error = np.array([.008, 0., 0.])
        for _ in range(20):
            error = target_error - (reached["r"] - reached["l"])
            targets = paired_alignment_targets(h, "r", error, previous)
            for hand, sign in (("r", 1.), ("l", -1.)):
                reached[hand] = np.array([targets[hand][a] for a in "xyz"]) - sign * np.array([.002, 0., 0.])
        self.assertLess(np.linalg.norm(target_error - (reached["r"] - reached["l"])), .0001)
        for _ in range(100):
            paired_alignment_targets(h, "r", np.array([1., 0., 0.]), previous)
        for hand in "lr":
            self.assertLessEqual(np.linalg.norm(previous[hand] - reached[hand]), .012 + 1e-12)
