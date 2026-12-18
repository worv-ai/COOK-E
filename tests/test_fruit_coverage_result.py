"""Coverage passes must survive the final settling period."""

import unittest
import os
import signal
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

from scripts.run.fruit_skewer.piece_coverage import (
    clean_episode, piece_outcomes, preserve_on_termination, serving_piece_ids, final_serving_checks,
)
from tests.test_fruit_skewer_skills import FakeScene, FakeHuman, PLATE_BOX
from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import motion_settings


class CoverageResultTests(unittest.TestCase):
    def test_holder_retreat_changes_only_axial_pinch_position(self):
        with patch.object(motion_settings, "HOLDER_HANDLE_RETREAT_M", 0.):
            baseline = fs.holder_grasp_variants((0., 30., 180.))
        with patch.object(motion_settings, "HOLDER_HANDLE_RETREAT_M", .01):
            retreated = fs.holder_grasp_variants((0., 30., 180.))
        for (rotation, point, roll), (old_rotation, old_point, old_roll) in zip(retreated, baseline):
            np.testing.assert_allclose(rotation, old_rotation)
            np.testing.assert_allclose(point - old_point, [-.01, 0., 0.], atol=1e-12)
            self.assertEqual(roll, old_roll)
            self.assertGreater(point[0], 0.)
        np.testing.assert_array_equal(fs.V2_PINCH_IN_SKEWER, [.0153, -.0037, .0076])

    def test_extra_grip_clearance_moves_target_without_reducing_stack_gap(self):
        scene = SimpleNamespace(stick=lambda _: (np.zeros(3), np.array([1., 0., 0.]), .2, -.1),
                                handle=lambda _: (None, None, .01, None, None),
                                half_len=lambda _: .01, on=lambda _: [])
        with patch.object(motion_settings, "NATURAL_SELF_CLEARANCE", True):
            with patch.object(motion_settings, "GRIP_EXTRA_CLEARANCE_M", 0.):
                original = fs.slot_centre(scene, "skewer_3", "kiwi_4", np.zeros(3))
            with patch.object(motion_settings, "GRIP_EXTRA_CLEARANCE_M", .005):
                moved = fs.slot_centre(scene, "skewer_3", "kiwi_4", np.zeros(3))
                self.assertAlmostEqual(moved - original, .005)
                scene.on = lambda _: ["kiwi_4"]
                scene.plug_pose = lambda _: (np.array([moved, 0., 0.]), None)
                next_slot = fs.slot_centre(scene, "skewer_3", "kiwi_1", np.zeros(3))
                self.assertAlmostEqual(next_slot - moved, .02 + fs.STACK_GAP_M + .015)

    def test_serving_halves_cover_every_id_exactly_once(self):
        a, b = serving_piece_ids("a"), serving_piece_ids("b")
        self.assertEqual(len(a), 16)
        self.assertEqual(len(b), 16)
        self.assertFalse(set(a) & set(b))
        self.assertEqual(set(a + b), {f"{kind}_{i}" for kind in
                         ("strawberry", "grape_green", "grape_red", "banana", "pineapple", "melon", "kiwi", "olive_green")
                         for i in range(1, 5)})

    def test_serving_rechecks_earlier_sticks_and_physical_piercing_after_settle(self):
        pieces = serving_piece_ids("a")
        assignments = {f"skewer_{i + 1}": pieces[i * 4:(i + 1) * 4] for i in range(4)}
        pierced = {piece: stick for stick, stack in assignments.items() for piece in stack}
        scene = FakeScene(order=assignments, pierced=pierced, boxes={fs.PLATE: PLATE_BOX},
                          stick_centre=(.63, 0., .01))
        human = FakeHuman()
        self.assertTrue(all(c["ok"] for c in final_serving_checks(scene, human, assignments).values()))
        del scene._pierced[pieces[0]]
        self.assertFalse(final_serving_checks(scene, human, assignments)["skewer_1"]["ok"])
        scene._pierced[pieces[0]] = "skewer_1"
        human.attached = {"skewer_1": ("l",)}
        self.assertFalse(final_serving_checks(scene, human, assignments)["skewer_1"]["ok"])
        self.assertFalse(final_serving_checks(scene, FakeHuman(), {})["skewer_4"]["ok"])

    def test_serving_requires_all24_actions_and_final16_retained(self):
        pieces = serving_piece_ids("a")
        rows = [{"ok": True} for _ in range(24)]
        self.assertTrue(clean_episode(True, pieces, pieces, rows, True, [], expected_rows=24))
        self.assertFalse(clean_episode(True, pieces, pieces, rows[:-1], True, [], expected_rows=24))
        self.assertFalse(clean_episode(True, pieces, pieces[:-1], rows, True, [], expected_rows=24))
        rows[5]["ok"] = False
        self.assertFalse(clean_episode(True, pieces, pieces, rows, True, [], expected_rows=24))

    def test_timeout_signal_runs_finally_and_restores_previous_handler(self):
        previous = signal.getsignal(signal.SIGTERM)
        closed = []
        with self.assertRaises(KeyboardInterrupt), preserve_on_termination():
            try:
                os.kill(os.getpid(), signal.SIGTERM)
            finally:
                closed.append(True)
        self.assertEqual(closed, [True])
        self.assertIs(signal.getsignal(signal.SIGTERM), previous)

    def test_completed_actions_do_not_override_final_loss_or_incomplete_run(self):
        rows = [{"ok": True}, {"ok": True}]
        args = (True, ["kiwi_4"], ["kiwi_4"], rows, True, [])
        self.assertTrue(clean_episode(*args))
        self.assertFalse(clean_episode(False, *args[1:]))
        self.assertFalse(clean_episode(True, ["kiwi_4"], [], rows, True, []))
        self.assertFalse(clean_episode(*args[:4], False, []))
        self.assertFalse(clean_episode(*args[:5], ["arm/skewer"]))

    def test_refusal_stays_unattempted_and_action_success_can_lose_retention(self):
        rows = [dict(requested_piece="kiwi_4", ok=True, t_start=1., result="inserted"),
                dict(candidate_pieces=["kiwi_2"], ok=False, result="no natural pinch")]
        outcomes = piece_outcomes(["kiwi_4", "kiwi_2"], rows, {"kiwi_4"}, [])
        self.assertTrue(outcomes["kiwi_4"]["clean_action"])
        self.assertFalse(outcomes["kiwi_4"]["retained"])
        self.assertFalse(outcomes["kiwi_2"]["executed"])
        self.assertEqual(outcomes["kiwi_2"]["result"], "no natural pinch")


if __name__ == "__main__":
    unittest.main()
