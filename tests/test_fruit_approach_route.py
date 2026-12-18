"""Rejected approach previews must not leak commanded state into live execution."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cooke.tasks.fruit_skewer.skills import FruitHuman
from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import grasp_search
from cooke.tasks.fruit_skewer import motion_settings


class PreviewBody:
    def __init__(self):
        self.T = np.eye(4)
        self.points = {"l": np.array([.2, .1, .2]), "r": np.array([.2, -.1, .2])}
        self.ik = SimpleNamespace(set_base=lambda base: None)
        self.names = ["arm"]

    def save(self):
        return copy.deepcopy(self.points)

    def restore(self, saved):
        self.points = saved

    def pinch(self, side):
        return self.points[side].copy()


class ApproachPreviewTests(unittest.TestCase):
    def test_refusal_hold_does_not_run_legacy_release_motion(self):
        h = object.__new__(FruitHuman)
        h.attached = {"kiwi_3": ("r",), "skewer_3": ("l",)}
        original = dict(h.attached)
        h.data = SimpleNamespace(time=12.)
        with patch.object(motion_settings, "HOLD_ON_FAILURE", True), \
                patch.object(fs.sk.HumanMotionController, "block") as block, \
                patch.object(FruitHuman, "_finish") as finish, \
                patch.object(FruitHuman, "_move") as move:
            h.block("predicted collision")
        block.assert_called_once_with("predicted collision", None)
        finish.assert_called_once_with(12.)
        move.assert_not_called()
        self.assertEqual(h.attached, original)

    def human(self, fail=False):
        body = PreviewBody()
        h = SimpleNamespace(body=body, frame=SimpleNamespace(world_point=lambda p: p.copy(),
                                                            point=lambda p: p.copy(),
                                                            rotation=lambda r: r.copy(),
                                                            world_rotation=lambda r: r.copy()),
                            natural=SimpleNamespace(bowl_grasps={"l": (np.eye(3), .5)},
                                                    pending=None, refused=0),
                            fruit_scene=SimpleNamespace(on=lambda name: []),
                            phase_name="the kiwi: directly above", fruit_motion_diagnostics=[])
        starts = []

        def move(by_hand, objects):
            starts.append(body.save())
            for side, axes in by_hand.items():
                body.points[side] = np.array([axes[a] for a in "xyz"])
            h.natural.pending = (np.zeros((2, 3)), None)
            h.natural.refused = int(fail)
            if fail:
                return None, None, "unreachable"
            return [[0.], [1.]], [], "accepted"

        h._move = move
        return h, starts

    def test_turn_preview_restores_failed_routes_and_keeps_requested_rotation_on_success(self):
        h, starts = self.human()
        h.phase_name = "turn the skewer toward the fruit"
        requested = np.diag([-1., -1., 1.])
        h.natural.bowl_grasps["l"] = (requested, .5)
        initial = h.body.save()
        with patch.object(grasp_search, "actual_wrist", return_value=np.eye(3)), \
                patch("cooke.tasks.fruit_skewer.grasp_clearance.PinchClearance") as query:
            query.return_value.trajectory_gap.side_effect = [dict(gap_mm=-2), dict(gap_mm=5)]
            result = FruitHuman._clear_fruit_for_skewer_turn(
                h, {"l": dict(x=.2, y=.1, z=.2)}, {}, ("skewer_3", "l"))
        self.assertEqual(len(result[0]), 4)
        np.testing.assert_array_equal(starts[0]["r"], starts[2]["r"])
        np.testing.assert_allclose(h.body.pinch("r"), initial["r"] + [0., 0., .06])
        np.testing.assert_array_equal(h.natural.bowl_grasps["l"][0], requested)
        self.assertFalse(h.fruit_previewing)

    def test_turn_preview_failure_does_not_move_body_or_leave_temporary_rotation(self):
        h, _ = self.human()
        initial = h.body.save()
        requested = np.diag([-1., -1., 1.])
        h.natural.bowl_grasps["l"] = (requested, .5)
        with patch.object(grasp_search, "actual_wrist", return_value=np.eye(3)), \
                patch("cooke.tasks.fruit_skewer.grasp_clearance.PinchClearance") as query:
            query.return_value.trajectory_gap.return_value = dict(gap_mm=-2)
            result = FruitHuman._clear_fruit_for_skewer_turn(
                h, {"l": dict(x=.2, y=.1, z=.2)}, {}, ("skewer_3", "l"))
        self.assertIsNone(result)
        for side in "lr":
            np.testing.assert_array_equal(h.body.pinch(side), initial[side])
        np.testing.assert_array_equal(h.natural.bowl_grasps["l"][0], requested)
        self.assertIsNone(h.natural.pending)

    def run_preview(self, h, gap=5):
        with patch("cooke.tasks.fruit_skewer.grasp_clearance.PinchClearance") as query:
            query.return_value.trajectory_gap.return_value = dict(gap_mm=gap)
            return FruitHuman._clear_skewer_for_approach(h, {"r": dict(x=.3, y=-.1, z=.1)}, {}, ("skewer_3", "l"))

    def detour(self, h, gaps):
        h.natural.bowl_grasps["r"] = (np.eye(3), .6)
        h.objects_h = lambda: {}
        h.fruit_scene.stick = lambda name: (np.zeros(3), np.array([0., -1., 0.]), .1, -.1)
        with patch.object(grasp_search, "actual_wrist", return_value=np.eye(3)), \
                patch("cooke.tasks.fruit_skewer.grasp_clearance.PinchClearance") as query:
            query.return_value.trajectory_gap.side_effect = gaps
            result = fs.preview_thread_tip_detour(h, h.fruit_scene, "r", ("skewer_3", "l"),
                                                  np.array([.3, -.2, .2]), np.diag([-1., -1., 1.]))
        return result, query

    def test_detour_rejected_collision_then_clear_route_restores_all_command_state(self):
        h, starts = self.human()
        initial = h.body.save()
        (route, trials), query = self.detour(h, [dict(gap_mm=-5), dict(gap_mm=2)])
        self.assertEqual(len(trials), 2)
        self.assertEqual(len(starts), 6)
        np.testing.assert_array_equal(starts[0]["r"], starts[3]["r"])
        for hand in "lr":
            np.testing.assert_array_equal(h.body.pinch(hand), initial[hand])
            np.testing.assert_array_equal(h.natural.bowl_grasps[hand][0], np.eye(3))
        self.assertIsNone(h.natural.pending)
        self.assertEqual(h.natural.refused, 0)
        self.assertFalse(h.fruit_previewing)
        self.assertEqual(h.phase_name, "the kiwi: directly above")
        self.assertGreater(np.dot(route["points"][1] - route["points"][2], [0, -1, 0]), .07)
        self.assertTrue(query.return_value.trajectory_gap.call_args.kwargs["check_carried_environment"])

    def test_detour_refuses_unreached_intermediate_waypoint_without_screening_a_shortcut(self):
        h, _ = self.human()
        move = h._move
        def inaccurate(by_hand, objects):
            result = move(by_hand, objects)
            h.body.points["r"][0] += .01
            return result
        h._move = inaccurate
        initial = h.body.save()
        (route, trials), query = self.detour(h, [])
        self.assertIsNone(route)
        self.assertEqual(len(trials), 6)
        query.return_value.trajectory_gap.assert_not_called()
        np.testing.assert_array_equal(h.body.pinch("r"), initial["r"])

    def test_detour_refuses_unmodelled_stance_movement(self):
        h, _ = self.human()
        move = h._move
        def changing_base(by_hand, objects):
            result = move(by_hand, objects)
            h.natural.pending[0][-1, 0] = .01
            return result
        h._move = changing_base
        (route, trials), query = self.detour(h, [])
        self.assertIsNone(route)
        self.assertTrue(all(t["error"] == "detour changed the stance" for t in trials))
        self.assertIsNone(h.natural.pending)
        query.return_value.trajectory_gap.assert_not_called()

    def test_failed_solve_restores_state_before_each_trial_and_on_exit(self):
        h, starts = self.human(fail=True)
        initial = h.body.save()
        self.assertIsNone(self.run_preview(h))
        self.assertEqual(len(starts), 2)
        for saved in [*starts, h.body.points]:
            for side in "lr":
                np.testing.assert_array_equal(saved[side], initial[side])
        self.assertIsNone(h.natural.pending)
        self.assertEqual(h.natural.refused, 0)
        self.assertFalse(h.fruit_previewing)

    def test_clear_route_keeps_generated_endpoint_and_records_single_restore_target(self):
        h, starts = self.human()
        original = h.body.pinch("l")
        frames, events, _ = self.run_preview(h)
        self.assertEqual(len(frames), 4)
        self.assertEqual(events, [])
        self.assertEqual(len(h.natural.pending[0]), 4)
        np.testing.assert_allclose(h.body.pinch("l"), original - [0, 0, .03])
        np.testing.assert_array_equal(h.fruit_approach_restore, original)
        self.assertIsNone(self.run_preview(h))
        self.assertEqual(len(starts), 2)

    def test_rejected_native_paths_restore_both_generated_segments(self):
        h, starts = self.human()
        initial = h.body.save()
        self.assertIsNone(self.run_preview(h, gap=-1))
        self.assertEqual(len(starts), 4)
        for side in "lr":
            np.testing.assert_array_equal(h.body.pinch(side), initial[side])
        self.assertIsNone(h.natural.pending)
        self.assertFalse(hasattr(h, "fruit_approach_restore"))
