"""Shared held-route boundaries and actual held-volume stance admission."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from test_smores_source_contact import fixture
from cooke.human.human_skills import SkillError
from cooke.tasks.smores.held_route import HeldSegmentRoute
from cooke.tasks.smores.recovery_segments import owned_payload_preview
from cooke.tasks.smores import motion


class HeldRouteBoundaries(unittest.TestCase):
    def test_minor_bundle_selects_lower_measured_overlap_before_path_length(self):
        route = HeldSegmentRoute.__new__(HeldSegmentRoute)
        route.controller = NS(handle=NS(deadline=float("inf")))
        def answer(choice, mode):
            depth = {"short": .0008, "clearer": .0002}[choice["label"]]
            return dict(ok=True, route=dict(candidate=choice["label"], length_m=1.,
                minor_preview=dict(maximum_overlap_m=depth, last_close_s=.1)))
        route.preview = answer
        chosen = HeldSegmentRoute.preview(route, dict(choices=[dict(label="short"), dict(label="clearer")]), "assisted")
        self.assertEqual(chosen["route"]["candidate"], "clearer")

    def test_terminal_block_drops_old_binding_before_any_later_unchecked_motion(self):
        human = object.__new__(motion.SmoresMotionController)
        base = Mock()
        human.natural = NS(_check_path=base)
        human.attached = {"piece": ("l", np.zeros(3), np.eye(3))}
        human._smores_payload_adapter = NS(binding={"previous_task": True})
        human.restore_clamp_pair_position_weight = Mock()
        human.restore_rail_placement_tolerance = Mock()
        human.clear_clamp_support = Mock()
        with patch.object(motion.HumanMotionController, "_start", return_value=None):
            human._start(0.)
        with patch.object(motion.HumanMotionController, "block", return_value=None):
            human.block("fixture terminal refusal", 1.)
        self.assertNotIn("_smores_payload_adapter", human.__dict__)
        human.natural._check_path([], [], None)
        self.assertFalse(base.call_args.kwargs["payload"])
        human.natural._check_path([], [], None, payload=True)
        self.assertTrue(base.call_args.kwargs["payload"])

    def test_private_payload_owner_keeps_body_checks_and_restores_on_exception(self):
        human = object.__new__(motion.SmoresMotionController)
        base = Mock()
        previous_adapter = NS(binding={"original": True})
        human.natural = NS(_check_path=base)
        human.attached = {"piece": ("l", np.zeros(3), np.eye(3))}
        with patch.object(motion.HumanMotionController, "_start", return_value=None):
            human._start(0.)
        with self.assertRaisesRegex(RuntimeError, "fixture"):
            with owned_payload_preview(human):
                human.natural._check_path([], [], None, payload=True)
                base.assert_called_once_with([], [], None, None, payload=False)
                with owned_payload_preview(human):
                    human._smores_payload_adapter = previous_adapter
                    self.assertTrue(human._smores_payload_scratch_owner)
                self.assertTrue(human._smores_payload_scratch_owner)
                self.assertNotIn("_smores_payload_adapter", human.__dict__)
                raise RuntimeError("fixture")
        self.assertNotIn("_smores_payload_scratch_owner", human.__dict__)
        human.natural._check_path([], [], None)
        self.assertFalse(base.call_args.kwargs["payload"])
        human.natural._check_path([], [], None, payload=True)
        self.assertTrue(base.call_args.kwargs["payload"])
        human._smores_payload_adapter = previous_adapter
        with owned_payload_preview(human):
            human._smores_payload_adapter = NS(binding={"nested": True})
        self.assertIs(human._smores_payload_adapter, previous_adapter)

    def test_task_owned_stance_checks_actual_held_volume_without_changing_empty_hand_default(self):
        human = object.__new__(motion.SmoresMotionController)
        base = Mock()
        human.natural, human.attached = NS(_check_path=base), {}
        with patch.object(motion.HumanMotionController, "_start", return_value=None):
            human._start(0.)
            human.natural._check_path([], [], None)
            self.assertFalse(base.call_args.kwargs["payload"])
            human.attached["piece"] = ("l", np.zeros(3), np.eye(3))
            human.natural._check_path([], [], None)
            self.assertFalse(base.call_args.kwargs["payload"])
            human.natural._check_path([], [], None, payload=True)
            self.assertTrue(base.call_args.kwargs["payload"])
            human._start(1.)
            base.reset_mock()
            human.natural._check_path([], [], None, payload=True)
            base.assert_called_once()
            self.assertTrue(base.call_args.kwargs["payload"])

    def test_shared_route_cannot_preview_a_future_capture_or_opening_as_current_held_transport(self):
        f = fixture()
        for event in ("attach", "release"):
            with self.subTest(event=event):
                body = NS(names=[], joints=lambda: np.array([]))
                human = NS(model=f.model, data=f.data, body=body, natural=NS(pending=None), force_side="l",
                           objects_h=lambda: {}, attached={"piece": ("l", np.zeros(3), np.eye(3))})
                human._move = lambda *args: ([np.array([])], [(0, event, "l", "piece")], "fixture")
                def preview(fn, *, prepare=None):
                    try:
                        if prepare:
                            prepare(human)
                        fn(human)
                        return True
                    except SkillError:
                        return False
                human.preview_reach = preview
                route = object.__new__(HeldSegmentRoute)
                route.adapter = NS(binding={})
                route.commands, route.goal, route.grasp = [lambda h: {}], None, human.attached["piece"]
                route.controller = Mock()
                self.assertFalse(route.begin(human))
                route.controller.begin.assert_not_called()
                self.assertIn("piece", human.attached)

    def test_finite_alternatives_keep_original_endpoint_and_use_no_pair_masks(self):
        route = object.__new__(HeldSegmentRoute)
        route.start, route.goal = np.array([0., 0., .1]), np.array([.2, .05, .1])
        route.rotation = route.goal_rotation = np.eye(3)
        candidates = list(route.assisted_candidates({}, []))
        self.assertEqual(len(candidates), 4)
        self.assertEqual({row["leased_pairs"] for row in candidates}, {0})
        for row in candidates:
            np.testing.assert_array_equal(row["waypoints"][-1][0], route.goal)
            np.testing.assert_array_equal(row["waypoints"][-1][1], route.goal_rotation)
        self.assertEqual([row["label"] for row in candidates],
                         [row["label"] for row in route.assisted_candidates({}, [])])

    def test_current_segment_effect_requires_actual_grasp_pose_and_preserved_own_heat_history(self):
        f = fixture()
        human = NS(attached={"piece": ("l", np.zeros(3), np.eye(3))}, hand_geoms={})
        rt = f.adapter.runtime
        rt.actors = [dict(id="0", kind="human", human=human)]
        rt.sessions = NS(state={"rod": {"entry_t": 1.}})
        route = object.__new__(HeldSegmentRoute)
        route.human, route.runtime, route.adapter = human, rt, f.adapter
        route.name, route.grasp = "piece", human.attached["piece"]
        route.skills = NS(rotation=lambda name: f.rotation)
        route.goal, route.goal_rotation = f.position.copy(), f.rotation.copy()
        route.history = {"rod": {"entry_t": 1.}}
        effect = route.native_effect()
        self.assertTrue(effect["motion_ok"])
        self.assertTrue(effect["segment_satisfied"])
        self.assertFalse(effect["task_satisfied"])
        self.assertIn("recipe effect pending", effect["scope"])
        route.goal = f.position+[0., 0., .1]
        self.assertFalse(route.native_effect()["task_satisfied"])
        route.goal = f.position.copy()
        rt.sessions.state["rod"]["entry_t"] = 2.
        self.assertFalse(route.native_effect()["history_preserved"])
        human.attached.clear()
        self.assertFalse(route.native_effect()["motion_ok"])


class HeldRouteContinuation(unittest.TestCase):
    """An H+R PlaceTopCracker of s01: the first executed held route
    could not find its segment because HumanController.begin copies phases."""

    def segment(self):
        from cooke.tasks.smores.recovery_segments import checked_steps
        adapter = NS(skills=NS(call=lambda fn: dict(kind="call", fn=fn)), runtime=NS(), human=NS(), binding={})
        out = checked_steps(adapter, [dict(kind="steps", name="carry ingredient above shared assembly",
                                           steps=[object()])], original_task="PlaceTopCracker", original_item="c")
        descent = dict(kind="call", fn=None, name="descent")
        queue = [dict(p) for p in [*out, descent]][1:]
        return out, queue

    def test_route_finds_its_original_segment_in_a_copied_live_queue(self):
        from cooke.tasks.smores.recovery_segments import held_route_continuation
        out, queue = self.segment()
        self.assertIsNot(queue[0], out[1])
        guard = dict(kind="call", fn=None, name="guard")
        driver = NS(queue=[guard, *queue])
        guards = held_route_continuation(driver, dict(token=out[1]["_smores_segment_token"]))
        self.assertEqual(guards, [guard])
        self.assertEqual([entry.get("name") for entry in driver.queue], ["descent"])

    def test_missing_segment_continues_with_remaining_phases_instead_of_failing(self):
        from cooke.tasks.smores.recovery_segments import held_route_continuation
        out, queue = self.segment()
        events = []
        adapter = NS(runtime=NS(events=events, data=NS(time=57.84)), actor="0")
        driver = NS(queue=queue[1:])
        self.assertEqual(held_route_continuation(driver, dict(token=out[1]["_smores_segment_token"]),
                                                 adapter=adapter, label="carry"), [])
        self.assertEqual([entry.get("name") for entry in driver.queue], ["descent"])
        self.assertEqual(events[-1]["kind"], "human_held_route_continuation_fallback")
        self.assertFalse(events[-1]["goal_credit"])


if __name__ == "__main__":
    unittest.main()
