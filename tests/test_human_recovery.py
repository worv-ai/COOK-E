"""Recovery must respect ownership and only use empty temporary support."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from cooke.human.human_recovery import SkillRecovery


class RecoveryGuardsTest(unittest.TestCase):
    def test_partner_access_wait_preserves_continuation_without_spending_retry_budget(self):
        for ownership in ("holder", "touch", "reservation"):
            with self.subTest(ownership=ownership):
                r, _ = self.controller()
                h = self.inspection_human(r)
                continuation = dict(kind="steps", name="bound pickup", steps=[object()])
                h.queue = [continuation]
                r.scene.engine.observe = Mock()
                if ownership == "holder":
                    r.scene.engine.state["holders"]["target"] = ("robot", "left")
                elif ownership == "touch":
                    r.scene.finger_touch = lambda _: True
                else:
                    r.scene.reserved_items.add("target")
                r.inspect(h)
                wait, guard, tail = h.queue
                self.assertIs(tail, continuation)
                self.assertEqual(wait["activity"], "wait")
                self.assertEqual(wait["wait_reason"], "partner_release")
                self.assertFalse(wait["until"](h))
                from cooke.human.human_skills import HumanTaskExecutor

                skills = object.__new__(HumanTaskExecutor)
                skills.human, skills.pnp_replay, skills.pending_pnp_fallback = h, None, None
                skills.current = dict(task=r.task, info=r.info, execution_id="bound execution")
                h.state, h.phase_name, h.frames, h.blocked_reason = "idle", wait["name"], [], None
                activity = skills.activity()
                self.assertEqual((activity["category"], activity["wait_reason"]), ("wait", "partner_release"))
                self.assertEqual(activity["execution_id"], "bound execution")
                r.progress.advance(30, waiting=True)
                self.assertEqual(r.progress.attempts, 0)
                self.assertEqual(r.progress.active_s, 0)
                r.scene.engine.state["holders"].clear()
                r.scene.finger_touch = lambda _: False
                r.scene.reserved_items.clear()
                self.assertTrue(wait["until"](h))
                h.queue = [tail]
                r.obstructions = lambda _: []
                guard["fn"](h)
                self.assertEqual(h.queue, [continuation])
                self.assertEqual(h.allowed, {"target"})
                self.assertEqual(r.events[0]["branch"], "wait_for_partner")

    def test_blocker_retry_retains_parent_and_preserves_held_grasp(self):
        r, _ = self.controller()
        h = self.retry_human(r)
        r.moving_blocker, r._clear_xy, r._clear_tail = "cover", np.zeros(2), ["parent motion"]
        r.clear_phases = Mock(return_value=["clear blocker"])
        self.assertTrue(r.retry(h, "actual hand arrival timeout", 2))
        self.assertIsNone(r.moving_blocker)
        self.assertEqual(h.queue[0]["name"], "inspect skill recovery")
        self.assertEqual(h.queue[1:], ["parent motion"])
        r.clear_phases.assert_not_called()
        r.moving_blocker = "cover"
        held = {"cover": ("r", None, None)}
        h.attached = held
        self.assertTrue(r.retry(h, "actual hand arrival timeout", 3))
        self.assertEqual(h.queue, ["clear blocker", "parent motion"])
        self.assertIs(h.attached, held)
        self.assertEqual(h.allowed, {"cover"})
        self.assertFalse(r.retry(h, "arrival timeout", 4))

    def test_partner_completed_quantity_cancels_stale_clearance(self):
        r, _ = self.controller()
        h = self.retry_human(r)
        r.scene.engine.observe = Mock()
        r.scene.engine.start_evaluation = Mock(
            return_value=NS(missing=(("quantity_available", r.task),), snapshot_id="fresh")
        )
        r.moving_blocker = "cover"
        r.clear_phases = Mock(side_effect=AssertionError("do not remove partner's work"))
        self.assertTrue(r.retry(h, "arrival timeout", 2))
        self.assertEqual(h.queue, [])
        self.assertIsNone(r.moving_blocker)
        self.assertIn("superseded", r.info)
        self.assertEqual(r.events[-1]["snapshot_id"], "fresh")
        r.info.pop("superseded")
        r.scene.engine.start_evaluation.return_value.missing = (("assembly_open",),)
        self.assertFalse(r.no_longer_needed(h))
        self.assertNotIn("superseded", r.info)

    def test_own_unsettled_release_keeps_bound_completion(self):
        r, _ = self.controller()
        h = self.retry_human(r)
        r.scene.engine.observe = Mock()
        r.scene.engine.state["sandwich"] = dict(stack=["target"], settled_stack=[])
        r.scene.engine.start_evaluation = Mock(
            return_value=NS(missing=(("quantity_available", r.task),), snapshot_id="fresh")
        )
        evaluation = NS(satisfied=False, missing=(("inside", "target"),), unknown=())
        r.scene.engine.task_evaluation = Mock(return_value=evaluation)
        r.make_phases = Mock(return_value=["regrasp"])
        self.assertFalse(r.no_longer_needed(h))
        self.assertTrue(r.retry(h, "withdraw unreachable", 2))
        self.assertNotIn("superseded", r.info)
        self.assertEqual(r.progress.action, "await_settling")
        self.assertEqual(len(h.queue), 1)
        wait = h.queue[0]
        self.assertEqual(wait["kind"], "hold")
        self.assertEqual(wait["activity"], "wait")
        self.assertEqual(wait["timeout"], 0.5)
        self.assertFalse(wait["until"](h))
        evaluation.satisfied = True
        self.assertTrue(wait["until"](h))
        self.assertEqual(r.progress.attempts, 1)
        evaluation.satisfied = False
        self.assertIsNone(h.failed)
        r.make_phases.assert_not_called()
        r.scene.engine.task_evaluation.assert_called_with(r.task, r.info)
        self.assertFalse(evaluation.satisfied)
        r.scene.engine.state["sandwich"] = dict(stack=[])
        r.scene.engine.start_evaluation.return_value.missing = ()
        self.assertTrue(r.retry(h, "did not reach the task goal", 3))
        self.assertEqual(r.progress.action, "reobserve_and_regrasp")
        r.make_phases.assert_called_once()

    def test_queued_clearance_rechecks_object_role(self):
        r, _ = self.controller()
        h = self.retry_human(r)
        r.scene.engine.observe = Mock()
        r.scene.engine.state["sandwich"] = {"stack": ["cover"]}
        r.moving_blocker, r._clear_tail = "cover", ["parent motion"]
        r.clearance_guard(h, "cover")
        self.assertIsNone(r.moving_blocker)
        self.assertEqual(h.queue[0]["name"], "inspect skill recovery")
        self.assertEqual(h.queue[1:], ["parent motion"])

    def retry_human(self, recovery):
        h = recovery.human
        h.grab_points = {}
        h.natural = NS(bowl_grasps={})
        h.sync_pose = Mock()
        return h

    def test_fixture_retry_needs_no_grasp_and_preserves_contact_target(self):
        r, _ = self.controller()
        contact = dict(joints=["lever"], hands=["r"])
        make = lambda: [dict(kind="steps", contact_targets=contact, steps=["press"])]
        info = dict(joint=7, half="a", contact_targets=contact)
        r = SkillRecovery(r.scene, r.human, "PressToasterLever", info, make, make)
        h = self.retry_human(r)
        r.inspect(h)
        self.assertIsNone(r.item)
        self.assertTrue(r.retry(h, "target unreachable", 2))
        self.assertEqual(h.allowed, set())
        self.assertEqual(h.queue[1]["contact_targets"], contact)
        h.queue[1]["steps"].clear()
        self.assertTrue(r.retry(h, "arrival timeout", 3))
        self.assertEqual(h.queue[1]["steps"], ["press"])
        self.assertFalse(r.retry(h, "arrival timeout", 4))

    def test_cut_recovers_knife_and_serve_recovers_top_handle(self):
        for task, info in (
            ("CutTomato", dict(item="tomato", knife="target")),
            ("ServeSandwich", dict(item="bottom", grasp="target")),
        ):
            with self.subTest(task=task):
                r, _ = self.controller()
                retake, held = Mock(return_value=["retake"]), Mock(return_value=["held"])
                r = SkillRecovery(r.scene, r.human, task, info, retake, held)
                h = self.retry_human(r)
                self.assertEqual(r.item, "target")
                self.assertTrue(r.retry(h, "actual hand arrival timeout", 1))
                retake.assert_called_once()
                h.attached = {"target": ("r", None, None)}
                self.assertTrue(r.retry(h, "target unreachable", 2))
                held.assert_called_once()
                self.assertEqual(h.queue, ["held"])

    def test_completed_task_only_retracts_empty_hands(self):
        r, _ = self.controller()
        h = self.retry_human(r)
        r.scene.engine.task_evaluation = Mock(return_value=NS(satisfied=True))
        r.make_phases = Mock(side_effect=AssertionError("must not pick again"))
        self.assertTrue(r.retry(h, "retreat unreachable", 1))
        self.assertEqual(h.queue, [])
        self.assertEqual(r.progress.action, "return_empty_hands")

    def test_continuation_rejection_is_logged_without_crashing(self):
        from cooke.human.human_skills import SkillError

        r, _ = self.controller()
        h = self.retry_human(r)
        r.make_phases = Mock(side_effect=SkillError("bound sandwich separated"))
        self.assertFalse(r.retry(h, "arrival timeout", 1))
        self.assertEqual(r.progress.status, "failed")
        self.assertEqual(r.events[-1]["reason"], "bound sandwich separated")

    def test_handover_permission_does_not_override_peer_reservation(self):
        r, _ = self.controller()
        r.scene.engine.state["holders"]["target"] = ("robot", "left")
        r.scene.finger_touch = lambda _: True
        r.handover = lambda: True
        self.assertIsNone(r.available("target"))
        r.scene.reserved_items.add("target")
        self.assertIn("reserved", r.available("target"))
        r.scene.reserved_items.clear()
        r.handover = lambda: False
        self.assertIn("held", r.available("target"))

    @staticmethod
    def inspection_human(r):
        h = r.human
        h.natural = NS(side_for=lambda *args: "r")
        h.objects_h = lambda: {}
        h.frame = NS(world_point=lambda p: p)
        h.body = NS(pinch=lambda side: np.zeros(3))
        h.queue = []
        return h

    def test_nested_clear_returns_to_parent_recovery_and_keeps_clock_running(self):
        for parent in (None, "reobserve_and_regrasp", "pick_fallen_bread"):
            with self.subTest(parent=parent):
                r, boxes = self.controller()
                h = self.inspection_human(r)
                r.scene.engine.observe = Mock()
                r.scene.engine.task_evaluation = Mock(return_value=NS(satisfied=True))
                r.above = lambda *args, **kw: [] if r.cleared else ["top"]
                r.parking = lambda *args, **kw: np.array([-0.12, 0.05])
                if parent:
                    r.progress.begin(parent, "original failure", retry=parent == "reobserve_and_regrasp")
                    r.progress.advance(1)
                with (
                    patch("cooke.human.bowl_skill_motion.bowl_pick", return_value=[]),
                    patch("cooke.human.bowl_skill_motion.bowl_place", return_value=[]),
                ):
                    r.inspect(h)
                    r.progress.advance(2)
                    boxes["top"] = ([-0.14, 0.03, 0.001], [-0.10, 0.07, 0.005])
                    h.queue[1]["fn"](h)
                    r.inspect(h)
                if parent:
                    self.assertEqual(r.progress.action, parent)
                    self.assertEqual(r.progress.status, "recovering")
                    self.assertEqual(r.progress.reason, "original failure")
                    r.progress.advance(87)
                    self.assertEqual(r.progress.status, "exhausted")
                else:
                    self.assertEqual(r.progress.status, "resolved")
                    r.progress.advance(100)
                    self.assertEqual(r.progress.active_s, 2)

    def test_recognized_lid_is_not_cleared_as_a_destination_obstruction(self):
        r, boxes = self.controller()
        h = self.inspection_human(r)
        boxes.update(
            bottom=([-0.06, -0.06, 0], [0.06, 0.06, 0.02]),
            lid=([-0.06, -0.06, 0.04], [0.06, 0.06, 0.06]),
            target=([0.12, -0.03, 0], [0.18, 0.03, 0.003]),
        )
        r.scene.items = {n: dict(kind="filling" if n == "target" else "bread") for n in ("target", "bottom", "lid")}
        r.scene.engine.state["sandwich"] = dict(bottom="bottom", top="lid", closed=True, stack=["bottom", "lid"])
        r.info["on"] = "bottom"
        with patch("cooke.human.bowl_skill_motion.bowl_pick") as pick:
            r.inspect(h)
            pick.assert_not_called()
        self.assertEqual(h.queue, [])
        self.assertEqual(r.events, [])
        boxes["loose"] = ([-0.02, -0.02, 0.07], [0.02, 0.02, 0.09])
        r.scene.items["loose"] = dict(kind="bread")
        self.assertEqual(r.above("bottom", destination=True), ["loose"])

    def controller(self):
        boxes = {
            "board": ([-0.2, -0.15, -0.02], [0.2, 0.15, 0]),
            "target": ([-0.03, -0.03, 0], [0.03, 0.03, 0.003]),
            "cover": ([-0.04, -0.04, 0.003], [0.04, 0.04, 0.007]),
            "top": ([-0.02, -0.02, 0.007], [0.02, 0.02, 0.011]),
        }
        scene = NS(
            data=NS(time=0),
            board="board",
            plate="board",
            reserved_items=set(),
            items={n: {"kind": "filling"} for n in ("target", "cover", "top")},
            box=lambda n: tuple(np.array(v, float) for v in boxes[n]),
            in_play=lambda n: n in boxes,
            finger_touch=lambda n: False,
            engine=NS(state={"holders": {}}),
        )
        scene.top = lambda n: scene.box(n)[1][2]
        scene.centre = lambda n: sum(scene.box(n)) / 2
        human = NS(attached={})
        return SkillRecovery(scene, human, "PlaceFilling_pickle", {"item": "target"}, lambda: []), boxes

    def test_clear_exposed_cover_first_and_keep_target_separate(self):
        r, _ = self.controller()
        self.assertEqual(r.above("target"), ["top", "cover"])
        xy = r.parking("top")
        self.assertIsNotNone(xy)
        self.assertGreater(np.linalg.norm(xy), 0.07)

    def test_carried_obstruction_is_owned_by_motion_guard_until_released(self):
        r, _ = self.controller()
        h = self.inspection_human(r)
        r.scene.engine.state["holders"] = {"cover": ("person_b", "left"), "top": ("person_b", "left")}
        self.assertEqual(r.obstructions(h), [])
        r.inspect(h)
        self.assertEqual(h.queue, [])
        r.scene.engine.state["holders"] = {}
        self.assertEqual(set(r.obstructions(h)), {"cover", "top"})

    def test_ungraspable_container_above_food_is_reported(self):
        r, boxes = self.controller()
        boxes["bowl"] = ([-0.04, -0.04, 0.012], [0.04, 0.04, 0.08])
        r.info["all_bystanders"] = {"bowl": None}
        self.assertEqual(r.above("target")[0], "bowl")
        with self.assertRaisesRegex(ValueError, "different manipulation skill"):
            r.inspect(self.inspection_human(r))
        self.assertEqual(r.events[-1]["branch"], "needs_help")

    def test_ownership_and_no_free_space_are_not_recovery_success(self):
        r, boxes = self.controller()
        r.scene.reserved_items.add("cover")
        self.assertIn("reserved", r.available("cover"))
        r.scene.reserved_items.clear()
        r.scene.engine.state["holders"]["cover"] = ("robot", "left")
        self.assertIn("held", r.available("cover"))
        boxes["cover"] = ([-0.2, -0.15, 0], [0.2, 0.15, 0.03])
        self.assertIsNone(r.parking("top"))

    def test_recovery_ownership_tracks_live_peer_and_clearing_reservations(self):
        r, _ = self.controller()
        peer = NS(current=dict(task="PlaceFilling_pickle", info=dict(item="cover")))
        r.scene.schedule_peers = [peer]
        self.assertIn("reserved", r.available("cover"))
        peer.current = None
        r.scene.reserved_items = {"cover"}
        self.assertIsNone(r.available("cover"))
        peer.current = dict(task="PlaceFilling_pickle", info=dict(item="target", recovery_item="cover"))
        self.assertIn("reserved", r.available("cover"))
        peer.current = None
        peer.pending_pnp_fallback = ("PlaceFilling_pickle", dict(item="cover"))
        self.assertIn("reserved", r.available("cover"))

    def test_exhausted_budget_never_restarts(self):
        r, _ = self.controller()
        r.progress.attempts = 2
        self.assertFalse(r.retry(r.human, "arrival timeout", 1))
        r.progress.attempts = 0
        r.progress.active_s = 91
        self.assertFalse(r.retry(r.human, "arrival timeout", 91))

    def test_wrong_recipe_is_not_retried_as_a_pose_failure(self):
        r, _ = self.controller()
        self.assertTrue(r.can_retry_effect(NS(satisfied=False, missing=[("inside", "target")], unknown=[])))
        self.assertFalse(
            r.can_retry_effect(
                NS(satisfied=False, missing=[("inside", "target"), ("wanted_toast", "target")], unknown=[])
            )
        )


if __name__ == "__main__":
    unittest.main()
