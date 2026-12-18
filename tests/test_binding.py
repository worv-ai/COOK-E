"""Fallback revalidates its original item and current peer reservations."""

import ast
import os
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from cooke.human.natural_human import NaturalMotion
from cooke.human import human_skills
from cooke.tasks.sandwich import skills as sandwich_skills
from cooke.human import skill_geometry
from cooke.tasks import state_rules
from cooke.human import human_schedule
from cooke.human.human_agent import HumanAgent
from cooke.tasks.state_base import StateBase


class PickBindingTest(unittest.TestCase):
    def test_failed_candidate_query_restores_grasp_and_slot_state(self):
        skills = object.__new__(human_skills.HumanTaskExecutor)
        skills.human = NS(grab_points={"old": "anchor"}, group={"old": ["group"]})
        skills.scene = NS()
        skills.tasks = {"candidate": ""}

        def plan(task, scene, human):
            human.grab_points["new"] = "temporary"
            human.group.clear()
            scene.last_slot_xy = [1, 2]
            raise human_skills.SkillError("occupied")

        with patch.object(sandwich_skills, "plan", side_effect=plan):
            self.assertEqual(skills.available(), {"candidate": "occupied"})
        self.assertEqual(skills.human.grab_points, {"old": "anchor"})
        self.assertEqual(skills.human.group, {"old": ["group"]})
        self.assertFalse(hasattr(skills.scene, "last_slot_xy"))

    def test_stack_height_excludes_carried_food(self):
        scene = NS(
            engine=NS(state={"holders": {"top_bread": ("person", "right"), "bottle": ("robot", "left")}}),
            top=lambda name: {"bottom": 0.02, "turkey": 0.05, "top_bread": 0.14, "bottle": 0.30}[name],
        )
        with patch.object(skill_geometry, "stack", return_value=["turkey", "top_bread", "bottle"]):
            self.assertEqual(human_skills.stack_top(scene, "bottom"), 0.05)

    def test_opening_does_not_change_grasp_between_down_reach_and_close(self):
        target = np.array([0.728093, -0.453498, 0.201744])
        human = NS(frame=NS(point=lambda point: point), objects_h=lambda: {"bread_3": target})
        natural = object.__new__(NaturalMotion)
        natural.d = human
        natural.kind, natural.item, natural.upright, natural.width = {}, {}, {}, {}
        natural.item["l"] = None
        natural.carried_grasps = {}
        natural.extents = Mock(return_value=np.array([0.1272, 0.0326, 0.1267]))
        natural.shoulder_distance = Mock(return_value=0.566)
        natural.side_for = Mock(return_value="l")
        human.natural = natural
        steps = human_skills.pick_steps("bread_3", lambda: target, "take toast")[0]["steps"]

        over = steps[0](human)["l"]
        self.assertEqual(natural.kind["l"], "side")
        self.assertEqual(over["gripper"], 1.0)
        natural.item["l"] = None
        down = steps[1](human)["l"]
        self.assertEqual(natural.item["l"], "bread_3")
        self.assertEqual(natural.kind["l"], "side")
        self.assertEqual(down, dict(zip(("x", "y", "z"), target)))
        classified = natural.extents.call_count
        self.assertEqual(steps[2](human), {"l": {"gripper": 0.0}})
        self.assertEqual(natural.kind["l"], "side")
        self.assertEqual(natural.extents.call_count, classified)
        natural.side_for.assert_called_once()


def fallback_class(planner, method_name="start_pending_pnp_fallback"):
    path = Path("cooke/human/human_skills.py")
    tree = ast.parse(path.read_text())
    source = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "HumanTaskExecutor")
    methods = [
        node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in (method_name, "pending_plan")
    ]
    klass = ast.ClassDef(name="Skills", bases=[], keywords=[], decorator_list=[], body=methods)
    namespace = dict(
        plan=planner,
        SkillError=ValueError,
        os=os,
        skill_contract=state_rules.skill_contract,
        __package__="fallback_probe",
    )
    exec(compile(ast.fix_missing_locations(ast.Module(body=[klass], type_ignores=[])), str(path), "exec"), namespace)
    namespace["Skills"].adapter = NS(plan=planner)
    return namespace["Skills"]


class FallbackBindingTest(unittest.TestCase):
    def setUp(self):
        self.planner = Mock()
        self.skills = fallback_class(self.planner)()
        self.skills.current = None
        self.skills.pending_pnp_fallback = ("ToastBread_brown", dict(item="bread", slot={"centre": [0.0, 0.0]}))
        self.skills.human = NS(attached={}, grab_points={"old": "anchor"}, group={"old": ["group"]})
        self.skills.scene = NS(schedule_peers=[], reserved_items={"stale"}, reserved_slots={"stale"})
        self.skills._start_original_recipe = Mock(return_value=None)
        self.patch = patch.dict(
            "sys.modules", {"fallback_probe.state_rules": state_rules, "fallback_probe.human_schedule": human_schedule}
        )
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_same_item_gets_current_slot_and_plan_side_effects_are_restored(self):
        current = dict(item="bread", slot={"centre": [1.0, 2.0]})

        def plan(task, scene, human, item):
            self.assertEqual(item, "bread")
            self.assertEqual(scene.reserved_items, set())
            human.grab_points["new"] = "temporary"
            human.group["new"] = ["temporary"]
            scene.last_slot_xy = [1.0, 2.0]
            return [], current

        self.planner.side_effect = plan
        self.assertIsNone(self.skills.start_pending_pnp_fallback())
        self.skills._start_original_recipe.assert_called_once_with("ToastBread_brown", current)
        self.assertEqual(self.skills.human.grab_points, {"old": "anchor"})
        self.assertEqual(self.skills.human.group, {"old": ["group"]})
        self.assertEqual(self.skills.scene.reserved_items, {"stale"})
        self.assertFalse(hasattr(self.skills.scene, "last_slot_xy"))

    def test_current_peer_pnp_binding_is_reserved_and_failure_consumes_pending_once(self):
        self.skills.scene.schedule_peers = [
            NS(current=dict(info={"item": "peer"}, recipe_info=dict(item="bread", slot={"centre": [3.0, 4.0]})))
        ]

        def plan(task, scene, human, item):
            self.assertIn(item, scene.reserved_items)
            self.assertIn(state_rules.slot_resource({"centre": [3.0, 4.0]}), scene.reserved_slots)
            human.grab_points["temporary"] = "anchor"
            raise ValueError("original item is reserved")

        self.planner.side_effect = plan
        self.assertIn("original item is reserved", self.skills.start_pending_pnp_fallback())
        self.assertEqual(self.skills.start_pending_pnp_fallback(), "no pending PnP fallback")
        self.skills._start_original_recipe.assert_not_called()
        self.assertEqual(self.skills.human.grab_points, {"old": "anchor"})

    def test_rebinding_to_another_item_is_rejected(self):
        self.planner.return_value = [], dict(item="replacement")
        self.assertIn("original fallback item", self.skills.start_pending_pnp_fallback())
        self.skills._start_original_recipe.assert_not_called()

    def test_blocked_retry_preserves_pending_without_starting_or_changing_hold_state(self):
        self.planner.return_value = [], dict(item="bread", slot={"centre": [1.0, 2.0]})
        check = Mock(return_value="destination is reserved")
        self.assertEqual(self.skills.start_pending_pnp_fallback(start_check=check), "destination is reserved")
        self.assertEqual(self.planner.call_count, 1)
        self.skills._start_original_recipe.assert_not_called()
        self.assertEqual(self.skills.human.attached, {})
        self.assertIsNone(self.skills.current)
        self.assertIsNotNone(self.skills.pending_pnp_fallback)
        self.assertEqual(check.call_count, 1)
        self.assertEqual(self.planner.call_count, 1)

    def test_released_toast_recovers_bound_slice_and_waits_for_current_support(self):
        engine = object.__new__(StateBase)
        engine.profile = dict(bread="brown", toast="light", cheese="none", fillings={}, sauces=[])
        engine.items = [dict(name=n, kind="bread", colour="brown") for n in ("bread_5", "bottom")]
        engine.containers, engine.ever_on = {}, set()
        engine.state = dict(
            t=1.0,
            holders={},
            where={"bread_5": "table", "bottom": "table"},
            cut={},
            sandwich=dict(
                bottom=None,
                top=None,
                closed=False,
                stack=[],
                bread_colours=[],
                toast=[],
                inside={},
                sauces=[],
                layers=[],
            ),
            toast_levels={"bread_5": 1, "bottom": 1},
            toaster={},
            steps={"served": {"now": False, "done_at": None}},
        )
        engine.observe = Mock(return_value=engine.state)
        skills = self.skills
        skills.engine = engine
        skills.tasks = {}
        skills.scene.engine = engine
        skills.scene.items = state_rules.item_map(engine.items)
        skills.scene.in_play = Mock(return_value=True)
        skills.scene.plate = "plate"
        info = dict(item="bread_5", role="bottom", on="plate", execution_id="original", decision_snapshot_id="old")
        skills.pending_pnp_fallback = ("TakeToastOut", info)
        self.planner.side_effect = ValueError("no slice in your half of the toaster")
        skills.start_pending_pnp_fallback.__func__.__globals__["in_toaster"] = Mock(return_value=False)
        agent = HumanAgent(skills, engine.profile, scheduler="greedy")
        with patch.object(skill_geometry, "person_half", return_value="a"):
            self.assertIsNone(agent.retry())
            recovered = skills._start_original_recipe.call_args.args[1]
            self.assertEqual((recovered["item"], recovered["role"], recovered["on"]), ("bread_5", "bottom", "plate"))
            self.assertEqual(recovered["execution_id"], "original")
            self.assertEqual(recovered["decision_snapshot_id"], "old")
            self.assertFalse(engine.task_evaluation("TakeToastOut", recovered).satisfied)
            self.assertIsNotNone(agent.retry_command["start_evaluation"]["snapshot_id"])

            skills._start_original_recipe.reset_mock()
            info["role"] = "top"
            skills.pending_pnp_fallback = ("TakeToastOut", info)
            self.assertIn("waiting for a current bottom", agent.retry())
            self.assertIsNotNone(skills.pending_pnp_fallback)
            self.assertIn("waiting for a current bottom", skills.start_pending_pnp_fallback())
            self.assertIsNotNone(skills.pending_pnp_fallback)
            skills._start_original_recipe.assert_not_called()

            engine.state["sandwich"].update(
                bottom="bottom", bread_colours=["brown"], toast=["light"], closed=False, inside={}, sauces=[]
            )
            peer = NS(
                scene=NS(),
                current=dict(task="PlaceCheese_swiss", info=dict(item="cheese", on="bottom")),
            )
            skills.scene.schedule_peers = [peer]
            self.assertIn("available(bottom)", agent.retry())
            self.assertIsNotNone(skills.pending_pnp_fallback)
            skills._start_original_recipe.assert_not_called()
            peer.current = None
            self.assertIsNone(agent.retry())
            recovered = skills._start_original_recipe.call_args.args[1]
            self.assertEqual((recovered["item"], recovered["role"], recovered["on"]), ("bread_5", "top", "bottom"))
        self.planner.assert_not_called()
        self.assertEqual(skills.human.attached, {})


class StartBindingTest(unittest.TestCase):
    def setUp(self):
        self.info = {"item": "bread", "slot": {"centre": [1.0, 2.0]}}
        self.planner = Mock(return_value=([], self.info))
        self.skills = fallback_class(self.planner, "start")()
        self.skills.current = None
        self.skills.tasks = ["ToastBread_brown"]
        self.skills.scene = NS()
        self.skills.human = NS(begin=Mock(), grab_points={"old": "point"}, group={"old": ["group"]})
        self.skills._start_original_recipe = Mock(return_value=None)

    def test_stale_recipe_is_rejected_after_one_bound_plan_before_motion(self):
        def plan(task, scene, human, item):
            human.grab_points["new"] = "point"
            human.group["new"] = ["group"]
            scene.last_slot_xy = [1.0, 2.0]
            return [], self.info

        self.planner.side_effect = plan
        check = Mock(return_value="recipe changed since decision")
        self.assertEqual(
            self.skills.start("ToastBread_brown", "bread", start_check=check),
            "recipe changed since decision",
        )
        self.planner.assert_called_once_with("ToastBread_brown", self.skills.scene, self.skills.human, "bread")
        check.assert_called_once_with("ToastBread_brown", self.info)
        self.skills.human.begin.assert_not_called()
        self.skills._start_original_recipe.assert_not_called()
        self.assertIsNone(self.skills.current)
        self.assertEqual(self.skills.human.grab_points, {"old": "point"})
        self.assertEqual(self.skills.human.group, {"old": ["group"]})
        self.assertFalse(hasattr(self.skills.scene, "last_slot_xy"))

    def test_accepted_plan_is_executed_without_replanning(self):
        check = Mock(return_value=None)
        with patch.dict(os.environ, {"COOKE_ORIGINAL_PNP_OUTPUT": "/unused", "COOKE_PNP_ROUTE": "direct"}):
            self.assertIsNone(self.skills.start("ToastBread_brown", "bread", start_check=check))
        self.assertEqual(self.planner.call_count, 1)
        self.skills._start_original_recipe.assert_called_once_with("ToastBread_brown", self.info)


if __name__ == "__main__":
    unittest.main()
