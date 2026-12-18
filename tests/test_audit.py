"""Focused reproductions of the eight independent-review findings; no physics steps."""

import ast
import copy
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from test_binding import fallback_class
from cooke.human.human_agent import HumanAgent
from cooke.tasks.state_base import StateBase
from cooke.tasks.sandwich.state import StateEngine
from cooke.tasks import state_rules

SKILLS = Path("cooke/tasks/sandwich/skills.py")


def engine():
    result = object.__new__(StateEngine)
    result.profile = dict(bread="brown", toast="light", cheese="swiss", sauces=[], fillings={"pickle": 2})
    result.items = [
        dict(name="bottom", kind="bread", colour="brown"),
        dict(name="top", kind="bread", colour="brown"),
        dict(name="cheese", kind="cheese", ingredient="swiss"),
        dict(name="pickle1", kind="filling", ingredient="pickle"),
        dict(name="pickle2", kind="filling", ingredient="pickle"),
        dict(name="tomato", kind="whole", ingredient="tomato"),
        dict(name="knife", kind="tool", ingredient="knife"),
    ]
    result.containers = {}
    result.ever_on = set()
    result.preference_enabled = True
    result.preference_violations = []
    result.state = dict(
        t=1.0,
        tick=2000,
        holders={},
        where={x["name"]: "table" for x in result.items},
        toaster={},
        toast_levels={"bottom": 1, "top": 1},
        cut={},
        sandwich=dict(
            bottom="bottom",
            top=None,
            closed=False,
            stack=["bottom"],
            bread_colours=["brown"],
            toast=["light"],
            inside={},
            sauces=[],
            layers=[],
        ),
        steps={"served": {"now": False, "done_at": None}},
    )
    result.observe = Mock(side_effect=lambda: result.state)
    return result


class SnapshotAuditTest(unittest.TestCase):
    def test_goal_and_serve_use_frozen_profile_safety_and_gating(self):
        e = engine()
        e.profile["must_not"] = ["jalapeno"]
        e.state["sandwich"].update(
            top="top",
            closed=True,
            stack=["bottom", "cheese", "pickle1", "pickle2", "top"],
            bread_colours=["brown", "brown"],
            toast=["light", "light"],
            inside={"swiss": 1, "pickle": 2},
        )
        e.state["steps"]["served"].update(now=True, done_at=0.5)
        frozen = e.snapshot()
        self.assertTrue(e.goal(snapshot=frozen).satisfied)
        self.assertNotIn("profile", frozen.observed)
        e.ever_on.add("jalapeno")
        e.preference_violations.append({"slot": "cheese"})
        e.profile["bread"] = "white"
        self.assertTrue(e.goal(snapshot=frozen).satisfied)
        self.assertTrue(e.task_evaluation("ServeSandwich", {}, snapshot=frozen).satisfied)
        self.assertFalse(e.goal().satisfied)
        self.assertEqual(frozen.context["profile"]["bread"], "brown")

    def test_explicit_pickled_presence_agrees_in_planning_atomic_and_goal(self):
        from cooke.human.recipe_policy import choose
        from cooke.human.human_policy import public_recipe

        e = engine()
        e.profile.update(cheese="none", fillings={}, pickled="pickle")
        facts = state_rules.observed_facts(e.profile, e.state, e.items)
        self.assertEqual(state_rules.remaining_quantity(e.profile, e.state, e.items, "PlaceFilling_pickle"), 1)
        self.assertIn(("needs", "pickle"), facts)
        self.assertNotIn(("contents_complete",), facts)
        available = {"PlaceFilling_pickle": "", "CloseSandwich_brown": "missing contents_complete"}
        self.assertEqual(choose(e.profile, e.state["sandwich"], {}, available)[0]["task_id"], "PlaceFilling_pickle")
        self.assertIn("pickled topping: pickle", public_recipe(e.profile))
        e.state["sandwich"]["inside"] = {"pickle": 1}
        e.state["sandwich"]["stack"].append("pickle1")
        self.assertTrue(e.task_evaluation("PlaceFilling_pickle", {"item": "pickle1"}).satisfied)
        self.assertIn(("contents_complete",), state_rules.observed_facts(e.profile, e.state, e.items))
        e.state["sandwich"].update(top="top", closed=True, bread_colours=["brown"] * 2, toast=["light"] * 2)
        e.state["steps"]["served"].update(now=True, done_at=0.5)
        self.assertTrue(e.goal().satisfied)
        e.state["sandwich"]["inside"]["pickle"] = 2
        self.assertTrue(e.goal().satisfied)

    def test_toast_role_is_bound_by_plan_before_bottom_is_lost(self):
        tree = ast.parse(SKILLS.read_text())
        branch = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_plan_take_toast")
        returned = next(n for n in reversed(branch.body) if isinstance(n, ast.Return)).value.elts[1]
        info = eval(
            compile(ast.Expression(returned), str(SKILLS), "eval"),
            {},
            dict(item="top", bottom="bottom", scene=NS(plate="plate"), half="a"),
        )
        self.assertEqual(info["role"], "top")
        e = engine()
        e.state["sandwich"].update(bottom="top", top=None, stack=["top"])
        result = e.task_evaluation("TakeToastOut", info)
        self.assertFalse(result.satisfied)
        self.assertIn(("sandwich_bread", "top", "top"), result.missing)

    def test_bound_knife_is_reserved_and_other_holders_block_start(self):
        e = engine()
        e.profile["fillings"] = {"tomato": 1}
        info = dict(item="tomato", knife="knife", actor="person")
        self.assertEqual(set(state_rules.resources("CutTomato", info)), {"tomato", "knife"})
        self.assertFalse(e.start_evaluation("CutTomato", info, occupied={"knife"}).satisfied)
        e.state["holders"]["knife"] = ["robot", "right"]
        self.assertFalse(e.start_evaluation("CutTomato", info).satisfied)
        e.state["holders"]["knife"] = ["person", "right"]
        self.assertTrue(e.start_evaluation("CutTomato", info).satisfied)

    def test_cut_plan_selects_available_knife_and_preserves_own_held_tool(self):
        tree = ast.parse(SKILLS.read_text())
        branch = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_plan_cut_tomato")
        selection = [
            n
            for n in branch.body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in {"holders", "knives", "knife"} for t in n.targets)
        ]
        scene = NS(
            items={"near": dict(kind="tool", ingredient="knife"), "far": dict(kind="tool", ingredient="knife")},
            engine=NS(state={"holders": {"near": ["robot", "right"]}}),
            actor_label="person",
            board="board",
            centre=lambda n: np.array({"near": [1.0, 0.0, 0.0], "far": [2.0, 0.0, 0.0], "board": [0.0, 0.0, 0.0]}[n]),
        )
        namespace = dict(scene=scene, human=NS(attached={}), np=np)
        code = compile(ast.fix_missing_locations(ast.Module(body=selection, type_ignores=[])), str(SKILLS), "exec")
        exec(code, namespace)
        self.assertEqual(namespace["knife"], "far")
        scene.engine.state["holders"]["near"] = ["person", "right"]
        exec(code, namespace)
        self.assertEqual(namespace["knife"], "near")
        scene.reserved_items = {"near"}
        exec(code, namespace)
        self.assertEqual(namespace["knife"], "far")


class ReservationAuditTest(unittest.TestCase):
    def test_fallback_marks_concrete_destination_and_preserves_role(self):
        planner = Mock(return_value=([], dict(item="pickle1", on="bottom", defer_destination=True)))
        skills = fallback_class(planner)()
        skills.current = None
        skills.pending_pnp_fallback = ("PlaceFilling_pickle", dict(item="pickle1", role="top"))
        skills.human = NS(attached={}, grab_points={}, group={})
        skills.scene = NS(schedule_peers=[])
        skills._start_original_recipe = Mock(return_value=None)
        with patch.dict("sys.modules", {"fallback_probe.state_rules": state_rules}):
            self.assertIsNone(skills.start_pending_pnp_fallback())
        info = skills._start_original_recipe.call_args.args[1]
        self.assertTrue(info["placing"])
        self.assertEqual(info["role"], "top")
        self.assertIn("bottom", state_rules.resources("PlaceFilling_pickle", info))

    def test_fallback_does_not_treat_preparing_peer_as_destination_owner(self):
        planner = Mock(return_value=([], dict(item="pickle1", on="bottom", defer_destination=True)))
        skills = fallback_class(planner)()
        skills.current = None
        skills.pending_pnp_fallback = ("PlaceFilling_pickle", dict(item="pickle1"))
        skills.human = NS(attached={}, grab_points={}, group={})
        peer_info = dict(item="cheese", on="bottom", defer_destination=True)
        skills.scene = NS(schedule_peers=[NS(current=dict(info=peer_info))])
        skills._start_original_recipe = Mock(return_value=None)
        with patch.dict("sys.modules", {"fallback_probe.state_rules": state_rules}):
            self.assertIsNone(skills.start_pending_pnp_fallback())
            skills.pending_pnp_fallback = ("PlaceFilling_pickle", dict(item="pickle1"))
            peer_info["placing"] = True
            self.assertIn("destination is reserved", skills.start_pending_pnp_fallback())
            self.assertIsNotNone(skills.pending_pnp_fallback)
        self.assertEqual(skills._start_original_recipe.call_count, 1)

    def test_sauce_approach_follows_each_actors_world_heading(self):
        import numpy as np

        tree = ast.parse(SKILLS.read_text())
        sauce = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_plan_sauce")
        fn = next(n for n in sauce.body if isinstance(n, ast.FunctionDef) and n.name == "in_front")
        namespace = dict(
            np=np, scene=NS(centre=lambda n: np.array([0.6, 0.4, 0.08])), item="bottle", BOTTLE_APPROACH_M=0.1
        )
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SKILLS), "exec"), namespace)
        for heading in (0, np.pi / 2, np.pi):
            rot = np.array([[np.cos(heading), -np.sin(heading), 0], [np.sin(heading), np.cos(heading), 0], [0, 0, 1]])
            human = NS(body=NS(T=np.eye(4)), frame=NS(world_rotation=lambda r: rot @ r))
            point = namespace["in_front"](human)
            np.testing.assert_allclose(point, np.array([0.6, 0.4, 0.08]) - 0.1 * rot[:, 0], atol=1e-12)

    def test_sauce_releases_destination_after_parking_motion_before_settling(self):
        tree = ast.parse(SKILLS.read_text())
        sauce = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_plan_sauce")
        release = next(n for n in sauce.body if isinstance(n, ast.FunctionDef) and n.name == "release_destination")
        info = dict(on="bottom", placing=True, defer_destination=True)
        namespace = dict(info=info)
        exec(compile(ast.Module(body=[release], type_ignores=[]), str(SKILLS), "exec"), namespace)
        namespace["release_destination"](None)
        from cooke.tasks.state_rules import resources

        self.assertNotIn("bottom", resources("SqueezeSauce_ketchup", info))
        parking = next(n for n in sauce.body if isinstance(n, ast.FunctionDef) and n.name == "park_bottle")
        source = ast.unparse(parking)
        self.assertLess(source.index("phases = bowl_place("), source.index("fn=release_destination"))
        self.assertLess(source.index("fn=release_destination"), source.index("settle sauce bottle"))

    def test_dedicated_placement_waits_for_pnp_recipe_destination(self):
        tree = ast.parse(SKILLS.read_text())
        nested = copy.deepcopy(
            next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "enter_placement")
        )
        nested.body = [n for n in nested.body if not isinstance(n, ast.Nonlocal)]
        peer = NS(
            current=dict(info={"item": "pickle1"}, recipe_info=dict(on="bottom", defer_destination=True, placing=True))
        )
        from dataclasses import asdict

        from cooke.state_engine.core.engine import EvaluationResult

        scene = NS(
            schedule_profile={},
            schedule_peers=[peer],
            engine=NS(
                state={},
                profile={},
                phase_status=Mock(
                    return_value=dict(
                        status="ready",
                        resumable=True,
                        reason="ready",
                        evaluation=asdict(EvaluationResult(True, "live")),
                    )
                ),
            ),
            items={},
        )
        namespace = dict(
            __package__="cooke.human",
            asdict=asdict,
            task="PlaceFilling_turkey",
            bottom="bottom",
            bottom_bread=lambda scene: "bottom",
            closed=lambda *args: False,
            scene=scene,
            prepare_ahead=False,
            info={},
            variant="turkey",
        )
        exec(
            compile(
                ast.fix_missing_locations(
                    ast.Module(
                        body=[
                            next(
                                n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_admit_placement"
                            ),
                            nested,
                        ],
                        type_ignores=[],
                    )
                ),
                str(SKILLS),
                "exec",
            ),
            namespace,
        )
        self.assertFalse(namespace["enter_placement"](None))
        self.assertEqual(namespace["info"]["placement_wait_reason"], "another actor is placing on bottom")
        peer.current = None
        self.assertTrue(namespace["enter_placement"](None))
        self.assertNotIn("placement_wait_reason", namespace["info"])
        scene.engine.phase_status.return_value = dict(
            status="waiting",
            resumable=True,
            reason="missing assembly_open",
            evaluation=asdict(EvaluationResult(False, "live", missing=(("assembly_open",),))),
        )
        self.assertFalse(namespace["enter_placement"](None))
        self.assertFalse(namespace["info"]["placing"])
        self.assertIn("assembly_open", namespace["info"]["placement_wait_reason"])

    def test_pending_retries_admit_serially_without_replanning_or_deadlock(self):
        e = engine()
        e.profile["cheese"] = "none"
        executors, agents = [], []
        for item in ("pickle1", "pickle2"):
            executor = NS(
                tasks={},
                engine=e,
                scene=NS(items=state_rules.item_map(e.items), half="a"),
                current=None,
                pending_pnp_fallback=("PlaceFilling_pickle", dict(item=item, on="bottom", defer_destination=True)),
            )
            executor.running = lambda executor=executor: executor.current is not None
            executor.plans = 0

            def retry(*, start_check, executor=executor):
                executor.plans += 1
                task, original = executor.pending_pnp_fallback
                info = dict(original, placing=True)
                error = start_check(task, info)
                if error is None:
                    executor.pending_pnp_fallback = None
                    executor.current = dict(task=task, info=info, execution_id="exec", attempt_id="try")
                return error

            executor.start_pending_pnp_fallback = retry
            executors.append(executor)
            agents.append(HumanAgent(executor, e.profile, scheduler="greedy"))
        for executor in executors:
            executor.scene.schedule_peers = [peer for peer in executors if peer is not executor]
        with patch("cooke.human.skill_geometry.person_half", return_value="a"):
            self.assertIsNone(agents[0].retry())
            for _ in range(3):
                self.assertIsNotNone(agents[1].retry())
            self.assertEqual(executors[1].plans, 0)
            self.assertIsNotNone(executors[1].pending_pnp_fallback)
            executors[0].current = None
            e.state["sandwich"]["inside"] = {"pickle": 1}
            e.state["sandwich"]["stack"].append("pickle1")
            self.assertIsNone(agents[1].retry())
        self.assertEqual([s.plans for s in executors], [1, 1])

    def test_optional_plate_guard_preserves_pending_and_retires_achieved_retry(self):
        e = engine()
        executor = NS(
            tasks={},
            engine=e,
            scene=NS(items=state_rules.item_map(e.items)),
            pending_pnp_fallback=("PlaceFilling_pickle", dict(item="pickle1", on="bottom")),
            start_pending_pnp_fallback=Mock(),
            current=None,
        )
        guard = NS(human_reason=Mock(return_value="robot using plate"))
        agent = HumanAgent(executor, e.profile, scheduler="greedy", plate_guard=guard)
        self.assertEqual(agent.retry(), "robot using plate")
        executor.start_pending_pnp_fallback.assert_not_called()
        self.assertIsNotNone(executor.pending_pnp_fallback)
        guard.human_reason.return_value = None
        e.state["sandwich"]["inside"] = {"pickle": 1}
        e.state["sandwich"]["stack"].append("pickle1")
        with patch("cooke.human.skill_geometry.person_half", return_value="a"):
            self.assertIsNotNone(agent.retry())
        self.assertIsNone(executor.pending_pnp_fallback)
        executor.start_pending_pnp_fallback.assert_not_called()

    def test_stale_destination_retires_without_replanning(self):
        e = engine()
        e.profile.update(toast="none", cheese="none", fillings={})
        e.state["sandwich"].update(bottom="replacement", toast=["none"], bread_colours=["brown"])
        executor = NS(
            tasks={},
            engine=e,
            scene=NS(items=state_rules.item_map(e.items)),
            pending_pnp_fallback=("CloseSandwich_brown", dict(item="top", on="old_bottom", role="top")),
            start_pending_pnp_fallback=Mock(),
            current=None,
        )
        agent = HumanAgent(executor, e.profile, scheduler="greedy")
        with patch("cooke.human.skill_geometry.person_half", return_value="a"):
            self.assertIsNotNone(agent.retry())
        self.assertEqual(agent.retry_command["admission"], "retired")
        self.assertIsNone(executor.pending_pnp_fallback)
        executor.start_pending_pnp_fallback.assert_not_called()


class ContactAuditTest(unittest.TestCase):
    def test_both_physical_hands_count_separately_without_attachment_callback(self):
        source = Path("cooke/tasks/state_base.py")
        tree = ast.parse(source.read_text())
        init = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        loop = next(n for n in init.body if isinstance(n, ast.For) and "finger_owner" in ast.unparse(n))
        names = ["rh_ffdistal", "rh_mfdistal", "other__rh_ffdistal", "other__rh_mfdistal", "pickle"]
        model = NS(ngeom=5, geom_bodyid=np.arange(5))
        e = object.__new__(StateBase)
        e.items = [dict(name="pickle")]
        e.hands, e.geom_hand, e.geom_finger = [], np.full(5, -1), np.full(5, -1)
        e.geom_item = np.array([-1, -1, -1, -1, 0])
        fake_mujoco = NS(mj_id2name=lambda m, kind, index: names[index], mjtObj=NS(mjOBJ_BODY=0))
        namespace = dict(self=e, model=model, mujoco=fake_mujoco, finger_owner=lambda name: None)
        exec(
            compile(ast.fix_missing_locations(ast.Module(body=[loop], type_ignores=[])), str(source), "exec"), namespace
        )
        for contacts, expected in (
            ([[0, 4], [1, 4]], ("person", "right")),
            ([[2, 4], [3, 4]], ("person:other", "right")),
            ([[0, 4], [2, 4]], None),
        ):
            e.data = NS(ncon=2, contact=NS(geom=np.array(contacts), dist=np.zeros(2), frame=np.zeros((2, 9))))
            self.assertEqual(e._holders()[0], [expected])


if __name__ == "__main__":
    unittest.main()
