"""Canonical phase admission and bounded recovery across independent task specs."""

import copy
import unittest
from itertools import product
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from cooke.state_engine.core.engine import EvaluationResult
from cooke.human import human_skills as sk
from cooke.tasks.sandwich import skills as sandwich_skills
from cooke.human import skill_geometry
from cooke.human import skill_phases
from cooke.tasks import state_rules
from cooke.tasks.state_base import StateBase
from cooke.human.skill_contract import RecoveryProgress, SkillContract


def ingredient_scene():
    engine = object.__new__(StateBase)
    engine.profile = dict(bread="brown", toast="none", cheese="swiss", sauces=[], fillings={"turkey": 1})
    engine.items = [
        dict(name="bottom", kind="bread", colour="brown"),
        dict(name="cheese", kind="cheese", ingredient="swiss"),
        dict(name="turkey", kind="filling", ingredient="turkey"),
    ]
    engine.containers, engine.ever_on = {}, set()
    engine.observe = Mock()
    engine.state = dict(
        t=0.0,
        holders={},
        where={},
        toaster={},
        toast_levels={},
        cut={},
        sandwich=dict(
            bottom="bottom",
            top=None,
            closed=False,
            stack=["bottom"],
            bread_colours=["brown"],
            toast=["none"],
            inside={},
            sauces=[],
            layers=[],
        ),
        steps={"served": {"now": False, "done_at": None}},
    )
    scene = NS(
        data=NS(time=0.0),
        engine=engine,
        board="board",
        plate="plate",
        items={it["name"]: it for it in engine.items},
        schedule_peers=[],
        robot_partner_present=True,
        in_play=lambda name: True,
        finger_touch=lambda name: False,
        centre=lambda name: np.array([0.0, 0.0, 0.8]),
        top=lambda name: 0.8,
        of=lambda variant: ["cheese" if variant == "swiss" else "turkey"],
    )
    return scene, engine


class SkillContractTest(unittest.TestCase):
    def test_new_task_clears_empty_hand_posture_but_retains_held_intent(self):
        from cooke.human.natural_human import NaturalMotion

        natural = NS(
            kind={"l": "side", "r": "side"},
            item={"l": None, "r": "held_bottle"},
            upright={"l": True, "r": True},
            bowl_grasps={},
            carried_grasps={},
        )
        natural.classify = lambda side, item: NaturalMotion.classify(natural, side, item)
        human = NS(
            blocked_reason=None,
            attached={},
            reset_motion_constraints=Mock(),
            release_checks={},
            t0=0.0,
            natural=natural,
            body=NS(held={"l": None, "r": "held_bottle"}),
        )
        sk.HumanMotionController.begin(human, [], 1.0)
        self.assertFalse(natural.upright["l"])
        self.assertEqual(natural.kind["l"], "top")
        self.assertTrue(natural.upright["r"])
        self.assertEqual(natural.item["r"], "held_bottle")

    def test_every_registered_sandwich_motion_declares_recovery(self):
        declared = state_rules.task_documents()[1]["atomics"]
        for task, spec in declared.items():
            with self.subTest(task=task):
                contract = state_rules.skill_contract(task)
                self.assertIsNotNone(contract.recovery)
                self.assertIn(contract.recovery.strategy, ("pick_place", "motion"))
                if "skill" in spec:
                    self.assertIn(contract.motion, sk.MOTION_BUILDERS)

    def test_checked_pick_keeps_explicit_motion_hand(self):
        human = NS(
            force_side="r",
            natural=NS(side_for=Mock(return_value="l"), classify=Mock()),
            objects_h=lambda: {},
            frame=NS(point=lambda p: p),
        )
        phases = sk.pick_steps("bread", lambda: np.zeros(3), "retake slice")
        command = phases[0]["steps"][0](human)
        self.assertEqual(set(command), {"r"})
        human.natural.side_for.assert_not_called()
        human.force_side = None
        command = sk.pick_steps("bread", lambda: np.zeros(3), "take slice")[0]["steps"][0](human)
        self.assertEqual(set(command), {"l"})

    def test_unloaded_upright_bread_uses_its_current_top_not_toaster_height(self):
        scene = NS(
            engine=NS(state={}),
            breads=lambda: ["bread"],
            toaster="toaster",
            plate="plate",
            top=lambda item: {"bread": 0.15, "toaster": 0.4}[item],
            centre=lambda _: np.array([0.2, 0.1, 0.08]),
        )
        human = NS(grab_points={})
        inside = [True]
        with (
            patch.object(skill_geometry, "person_half", return_value=None),
            patch.object(skill_geometry, "in_toaster", side_effect=lambda *args: inside[0]),
            patch.object(skill_geometry, "toasting", return_value=False),
            patch.object(skill_geometry, "toaster_popping", return_value=False),
            patch.object(skill_geometry, "bottom_bread", return_value=None),
            patch.object(skill_geometry, "standing", return_value=True),
            patch.object(sandwich_skills, "_lay_slice", return_value=[]),
        ):
            phases, info = sk.plan("TakeToastOut", scene, human)
            phases[0]["fn"](human)
            self.assertGreater(human.grab_points["bread"]()[2], scene.top("toaster"))
            inside[0] = False
            human.skill_recovery.make_phases()
            np.testing.assert_allclose(human.grab_points["bread"](), [0.2, 0.1, 0.138])
            self.assertEqual((info["item"], info["role"]), ("bread", "bottom"))

    def test_catalogue_preserves_scene_filtering_and_candidate_order(self):
        items = {
            "white": dict(kind="bread", ingredient="white"),
            "brown": dict(kind="bread", ingredient="brown"),
            "swiss": dict(kind="cheese", ingredient="swiss"),
            "turkey": dict(kind="filling", ingredient="turkey"),
            "whole": dict(kind="whole", ingredient="tomato"),
            "ketchup": dict(kind="sauce", ingredient="ketchup"),
        }
        scene = NS(
            items=items,
            breads=lambda v: [v],
            of=lambda v: [n for n, item in items.items() if item["ingredient"] == v],
        )
        bread = [
            f"{task}_{v}" for v in ("white", "brown") for task in ("PlaceBottomBread", "CloseSandwich", "ToastBread")
        ]
        tail = [f"TakeOff_{n}" for n in ("white", "brown", "swiss", "turkey")]
        expected = (
            bread
            + [
                "PlaceCheese_swiss",
                "PlaceFilling_turkey",
                "SqueezeSauce_ketchup",
                "PressToasterLever",
                "TakeToastOut",
                "PlaceTomatoOnBoard",
                "CutTomato",
                "ServeSandwich",
                "TakeFromRobot",
            ]
            + tail
        )
        with patch.object(skill_geometry, "toaster_slots", return_value=["slot"]):
            self.assertEqual(list(sk.catalogue(scene)), expected)
        with patch.object(skill_geometry, "toaster_slots", return_value=[]):
            self.assertEqual(list(sk.catalogue(scene)), [t for t in expected if "Toast" not in t])

    def test_the_model_person_is_never_offered_a_take_from_the_robots_gripper(self):
        """One hand-over rule on every task: the person takes items only from the table. The library keeps
        TakeFromRobot, but the person's catalogue (state_rules.human_catalogue, what hybrid_run offers and lists in his
        prompt) leaves it out, and hybrid_run drops it for every seat, with or without a robot."""
        from pathlib import Path

        catalogue = {"TakeFromRobot": "take", "PlaceCheese_swiss": "cheese", "ServeSandwich": "serve"}
        self.assertNotIn("TakeFromRobot", state_rules.human_catalogue(catalogue))
        self.assertIn("PlaceCheese_swiss", state_rules.human_catalogue(catalogue))
        runner = (Path(__file__).resolve().parents[1] / "scripts/run/hybrid_run.py").read_text()
        self.assertIn('p.catalogue = {k: v for k, v in p.catalogue.items() if k != "TakeFromRobot"}\n', runner)
        self.assertNotIn("if self.no_robot:\n            p.catalogue", runner)

    def test_new_definition_drives_catalogue_and_motion_without_task_dispatch(self):
        documents = copy.deepcopy(state_rules.task_documents())
        documents[1]["atomics"]["Probe"] = dict(
            description="probe {variant}",
            skill=dict(motion="probe", backends=["dedicated"], catalogue=dict(source="singleton", order=8)),
        )
        scene = NS(items={}, breads=lambda _: [], of=lambda _: [])
        builder = Mock(return_value=([], {"item": "bound"}))
        with (
            patch.object(state_rules, "task_documents", return_value=documents),
            patch.object(sandwich_skills, "task_documents", return_value=documents),
            patch.object(skill_geometry, "toaster_slots", return_value=[]),
            patch.dict(sk.MOTION_BUILDERS, probe=builder),
        ):
            self.assertIn("Probe", sk.catalogue(scene))
            self.assertEqual(sk.plan("Probe", scene, None, "bound"), ([], {"item": "bound"}))
            builder.assert_called_once_with("Probe", scene, None, "bound")
        with patch.object(state_rules, "task_documents", return_value=documents):
            with self.assertRaisesRegex(sk.SkillError, "no registered motion"):
                sk.plan("Probe", scene, None)

    def test_same_backend_declaration_controls_direct_and_fallback(self):
        for enabled, route in product((False, True), ("direct", "fallback")):
            with self.subTest(enabled=enabled, route=route):
                documents = copy.deepcopy(state_rules.task_documents())
                spec = documents[1]["atomics"]["PlaceFilling"]
                spec.pop("recovery")
                spec["skill"]["backends"] = ["dedicated", "pnp"] if enabled else ["dedicated"]
                spec["skill"]["options"] = {}
                executor = sk.HumanTaskExecutor.__new__(sk.HumanTaskExecutor)
                executor.current, executor.tasks = None, ["PlaceFilling_turkey"]
                executor.human = NS(attached={}, body=None, begin=Mock(), set_keep_out=Mock())
                executor.scene, executor.data = NS(toaster="toaster"), NS(time=0)
                executor.execution_time = 0
                executor.shared_contact_policy = Mock()
                executor._start_original_recipe = Mock(return_value=None)
                with (
                    patch.object(state_rules, "task_documents", return_value=documents),
                    patch.dict("os.environ", COOKE_ORIGINAL_PNP_OUTPUT="/unused", COOKE_PNP_ROUTE=route),
                    patch.object(sandwich_skills, "plan", return_value=([], {"item": "turkey"})),
                ):
                    if route == "direct":
                        self.assertIsNone(executor.start("PlaceFilling_turkey"))
                        self.assertEqual(executor._start_original_recipe.called, enabled)
                        self.assertEqual(executor.human.begin.called, not enabled)
                    else:
                        current = dict(task="PlaceFilling_turkey", info={"item": "turkey"})
                        self.assertEqual(executor._fallback(current, {"ok": False}), enabled)

    def test_impossible_placement_condition_uses_the_phase_failure_path(self):
        scene, engine = ingredient_scene()
        engine.profile["fillings"] = {"pickle": 2}
        engine.items = [
            dict(name="bottom", kind="bread", colour="brown"),
            dict(name="pickle", kind="filling", ingredient="pickle"),
        ]
        scene.items = {item["name"]: item for item in engine.items}
        scene.of = lambda _: ["pickle"]
        scene.model = None
        scene.body = lambda name: {"bottom": 0, "pickle": 1}[name]
        scene.geoms = lambda name: name
        scene.data.xpos = np.zeros((2, 3))
        scene.data.xmat = np.tile(np.eye(3).reshape(-1), (2, 1))
        dimensions = {"bottom": (0.06, 0.05, 0.005), "pickle": (0.04, 0.02, 0.003)}
        shapes = {name: np.array(list(product(*[(-v / 2, v / 2) for v in size]))) for name, size in dimensions.items()}
        for kind in ("hold", "steps"):
            with (
                self.subTest(kind=kind),
                patch.object(skill_geometry, "bottom_bread", return_value="bottom"),
                patch.object(skill_phases, "pick_from", return_value="pickle"),
                patch("cooke.human.bowl_skill_motion.bowl_pick", return_value=[]),
                patch("cooke.human.bowl_skill_motion.bowl_place", return_value=[]),
                patch(
                    "cooke.kitchen.props.geom_points",
                    side_effect=lambda model, data, geoms: shapes[geoms],
                ),
            ):
                human = sk.HumanMotionController.__new__(sk.HumanMotionController)
                human.attached, human.failed, human.t0 = {"pickle": ("r", None, None)}, None, 0
                human._fail = Mock()
                human.queue, _ = sk.plan("PlaceFilling_pickle", scene, human)
                gate = next(p for p in human.queue if p.get("wait_reason") == "placement_admission")
                human.queue = [dict(gate, kind=kind, steps=[Mock()])]
                human._decide(1)
                human._fail.assert_called_once_with(
                    1, "two pickle pieces do not fit side by side inside the bread footprint"
                )

    def test_failed_reach_retries_before_empty_hand_retreat(self):
        human = sk.HumanMotionController.__new__(sk.HumanMotionController)
        human.data, human.t0 = NS(time=4.0), 1.0
        human.attached, human.reach_failure = {}, {"targets": {"r": [0, 0, 1]}}
        human.queue = [{"kind": "hold"}]
        human.skill_recovery = Mock()
        human.skill_recovery.retry.return_value = True
        human._result, human._finish = Mock(), Mock()
        with patch.object(sk.sh.ScriptedPickPlaceHuman, "block") as stop:
            human._fail(4.0, "target unreachable")
        stop.assert_called_once_with("target unreachable", 4.0)
        human.skill_recovery.retry.assert_called_once_with(human, "target unreachable", 4.0)
        human._finish.assert_not_called()
        human._result.assert_called_once_with(3.0, "recover skill", "target unreachable")

    def test_regrasp_releases_destination_until_the_same_gate_readmits(self):
        for task, item in (("PlaceCheese_swiss", "cheese"), ("PlaceFilling_turkey", "turkey")):
            with self.subTest(task=task):
                scene, _ = ingredient_scene()
                human = NS(
                    attached={},
                    natural=NS(bowl_grasps={}),
                    grab_points={},
                    body=NS(names=[], ik=NS(m=None, d=None)),
                    sync_pose=Mock(),
                )
                with (
                    patch.object(skill_geometry, "bottom_bread", return_value="bottom"),
                    patch.object(skill_phases, "pick_from", return_value=item),
                    patch(
                        "cooke.human.bowl_skill_motion.bowl_pick",
                        return_value=[],
                    ),
                    patch(
                        "cooke.human.bowl_skill_motion.bowl_place",
                        return_value=[],
                    ),
                    patch("mujoco.mj_kinematics"),
                ):
                    phases, info = sk.plan(task, scene, human, arg=item)
                    phases[0]["fn"](human)
                    recovery = human.skill_recovery
                    gate = next(p for p in phases if p.get("wait_reason") == "placement_admission")
                    info["execution_id"] = "same-task"
                    self.assertTrue(gate["until"](human))
                    self.assertEqual(state_rules.resources(task, info), sorted(["bottom", item]))
                    info["placement_wait_reason"] = "old reason"
                    self.assertTrue(recovery.retry(human, f"{item} is not held", 1))
                    self.assertEqual(info["stage"], "pick")
                    self.assertFalse(info["placing"])
                    self.assertNotIn("phase_evaluation", info)
                    self.assertNotIn("placement_wait_reason", info)
                    self.assertEqual(state_rules.resources(task, info), [item])
                    peer = NS(current=dict(info=dict(on="bottom", placing=True)))
                    scene.schedule_peers = [peer]
                    retry_gate = next(p for p in human.queue if p.get("wait_reason") == "placement_admission")
                    self.assertFalse(retry_gate["until"](human))
                    self.assertEqual(state_rules.resources(task, info), [item])
                    peer.current = None
                    self.assertTrue(retry_gate["until"](human))
                    self.assertEqual(state_rules.resources(task, info), sorted(["bottom", item]))
                    self.assertEqual((info["item"], info["execution_id"]), (item, "same-task"))

    def test_sauce_uses_shared_recovery_with_fresh_phases_and_bound_bottle(self):
        scene, _ = ingredient_scene()
        scene.engine.observe = Mock()
        scene.of = lambda _: ["other", "bottle"]
        scene.box = lambda _: (np.array([0, 0, 0.8]), np.array([0.1, 0.1, 1.0]))
        human = NS(
            attached={},
            grab_points={},
            natural=NS(bowl_grasps={}, side_last={}),
            sync_pose=Mock(),
            holding=lambda _: "l",
            frame=NS(rotation=lambda r: r),
            _hand_pose=lambda _: (np.zeros(3), np.eye(3)),
        )
        with (
            patch.object(skill_geometry, "bottom_bread", return_value="bottom"),
            patch.object(skill_geometry, "carry_path", return_value=dict(out=[], back=[], bottom_z=1.1)),
            patch.object(skill_geometry, "bystanders", return_value={}),
        ):
            phases, info = sk.plan("SqueezeSauce_ketchup", scene, human, arg="bottle")
        phases[0]["fn"](human)
        recovery = human.skill_recovery
        self.assertEqual(recovery.item, "bottle")
        approach = phases[2]
        approach["steps"].clear()
        approach["decisions"] = 16
        self.assertTrue(recovery.retry(human, "grasp rejected: actual hand is 7.6 cm from bottle", 1))
        human.sync_pose.assert_called_once()
        self.assertEqual(recovery.progress.attempts, 1)
        retry_approach = human.queue[1]
        self.assertEqual(len(retry_approach["steps"]), 3)
        self.assertNotIn("decisions", retry_approach)
        self.assertEqual((info["item"], human.allowed), ("bottle", {"bottle"}))
        original_tip = next(p for p in phases if p.get("name") == "tip to squeeze")["steps"][0]
        retry_tip = next(p for p in human.queue if p.get("name") == "tip to squeeze")["steps"][0]
        self.assertIsNot(original_tip, retry_tip)
        human.attached = {"bottle": ("l", None, None)}
        human.phase_name = "squeeze"
        held_retry = recovery.make_held_phases()
        self.assertEqual(held_retry[0]["name"], "tip to squeeze")
        squeeze = next(ph for ph in held_retry if ph.get("name") == "squeeze")
        self.assertTrue(squeeze["required"])
        self.assertFalse(any(ph.get("kind") == "standin" for ph in held_retry))
        human.phase_name = "put it back"
        human.blocked_reason = "return unreachable"
        self.assertTrue(recovery.retry(human, human.blocked_reason, 2))
        self.assertEqual(human.queue[0]["name"], "raise before returning")
        self.assertEqual(human.queue[-1]["name"], "put it back")
        self.assertEqual(human.recovery_error, "return unreachable")
        self.assertFalse(recovery.retry(human, "return unreachable", 3))

    def test_non_food_contract_uses_same_recovery_and_settling_logic(self):
        document = dict(
            version=1,
            atomics={
                "InsertPeg": dict(
                    description="insert {variant} peg",
                    completion="peg is seated",
                    phases={"insert": {"requires": ["socket_clear"]}},
                    recovery=dict(
                        strategy="retract_and_align",
                        max_attempts=1,
                        active_time_s=3,
                        effect_predicates=["seated"],
                    ),
                    settle=dict(seconds=0.1, predicates=["seated"]),
                )
            },
        )
        contract = SkillContract.from_document("InsertPeg_round", document)
        missing = EvaluationResult(False, "live", missing=(("seated", "peg"),))
        self.assertTrue(contract.recovery.permits_effect(missing))
        self.assertTrue(contract.settling_applies(missing))
        self.assertFalse(contract.recovery.permits_effect(EvaluationResult(None, "live", unknown=missing.missing)))
        progress = RecoveryProgress(contract.recovery)
        self.assertTrue(progress.begin("align", "peg missed socket", retry=True))
        progress.advance(100, waiting=True)
        progress.advance(100, paused=True)
        self.assertEqual(progress.active_s, 0)
        progress.advance(3)
        self.assertEqual(progress.observation()["status"], "exhausted")
        self.assertFalse(progress.begin("align", "still misaligned", retry=True))

    def test_phase_requirements_come_from_yaml_and_unknown_never_admits(self):
        _, engine = ingredient_scene()
        info = dict(item="cheese", on="bottom", execution_id="exec", attempt_id="attempt")
        self.assertTrue(engine.phase_evaluation("PlaceCheese_swiss", info, "place").satisfied)
        documents = copy.deepcopy(state_rules.task_documents())
        documents[1]["atomics"]["PlaceCheese"]["phases"]["place"]["requires"].append("new_requirement")
        with patch.object(state_rules, "task_documents", return_value=documents):
            self.assertFalse(engine.phase_evaluation("PlaceCheese_swiss", info, "place").satisfied)
        unknown = engine.phase_evaluation("PlaceCheese_swiss", info, "undefined")
        self.assertIsNone(unknown.satisfied)
        self.assertEqual(unknown.execution_id, "exec")
        del engine.state["sandwich"]["inside"]
        self.assertIsNone(engine.phase_evaluation("PlaceCheese_swiss", info, "place").satisfied)

    def test_toast_pickup_can_precede_contents_but_placement_cannot(self):
        _, engine = ingredient_scene()
        engine.items.append(dict(name="top", kind="bread", colour="brown"))
        engine.state["toast_levels"]["top"] = 0
        info = dict(item="top", on="bottom", role="top", prepare_ahead=True, defer_destination=True)
        self.assertTrue(engine.start_evaluation("TakeToastOut", info).satisfied)
        phase = engine.phase_evaluation("TakeToastOut", info, "place")
        self.assertFalse(phase.satisfied)
        self.assertIn(("contents_complete",), phase.missing)
        engine.state["sandwich"]["inside"] = {"swiss": 1, "turkey": 1}
        self.assertTrue(engine.phase_evaluation("TakeToastOut", info, "place").satisfied)
        info["prepare_ahead"] = False
        engine.state["sandwich"]["inside"] = {}
        self.assertFalse(engine.start_evaluation("TakeToastOut", info).satisfied)

    def test_phase_distinguishes_partner_completion_from_waiting(self):
        scene, engine = ingredient_scene()
        engine.profile["fillings"] = {"pickle": 2}
        engine.items.append(dict(name="held", kind="filling", ingredient="pickle"))
        info = dict(item="held", on="bottom", prepare_ahead=True)
        engine.state["sandwich"]["inside"] = {"pickle": 1}
        self.assertEqual(engine.phase_status("PlaceFilling_pickle", info, "place")["status"], "ready")
        engine.state["sandwich"]["inside"]["pickle"] = 2
        with self.assertRaises(sk.TaskSuperseded):
            sk._admit_placement("PlaceFilling_pickle", scene, info)
        self.assertEqual(info["stage"], "replan_required")
        self.assertEqual(info["phase_status"]["status"], "obsolete")
        self.assertFalse(info["phase_status"]["resumable"])
        self.assertIn("already present", info["placement_wait_reason"])
        self.assertFalse(engine.task_evaluation("PlaceFilling_pickle", info).satisfied)
        del engine.state["sandwich"]["inside"]
        self.assertEqual(engine.phase_status("PlaceFilling_pickle", info, "place")["status"], "unknown")

    def test_invalid_bottom_blocks_top_start_but_valid_preparation_still_works(self):
        _, engine = ingredient_scene()
        engine.profile["toast"] = "light"
        engine.items.append(dict(name="top", kind="bread", colour="brown"))
        engine.state["toast_levels"]["top"] = 1
        info = dict(item="top", on="bottom", role="top", prepare_ahead=True)
        self.assertFalse(engine.start_evaluation("TakeToastOut", info).satisfied)
        self.assertEqual(engine.phase_status("TakeToastOut", info, "place")["status"], "repair_required")
        engine.state["sandwich"]["toast"] = ["light"]
        self.assertTrue(engine.start_evaluation("TakeToastOut", info).satisfied)
        self.assertEqual(engine.phase_status("TakeToastOut", info, "place")["status"], "waiting")
        engine.state["sandwich"]["inside"] = {"swiss": 1, "turkey": 1}
        self.assertEqual(engine.phase_status("TakeToastOut", info, "place")["status"], "ready")

    def test_initial_and_held_recovery_share_gate_and_keep_bound_item(self):
        for task, item in (("PlaceCheese_swiss", "cheese"), ("PlaceFilling_turkey", "turkey")):
            with self.subTest(task=task):
                scene, engine = ingredient_scene()
                human = NS(attached={item: "left"}, phase_name="holding ingredient")
                with (
                    patch.object(
                        skill_geometry,
                        "bottom_bread",
                        side_effect=lambda s: s.engine.state["sandwich"]["bottom"],
                    ),
                    patch.object(skill_phases, "pick_from", return_value=item),
                    patch(
                        "cooke.human.bowl_skill_motion.bowl_pick",
                        return_value=[],
                    ),
                    patch(
                        "cooke.human.bowl_skill_motion.bowl_place",
                        return_value=[],
                    ),
                ):
                    phases, info = sk.plan(task, scene, human, arg=item)
                    phases[0]["fn"](human)
                    recovery = human.skill_recovery
                    gate = next(p for p in phases if p.get("wait_reason") == "placement_admission")
                    retry_gate = recovery.make_held_phases()[0]
                    self.assertIs(gate["until"], retry_gate["until"])
                    self.assertTrue(gate["until"](human))
                    engine.state["sandwich"]["bottom"] = None
                    self.assertFalse(retry_gate["until"](human))
                    self.assertFalse(info["placing"])
                    self.assertEqual(state_rules.resources(task, info), [item])
                    engine.state["sandwich"]["bottom"] = "bottom"
                    self.assertTrue(retry_gate["until"](human))
                    skills = object.__new__(sk.HumanTaskExecutor)
                    skills.scene, skills.engine = scene, engine
                    skills.human = human
                    skills.current = dict(task=task, info=info, execution_id="same")
                    obs = skills.execution_observation()
                    self.assertEqual(obs["holding"], [item])
                    self.assertEqual(obs["bindings"]["item"], item)
                    self.assertEqual(obs["execution_id"], "same")
                    self.assertTrue(obs["recovery"]["automatic"])


if __name__ == "__main__":
    unittest.main()
