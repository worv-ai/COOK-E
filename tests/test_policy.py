"""The v7 A/B/C person policy (human_policy.py) and the skill library's pure helpers; no model, no scene."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from cooke.human import human_policy as hp
from cooke.human import human_skills as sk
from cooke.human import skill_geometry
from cooke.human import skill_phases

CATALOGUE = {
    "PlaceBottomBread_brown": "lay a brown slice on the serving plate",
    "PlaceBottomBread_white": "lay a white slice on the serving plate",
    "PlaceCheese_swiss": "swiss on the bread",
    "PlaceCheese_cheddar": "cheddar on the bread",
    "PlaceFilling_pickle": "pickle on the bread",
    "PlaceFilling_turkey": "turkey on the bread",
    "SqueezeSauce_ketchup": "ketchup",
    "CloseSandwich_brown": "top slice",
}
PROFILE = dict(bread="brown", toast="none", cheese="swiss", sauces=["ketchup"], fillings={"pickle": 2, "turkey": 1},
               must_not=["jalapeno", "hot_sauce"], decoys=["utensil"])  # fmt: skip


def answer(mode, **command):
    out = dict(goal_complete=False, assessment="The plate is empty.", partner_work=[], intent="Start the sandwich.")
    if mode != "engine":
        out["command"] = dict(type="start_task", task_id="PlaceBottomBread_brown", duration_s=None, **command)
    out["partner_message"] = "Could you get the pickles?"
    return out


class TestPublicRecipe(unittest.TestCase):
    def test_shared_goal_does_not_expose_current_or_future_state(self):
        profile = dict(PROFILE, oracle_next_task="secret_future_step", success=True)
        goal = hp.public_recipe(profile, "Rack-side red bottle: ketchup.")
        prompt = hp.system_prompt("candidates", CATALOGUE, goal, public_task=True)
        self.assertIn("2 pickle slices", prompt)
        self.assertIn("Rack-side red bottle: ketchup.", prompt)
        self.assertNotIn("secret_future_step", prompt)
        self.assertNotIn('"success"', prompt)
        self.assertNotIn(hp.PRIVATE_RECIPE, prompt)

    def test_public_mode_skips_only_information_gate(self):
        from cooke.tasks.sandwich.state import StateEngine

        engine = StateEngine.__new__(StateEngine)
        engine.preference_enabled = False
        engine._check_gate("cheese", 0.0, "swiss_piece", "swiss", None)


class FakeServer:
    def __init__(self, texts):
        self.texts, self.bodies = list(texts), []

    def __call__(self, body):
        self.bodies.append(body)
        return dict(text=self.texts.pop(0), prompt_tokens=100)


def observation(available=None):
    eng = dict(currently_valid=dict(bottom_bread=False, top_bread=False))
    if available is not None:
        eng["available_tasks"] = available
    return dict(observation_id=0, sim_time_s=0.0, human_engine=eng, partner_messages=[])


class PromptTests(unittest.TestCase):
    def test_finalization_uses_the_same_snapshot_as_candidate_observation(self):
        from cooke.state_engine.core.engine import EvaluationResult
        from cooke.tasks.sandwich.state import StateEngine

        engine = StateEngine.__new__(StateEngine)
        engine.profile = PROFILE
        snapshot = SimpleNamespace(
            observed={
                "sandwich": {},
                "finalization": {"dwell_required_s": 0.5, "dwell_remaining_s": 0.2},
            }
        )
        engine.goal = Mock(return_value=EvaluationResult(False, "live", missing=(("served",),)))
        engine.snapshot = Mock(side_effect=AssertionError("must use the decision snapshot"))
        detail = engine.item_progress(PROFILE, snapshot=snapshot)
        self.assertFalse(detail["finalization"]["success"])
        self.assertEqual(detail["finalization"]["dwell_remaining_s"], 0.2)
        self.assertEqual(detail["finalization"]["missing"], (("served",),))
        engine.goal.assert_called_once_with(PROFILE, final=True, snapshot=snapshot)

    def test_task_choices_come_from_observation_not_static_catalogue_enum(self):
        field = hp.schema("candidates", list(CATALOGUE))["properties"]["command"]["properties"]["task_id"]
        self.assertNotIn("enum", field)
        self.assertIn("human_engine.available_tasks", field["description"])
        with self.assertRaises(ValueError):
            hp.validate(answer("candidates"), "candidates", list(CATALOGUE), [])

    def test_goal_and_rules_are_the_reference_ones(self):
        self.assertIn("efficiently", hp.GOAL)
        for mode in hp.MODES:
            prompt = hp.system_prompt(mode, CATALOGUE, hp.card(PROFILE, "Bread: brown bread."))
            self.assertIn(hp.GOAL, prompt)
            self.assertIn(hp.MODE_RULE[mode], prompt)
            self.assertIn("PlaceCheese_swiss", prompt)
            self.assertIn("Bread: brown bread.", prompt)


class ValidateTests(unittest.TestCase):
    def test_wait_without_duration_uses_existing_default_and_preserves_speech(self):
        response = answer("candidates")
        response["command"] = dict(type="wait", task_id=None, destination=None)
        hp.validate(response, "candidates", list(CATALOGUE), [])
        self.assertIsNone(response["command"]["duration_s"])
        self.assertEqual(hp.wait_seconds(response["command"]), hp.DEFAULT_WAIT_S)
        self.assertEqual(response["partner_message"], "Could you get the pickles?")

        response["command"] = dict(type="wait")
        hp.validate(response, "candidates", list(CATALOGUE), [])
        self.assertEqual(response["command"], dict(type="wait", task_id=None, duration_s=None))

        response["command"] = dict(type="continue", task_id=None, destination=None)
        with self.assertRaisesRegex(ValueError, "duration_s"):
            hp.validate(response, "candidates", list(CATALOGUE), [])

    def test_candidates_must_be_available(self):
        hp.validate(answer("candidates"), "candidates", list(CATALOGUE), ["PlaceBottomBread_brown"])
        with self.assertRaises(ValueError):
            hp.validate(answer("candidates"), "candidates", list(CATALOGUE), ["PlaceCheese_swiss"])

    def test_wait_needs_null_task(self):
        a = answer("candidates")
        a["command"] = dict(type="wait", task_id="PlaceCheese_swiss", duration_s=3)
        with self.assertRaises(ValueError):
            hp.validate(a, "candidates", list(CATALOGUE), list(CATALOGUE))

    def test_parse_rejects_text_outside(self):
        self.assertEqual(hp.parse_json('```json\n{"a": 1}\n```'), {"a": 1})
        with self.assertRaises(ValueError):
            hp.parse_json('Sure! {"a": 1}')


class QwenHumanTests(unittest.TestCase):
    def test_repair_includes_engine_reason_even_if_format_error_is_first(self):
        invalid = answer("candidates")
        invalid["command"]["destination"] = "plate"
        repaired = answer("candidates")
        repaired["command"] = dict(type="wait", task_id=None, duration_s=1)
        server = FakeServer([json.dumps(invalid), json.dumps(repaired)])
        obs = observation([])
        reason = "support is moving; wait for it to stop"
        obs["human_engine"]["blocked_tasks"] = {"PlaceBottomBread_brown": reason}
        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(Path(tmp), "candidates", CATALOGUE, "card", "http://x", "fake", client=server)
            result = q.decide(obs, [])
        self.assertIn(reason, server.bodies[1]["retry"]["error"])
        self.assertEqual(json.loads(server.bodies[1]["retry"]["previous"]), {"command": invalid["command"]})
        self.assertIn("Do not repeat the rejected", server.bodies[1]["retry"]["error"])
        self.assertEqual(result["command"]["type"], "wait")

    def test_partner_estimate_persists_updates_and_clears_without_masking_tasks(self):
        job = {
            "task": "place bottom bread on plate",
            "status": "planned",
            "evidence": "partner agreed",
            "reserved_tasks": [],
        }
        updated = dict(job, status="blocked", evidence="bread has stayed in the same grasp across images")
        responses = [dict(answer("candidates"), partner_work=[job])]
        responses += [dict(answer("candidates"), partner_work=[job]) for _ in range(5)]
        responses += [dict(answer("candidates"), partner_work=[updated]), dict(answer("candidates"), partner_work=[])]
        server = FakeServer([json.dumps(r) for r in responses])
        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(Path(tmp), "candidates", CATALOGUE, "card", "http://x", "fake", client=server)
            obs = observation(["PlaceBottomBread_brown"])
            for k in range(6):
                obs["sim_time_s"] = float(k)
                out = q.decide(obs, [])
                self.assertEqual(out["command"]["type"], "start_task")
                self.assertIsNone(out["error"])
            text = q.user_text(obs)
            self.assertIn('"observed_at_s": 5.0', text)
            self.assertIn('"partner_work": ' + json.dumps([job]), text)
            self.assertGreater(text.index("YOUR PREVIOUS PARTNER ESTIMATE"), text.index("CURRENT MEASURED FACTS"))
            q.decide(obs, [])
            self.assertIn(json.dumps([updated]), q.user_text(obs))
            q.decide(obs, [])
            text = q.user_text(obs)
            self.assertIn('"partner_work": []', text)
            self.assertNotIn('"evidence": "partner agreed"', text)
            saved = json.loads((Path(tmp) / "decision-006" / "response.json").read_text())
            self.assertEqual(saved["partner_work"], [updated])
        prompt = hp.system_prompt("candidates", CATALOGUE, "card")
        self.assertIn("delivered dialogue", prompt)
        self.assertIn("recovery is needed", prompt)
        self.assertIn("partner_work is []", hp.solo_system_prompt(CATALOGUE, "card", "table"))

    def test_wait_default_avoids_repair_and_records_normalization(self):
        response = answer("candidates")
        response["command"] = dict(type="wait", task_id=None, destination=None)
        server = FakeServer([json.dumps(response)])
        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(Path(tmp), "candidates", CATALOGUE, "card", "http://x", "fake", client=server)
            out = q.decide(observation([]), [])
            saved = json.loads((Path(tmp) / "decision-000" / "raw_response.json").read_text())
        self.assertEqual(len(server.bodies), 1)
        self.assertEqual(out["command_source"], "qwen")
        self.assertEqual(out["defaulted_command_fields"], ["duration_s"])
        self.assertEqual(out["partner_message"], response["partner_message"])
        self.assertNotIn("duration_s", json.loads(saved["text"])["command"])

    def test_wait_without_task_and_duration_records_both_defaults(self):
        response = answer("candidates")
        response["command"] = dict(type="wait")
        server = FakeServer([json.dumps(response)])
        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(Path(tmp), "candidates", CATALOGUE, "card", "http://x", "fake", client=server)
            out = q.decide(observation([]), [])
        self.assertEqual(out["defaulted_command_fields"], ["task_id", "duration_s"])
        self.assertEqual(hp.wait_seconds(out["command"]), hp.DEFAULT_WAIT_S)
        self.assertEqual(out["partner_message"], response["partner_message"])

    def test_repair_then_valid(self):
        server = FakeServer(['{"type": "object", "properties": {}}', json.dumps(answer("candidates"))])
        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(Path(tmp), "candidates", CATALOGUE, "card", "http://x", "fake", client=server)
            out = q.decide(observation(["PlaceBottomBread_brown"]), [])
        self.assertEqual(out["command_source"], "qwen_repair")
        self.assertIn("retry", server.bodies[1])
        self.assertEqual(out["command"]["task_id"], "PlaceBottomBread_brown")

    def test_two_invalid_answers_hold_the_motion(self):
        server = FakeServer(["nope", "still nope"])
        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(Path(tmp), "candidates", CATALOGUE, "card", "http://x", "fake", client=server)
            out = q.decide(observation(), [])
        self.assertEqual(out["command_source"], "invalid_output_hold")
        self.assertIsNone(out["command"])

    def test_history_uses_current_measurements_without_old_observation_menus(self):
        texts = [json.dumps(answer("candidates"))] * 7
        server = FakeServer(texts)
        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(Path(tmp), "candidates", CATALOGUE, "card", "http://x", "fake", client=server)
            for k in range(6):
                obs = observation(list(CATALOGUE))
                obs["observation_id"], obs["own_state"] = k, dict(base=[k, 0, 0])
                q.decide(obs, [])
            current = dict(observation(), own_state=dict(base=[99, 0, 0]))
            text = q.user_text(current)
        self.assertEqual(text.count('"own_state"'), 1)
        self.assertIn('"base": [99, 0, 0]', text)
        self.assertNotIn("PREVIOUS OBSERVATION", text)


class FailureCountTests(unittest.TestCase):

    def test_hallucinated_claims(self):
        self.assertEqual(
            hp.hallucinated_claims("The bottom bread is on the plate.", {"bottom_bread": False}), ["bottom_bread"]
        )
        self.assertEqual(
            hp.hallucinated_claims("The bottom bread is not on the plate yet.", {"bottom_bread": False}), []
        )
        self.assertEqual(hp.hallucinated_claims("The bread is on the plate.", {"bottom_bread": True}), [])

    def test_future_plan_keeps_wait_without_repair(self):
        bad = dict(
            goal_complete=False,
            assessment="Turkey is missing",
            partner_work=[],
            intent="Wait",
            command=dict(type="wait", task_id=None, duration_s=2),
            partner_message="Yes, put the Swiss cheese on the toast, then I will add the turkey.",
        )
        calls = []

        def server(body):
            calls.append(body)
            return dict(answer_text=json.dumps(bad))

        obs = dict(running_skill=None, human_engine=dict(available_tasks=[]))
        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(Path(tmp), "candidates", CATALOGUE, "card", "http://x", "fake", client=server)
            result = q.decide(obs, [])
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["partner_message"], bad["partner_message"])
        self.assertEqual(result["command"]["type"], "wait")
        self.assertEqual(result["command_source"], "qwen")

    def test_asks_preference(self):
        self.assertTrue(hp.asks_preference("Which bread does she like?"))
        self.assertFalse(hp.asks_preference("I will place the bread."))


class SkillHelperTests(unittest.TestCase):
    def test_generated_hand_commands_keep_frame_values_and_order(self):
        from types import SimpleNamespace as NS

        rotation = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        origin = np.array([1.0, 2.0, 3.0])
        human = NS(
            frame=NS(
                point=lambda world: rotation @ (world - origin),
                world_point=lambda point: origin + rotation.T @ point,
                rotation=lambda world: rotation @ world,
            ),
            body=NS(pinch=lambda side: np.array([0.25, -0.5, 1.0])),
            holding=lambda item: "r",
            wrist_rotation={"r": None},
            _hand_pose=lambda side: (np.zeros(3), np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])),
        )
        side = sk.holder("bread")
        steps = [
            sk.to_point(lambda h: np.array([1.5, 2.25, 4.0]), side, gripper=0.75),
            sk.up(side, 0.125),
            sk.grip(side, 1.0),
        ]
        self.assertEqual(
            [step(human) for step in steps],
            [
                {"r": {"x": 0.25, "y": -0.5, "z": 1.0, "gripper": 0.75}},
                {"r": {"x": 0.25, "y": -0.5, "z": 1.125}},
                {"r": {"gripper": 1.0}},
            ],
        )
        tilt = sk.tilt_steps("bread", [0, 0, 1], 90, where=lambda h: np.array([2.25, 3.0, 4.75]))
        self.assertEqual([step(human) for step in tilt], [{"r": {"x": 1.0, "y": -1.25, "z": 1.75}}])
        expected = rotation @ sk.rotation_about([0, 0, 1], np.pi / 2) @ human._hand_pose("r")[1]
        np.testing.assert_allclose(human.wrist_rotation["r"], expected, rtol=0, atol=1e-15)

    def test_labels_to_hands(self):
        out = sk.by_hand_from_labels({"right_x": 0.1, "right_z": 1.0, "left_gripper": 0.0, "left_y": None})
        self.assertEqual(out, {"r": {"x": 0.1, "z": 1.0}, "l": {"gripper": 0.0}})

    def test_standin_preserves_opposite_hand_clearance(self):
        from cooke.human.scripted_human import position_error

        goals = sk.by_hand_from_labels(
            {
                "right_x": 0.1,
                "right_z": 1.0,
                "left_x": -0.2,
                "left_y": 0.63,
                "left_z": 1.1,
                "left_clearance": (0.63, 1.1),
            }
        )
        self.assertEqual(goals["r"], {"x": 0.1, "z": 1.0})
        self.assertEqual(goals["l"]["clearance"], (0.63, 1.1))
        target = np.array([-0.2, 0.63, 1.1])
        self.assertEqual(position_error(np.array([0.0, 0.65, 1.12]), target, goals["l"]), 0.0)
        self.assertGreater(position_error(np.array([0.0, 0.60, 1.12]), target, goals["l"]), 0.0)

    def test_rotation_about(self):
        R = sk.rotation_about([0, 0, 2.0], np.pi / 2)
        np.testing.assert_allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-9)


class ReviewFixTests(unittest.TestCase):
    """Regressions found in a code review."""

    def test_wrong_answers_skip_bottle_landmarks(self):
        msgs = [dict(who="robot", text="Which red bottle is the ketchup?"),
                dict(who="person", text="The ketchup is at the end of the row next to the mustard; the hot sauce is "
                     "between the mustard and the mayo.")]  # fmt: skip
        self.assertEqual(hp.wrong_answers(msgs, PROFILE), 0)
        msgs = [dict(who="robot", text="Which sauce?"), dict(who="person", text="Mustard please.")]
        self.assertEqual(hp.wrong_answers(msgs, dict(PROFILE, sauces=["ketchup"])), 1)


if __name__ == "__main__":
    unittest.main()


class ClearActionDialogueTests(unittest.TestCase):
    def test_robot_partner_preparation_waits_for_actual_toasted_bottom(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from test_skill_contract import ingredient_scene

        scene, _ = ingredient_scene()
        scene.engine.profile["toast"] = "light"
        scene.engine.state["sandwich"]["bottom"] = None
        with (
            patch.object(skill_geometry, "bottom_bread", return_value=None) as bottom,
            patch.object(skill_phases, "pick_from", return_value="cheese"),
            patch("cooke.human.bowl_skill_motion.bowl_pick", return_value=[]),
            patch("cooke.human.bowl_skill_motion.bowl_place", return_value=[]),
        ):
            phases, info = sk.plan("PlaceCheese_swiss", scene, SimpleNamespace())
            self.assertTrue(info["prepare_ahead"])
            gate = next(p["until"] for p in phases if p.get("wait_reason") == "placement_admission")
            self.assertFalse(gate(None))
            bottom.return_value = "bottom"
            scene.engine.state["sandwich"] = dict(
                bottom="bottom",
                closed=False,
                bread_colours=["brown"],
                toast=["none"],
                inside={},
                sauces=[],
                stack=["bottom"],
            )
            self.assertFalse(gate(None))
            scene.engine.state["sandwich"]["toast"] = ["light"]
            self.assertTrue(gate(None))
            scene.robot_partner_present = False
            bottom.return_value = None
            with self.assertRaises(sk.SkillError):
                sk.plan("PlaceCheese_swiss", scene, SimpleNamespace())

    def test_model_names_round_trip_to_executor(self):
        response = answer("candidates")
        response["command"]["task_id"] = "LoadBrownBreadIntoToaster"
        server = FakeServer([json.dumps(response)])
        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(
                Path(tmp),
                "candidates",
                {"ToastBread_brown": "put bread into slot"},
                "card",
                "http://x",
                "fake",
                client=server,
            )
            out = q.decide(observation(["ToastBread_brown"]), [])
        self.assertEqual(out["command"]["task_id"], "ToastBread_brown")
        self.assertIn("LoadBrownBreadIntoToaster", server.bodies[0]["user_text"])
        self.assertNotIn("ToastBread_brown", server.bodies[0]["system"])

    def test_question_does_not_force_speech_or_repair(self):
        first = dict(
            goal_complete=False,
            assessment="Loading bread.",
            partner_work=[],
            intent="Continue.",
            command=dict(type="continue", task_id=None, duration_s=None),
            partner_message=None,
        )
        server = FakeServer([json.dumps(first)])
        obs = observation([])
        obs.update(
            running_skill="ToastBread_brown",
            own_action_running=True,
            partner_messages=[dict(text="Which bottle is ketchup?")],
        )
        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(
                Path(tmp), "candidates", {"ToastBread_brown": "load bread"}, "card", "http://x", "fake", client=server
            )
            out = q.decide(obs, [])
        self.assertEqual(out["command"]["type"], "continue")
        self.assertIsNone(out["partner_message"])
        self.assertEqual(out["command_source"], "qwen")
        self.assertEqual(len(server.bodies), 1)


class ObstructionPolicyTest(unittest.TestCase):
    def test_busy_human_can_wait_silently_using_delivered_obstruction_context(self):
        answer = dict(
            goal_complete=False,
            assessment="The robot is moving out of my way.",
            partner_work=[],
            intent="Wait briefly.",
            command=dict(type="wait", task_id=None, duration_s=2),
            partner_message=None,
        )
        server = FakeServer([json.dumps(answer)])
        obs = observation([])
        obs.update(
            running_skill="ToastBread_brown",
            own_action_running=True,
            obstruction=dict(
                blocked=True, wait_s=1.0, last_own_utterance=None, partner_replies=[dict(t=1, text="Moving aside.")]
            ),
            robot_observed=dict(hands={"left": dict(position_xyz=[0, 0, 1], velocity_xyz=[0, 0.1, 0])}),
        )
        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(
                Path(tmp), "candidates", {"ToastBread_brown": "load bread"}, "card", "http://x", "fake", client=server
            )
            result = q.decide(obs, [])
        self.assertEqual(result["command"]["type"], "wait")
        self.assertEqual(result["command"]["duration_s"], 2)
        self.assertIsNone(result["partner_message"])
        self.assertEqual(len(server.bodies), 1)
        self.assertIn("Use English for spoken messages", server.bodies[0]["system"])
        self.assertIn("robot_observed", server.bodies[0]["user_text"])
