"""Regressions observed in the interrupted 16-episode model comparison."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jsonschema
import numpy as np

from cooke.robot import model_robot_eef as robot
from cooke.human.bowl_skill_motion import bowl_place
from cooke.human import human_policy as policy
from cooke.human import human_skills as skills
from cooke.human.human_agent import HumanAgent
from cooke.tasks.state_rules import item_progress, progress_view


class ContractTest(unittest.TestCase):
    def test_wire_command_schema_rejects_recorded_null_task(self):
        schema = policy.schema("candidates", ["PlaceCheese_swiss"])["properties"]["command"]
        for command in (
            dict(type="start_task", task_id=None, duration_s=None),
            dict(type="continue", task_id=None, duration_s=None, destination="board"),
            dict(type="put_down", task_id=None, duration_s=None),
        ):
            with self.subTest(command=command), self.assertRaises(jsonschema.ValidationError):
                jsonschema.validate(command, schema)
        for command in (
            dict(type="start_task", task_id="PlaceCheese_swiss", duration_s=None),
            dict(type="wait", task_id=None, duration_s=8),
            dict(type="continue", task_id=None, duration_s=None),
            dict(type="put_down", task_id=None, duration_s=None, destination="board"),
        ):
            jsonschema.validate(command, schema)

    def test_busy_actor_gets_execution_reason_instead_of_recipe_exclusion(self):
        executor = SimpleNamespace(
            tasks={"PlaceCheese_swiss": "cheese"}, model=None, current={"task": "PlaceCheese_swiss"}
        )
        agent = HumanAgent(executor, {}, scheduler="greedy")
        with patch.object(agent, "schedule", return_value=({}, {}, {})):
            reason = agent.candidates()["PlaceCheese_swiss"]
        self.assertIn("still running", reason)
        self.assertNotIn("not in shared recipe", reason)
        self.assertEqual(agent.candidate_details, {})

    def test_self_collision_uses_model_ownership_without_revealing_names(self):
        owners = {
            "yam_left_link2",
            "yam_left_gripper",
            "yam_right_link2",
            "yam_right_gripper",
            "yam_left_tip_left",
            "custom_link",
            "custom_finger",
        }
        for pair in (
            "yam_left_link2 with yam_left_gripper at 69% of the path",
            "yam_right_link2 with yam_right_gripper at 75% of the path",
            "yam_left_link2 with yam_left_tip_left at 81% of the path",
            "custom_link with custom_finger at 50% of the path",
        ):
            text = robot.refusal_text("left", f"collision (left arm: {pair})", robot_bodies=owners)
            self.assertIn("self-contact", text)
            self.assertIn("% of the path", text)
            self.assertFalse(any(name in text for name in owners))
        external = robot.contact_detail("yam_left_link2 with secret_ketchup, 4 mm", robot_bodies=owners)
        self.assertIn("external object or fixture", external)
        self.assertNotIn("secret", external)
        human = robot.contact_detail("yam_left_link2 with rh_ffdistal, 4 mm", robot_bodies=owners)
        self.assertIn("person's right hand", human)
        execution = robot.outcome_text(
            [("left", "blocked", "custom_link with custom_finger, 4 mm")], robot_bodies=owners
        )
        self.assertIn("self-contact", execution)

    def test_excess_quantity_is_explicit_without_erasing_present_units(self):
        profile = dict(
            bread="brown",
            toast="light",
            cheese="swiss",
            sauces=["ketchup"],
            fillings={"pickle": 2, "turkey": 1},
            must_not=[],
        )
        sandwich = dict(inside={"pickle": 3, "turkey": 1}, bread_colours=["brown"], toast=["light"])
        progress = item_progress(profile, {"sandwich": sandwich})
        self.assertTrue(progress["steps"]["pickle_2"]["done"])
        self.assertFalse(progress["quantities"]["pickle"]["met"])
        self.assertEqual(progress["quantities"]["pickle"]["excess"], 1)
        self.assertIn(
            "remove 1 extra pickle (3 present; exactly 2 required)", progress_view(profile, sandwich)["still_needed"]
        )
        sandwich["inside"]["pickle"] = 2
        self.assertTrue(item_progress(profile, {"sandwich": sandwich})["quantities"]["pickle"]["met"])


class ReleaseTest(unittest.TestCase):
    def test_release_reaches_the_same_clearance_height_that_was_planned(self):
        position = np.array([0.0, 0.0, 0.25])

        def box(item):
            return position - [0.01, 0.01, 0.05], position + [0.01, 0.01, 0.05]

        scene = SimpleNamespace(centre=lambda item: position.copy(), box=box)
        h = SimpleNamespace(
            holding=lambda item: "r",
            release_checks={},
            _emit=lambda *a, **kw: None,
            frame=SimpleNamespace(point=lambda p: p, world_point=lambda p: p),
            body=SimpleNamespace(pinch=lambda side: position.copy()),
            measured_pinch=lambda side: position.copy(),
            model=None,
            data=None,
            hand_geoms={"r": [0]},
        )
        phases = bowl_place(scene, "bottle", lambda: np.array([0.0, 0.0, 0.05]), support_z=lambda: 0.0)
        lower = next(p for p in phases if p.get("name") == "straight down to place")["steps"][0]
        refined = next(p for p in phases if p.get("name") == "lower to the measured support")
        release = next(p for p in phases if p.get("name") == "open then straight up")["steps"][0]
        with patch(
            "cooke.kitchen.props.geom_points",
            side_effect=lambda *a: np.array([[0.0, 0.0, position[2] - 0.079]]),
        ):
            target = lower(h)["r"]
            with self.assertRaises(skills.SkillError):
                release(h)
            position[:] = [target[axis] for axis in ("x", "y", "z")]
            self.assertAlmostEqual(box("bottle")[0][2], 0.033)
            self.assertTrue(refined["until"](h))
            self.assertEqual(release(h), {"r": {"gripper": 1.0}})
            position[2] -= 0.01
            self.assertFalse(refined["until"](h))
            with self.assertRaises(skills.SkillError):
                release(h)
            position[2] += 0.01
            position[0] += 0.04
            with self.assertRaises(skills.SkillError):
                release(h)


class HandChoiceTest(unittest.TestCase):
    def controller(self, phases, *, attached=None, alternate_succeeds=True):
        calls, played, failures = [], [], []
        natural = SimpleNamespace(
            reach_failure={"residual_m": {"r": 0.28}},
            side_for=lambda *a: "r",
            classify=lambda *a: None,
        )

        def move(command, objects):
            calls.append(command)
            if "l" in command and alternate_succeeds:
                return ["accepted frame"], [], "accepted"
            return None, None, "reach failed"

        h = SimpleNamespace(
            queue=phases,
            t0=0,
            failed=None,
            attached=attached or {},
            force_side=None,
            natural=natural,
            frame=SimpleNamespace(point=lambda p: p, world_point=lambda p: p),
            body=SimpleNamespace(pinch=lambda side: np.zeros(3)),
            measured_pinch=lambda side: np.zeros(3),
            objects_h=lambda: {"bread": np.array([0.0, 0.0, 1.0])},
            _move=move,
            _emit=lambda *a, **kw: None,
            _result=lambda *a: None,
            _play=lambda *args: played.append(args),
            _fail=lambda *args: failures.append(args),
            decisions=[],
        )
        return h, calls, played, failures

    def test_other_hand_restarts_source_approach_before_descent(self):
        for prior_approach in (False, True):
            with self.subTest(prior_approach=prior_approach):
                phases = skills.pick_steps("bread", lambda: np.array([0.0, 0.0, 1.0]), "source")
                h, calls, played, failures = self.controller(phases)
                if prior_approach:
                    phases[0]["steps"].pop(0)(h)
                skills.HumanMotionController._decide(h, 0)
                self.assertEqual(list(calls[0]), ["r"])
                self.assertEqual(calls[1], {"l": dict(x=0.0, y=0.0, z=1.08, gripper=1.0)})
                self.assertEqual(len(played), 1)
                self.assertEqual(failures, [])
                self.assertEqual(phases[0]["steps"][0](h), {"l": dict(x=0.0, y=0.0, z=1.0)})
                self.assertEqual(phases[0]["steps"][1](h), {"l": dict(gripper=0.0)})

    def test_held_object_and_destination_do_not_switch_hands(self):
        for holding in (False, True):
            with self.subTest(holding=holding):
                phases = skills.pick_steps("bread", lambda: np.array([0.0, 0.0, 1.0]), "source")
                if not holding:
                    del phases[0]["retry_pick"]
                h, calls, played, failures = self.controller(phases, attached={"cheese": "l"} if holding else None)
                skills.HumanMotionController._decide(h, 0)
                self.assertEqual(len(calls), 1)
                self.assertEqual(played, [])
                self.assertEqual(len(failures), 1)

    def test_both_hands_unreachable_restore_source_selection(self):
        phases = skills.pick_steps("bread", lambda: np.array([0.0, 0.0, 1.0]), "source")
        h, calls, played, failures = self.controller(phases, alternate_succeeds=False)
        skills.HumanMotionController._decide(h, 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(played, [])
        self.assertEqual(len(failures), 1)
        self.assertIsNone(h.force_side)
        self.assertEqual(list(phases[0]["steps"][0](h)), ["r"])


if __name__ == "__main__":
    unittest.main()
