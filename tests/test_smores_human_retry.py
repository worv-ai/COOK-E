"""Human failure feedback (cause categories) and same-signature retry guard; no API, no physics step."""

from copy import deepcopy
import json
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import mujoco

from scripts.run.smores.human_coordination import (
    RETRY_POLICY_PATH,
    GeomCatalog,
    GeomMotion,
    HumanRetryGuard,
    classify_failure,
    load_retry_policy,
)
from scripts.run.smores.human_prompt import interface, model_observation
from scripts.run.smores.run import Episode, ROOT
from cooke.human import human_policy as hp
from test_smores_human_timing import fixture, episode

WORKTOP_REFUSAL = "current recovery segment refused: ['current recovery payload sweep intersects @geom:{}']"
SCENE = """<mujoco><worldbody>
  <body name="kitchen_preparation_counter_island_main">
    <geom name="kitchen_preparation_counter_island_top_0" type="box" size=".25 .56 .025" pos=".76 -.31 -.04"/></body>
  <body name="prop_grill"><geom name="prop_grill_foot_nl" type="box" size=".05 .05 .05" pos=".35 .31 0"/></body>
  <body name="robot_rig" pos="1.13 0 0">
    <body name="yam_left_base" pos="0 -.3 0"><geom name="yam_left_base_collision_0" type="box" size=".04 .04 .1"/>
      <body name="yam_left_gripper" pos="-.5 .2 .2"><joint type="hinge"/>
        <geom name="yam_left_gripper_collision_0" type="box" size=".03 .04 .05"/>
        <body name="yam_left_tip_left"><geom name="yam_left_tip_left_body" type="box" size=".03 .01 .02"/></body>
      </body></body>
    <body name="yam_right_base" pos="0 .3 0"><body name="yam_right_link3"><joint type="hinge"/>
      <geom name="yam_right_link3_collision_0" type="box" size=".04 .06 .17"/></body></body>
  </body>
  <body name="base"><body name="r_upper_arm_pitch" pos="0 .3 .2"><joint type="hinge"/>
    <geom name="human_arm" type="capsule" size=".04 .1"/></body></body>
  <body name="prop_cracker_bottom_02" pos=".6 -.08 .02"><freejoint/>
    <geom name="cracker_geom" type="box" size=".03 .03 .005"/></body>
</worldbody></mujoco>"""


def tiny_scene():
    model = mujoco.MjModel.from_xml_string(SCENE)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    catalog = GeomCatalog(model, {"cracker_bottom_02": model.body("prop_cracker_bottom_02").id})
    ids = {
        name: model.geom(name).id
        for name in (
            "kitchen_preparation_counter_island_top_0",
            "prop_grill_foot_nl",
            "yam_left_tip_left_body",
            "yam_left_gripper_collision_0",
            "yam_right_link3_collision_0",
            "human_arm",
            "cracker_geom",
        )
    }
    return model, data, catalog, ids


def policy():
    return load_retry_policy(ROOT / RETRY_POLICY_PATH)[0]


def physical_filter(physical, details):
    return (
        dict(physical),
        deepcopy(details),
        dict(task_admission={t: dict(admitted=not why) for t, why in physical.items()}),
    )


def guarded(choose="PlaceChocolate", dose=5.0, dialogue=True):
    """Production Episode methods on the shared timing fixture plus a tiny native scene for geoms."""
    c = fixture(dose)
    c.offers["PlaceChocolate"] = dict(item="s1", rack=None, plate=1, material="choc")
    c.offers["ParkHeldMaterial"] = dict(item="s1", rack=None, plate=None, material="choc")
    c.executor.human.attached = {"choc": ("right", None, None)}
    seed, calls, observations = episode(c, choose)
    e = Episode.__new__(Episode)
    e.__dict__.update(seed.__dict__)
    model, data, catalog, ids = tiny_scene()
    c.data.geom_xpos = data.geom_xpos.copy()
    e.spec = dict(e.spec, dialogue_enabled=dialogue)
    e.geom_catalog, e.geom_motion = catalog, GeomMotion(1.0, 0.1)
    e.retry_guard = HumanRetryGuard(policy())
    e.conditional_wait = e.last_wake_reason = None
    e.robot = NS(executor=NS(busy=False))
    return e, c, calls, observations, ids


def fail(e, ids, now=100.0, task="PlaceChocolate", **result):
    row = dict(task=task, ok=False, motion_ok=False, task_satisfied=False)
    row.update(result or dict(motion_error=WORKTOP_REFUSAL.format(ids["kitchen_preparation_counter_island_top_0"])))
    previous = dict(task=task, info=dict(item="s1", plate=1, material="choc"))
    return e.note_human_result(previous, row, now)


def robot_blocked(ids):
    return dict(
        motion_error="physical obstruction: protected_or_owned_obstruction",
        recovery_events=[
            dict(
                branch="obstruction_blocked",
                reason="protected_or_owned_obstruction",
                blockers=[f"@geom:{ids['yam_left_gripper_collision_0']}", f"@geom:{ids['yam_left_tip_left_body']}"],
            )
        ],
    )


class CauseCategories(unittest.TestCase):
    def test_policy_file_is_complete_and_finite(self):
        p = policy()
        self.assertEqual((p.unchanged_retry_limit_movable, p.unchanged_retry_limit_fixed), (0, 1))
        self.assertIsNone(p.conditional_wait_hard_cap_s)
        self.assertGreater(p.conditional_wait_min_s, 0)

    def test_tiny_scene_identities(self):
        _, _, catalog, ids = tiny_scene()
        self.assertEqual(catalog.identity(ids["kitchen_preparation_counter_island_top_0"])["cause"], "fixed_worktop")
        self.assertEqual(catalog.identity(ids["prop_grill_foot_nl"])["cause"], "fixed_heater")
        foot = catalog.identity(ids["prop_grill_foot_nl"])["label"]
        self.assertIn("stand foot of the heater", foot)
        self.assertIn("low on the worktop", foot)
        self.assertNotIn("the overhead heater", foot)
        left = catalog.identity(ids["yam_left_tip_left_body"])
        self.assertEqual((left["cause"], left["side"], left["part"]), ("robot_left_hand", "left", "hand"))
        self.assertIn("on your right as you face the robot", left["label"])
        right = catalog.identity(ids["yam_right_link3_collision_0"])
        self.assertEqual(right["cause"], "robot_right_arm")
        self.assertEqual(catalog.identity(ids["human_arm"])["family"], "own_body")
        material = catalog.identity(ids["cracker_geom"])
        self.assertEqual((material["cause"], material["item"]), ("other_material", "cracker_bottom_02"))
        self.assertEqual(
            set(catalog.robot_geoms),
            {ids[k] for k in ("yam_left_tip_left_body", "yam_left_gripper_collision_0", "yam_right_link3_collision_0")}
            | {catalog.model.geom("yam_left_base_collision_0").id},
        )

    def test_structured_blocker_role_is_preferred_over_reason_text(self):
        _, data, catalog, ids = tiny_scene()
        result = dict(
            blocker_role="robot",
            blocker_geom=ids["yam_left_tip_left_body"],
            motion_error=WORKTOP_REFUSAL.format(ids["kitchen_preparation_counter_island_top_0"]),
        )
        failure = classify_failure(
            result, task="PlaceChocolate", item="choc", catalog=catalog, geom_xpos=data.geom_xpos
        )
        self.assertEqual(
            (failure["family"], failure["cause"], failure["evidence_source"]),
            ("robot", "robot_left_hand", "structured"),
        )
        failure = classify_failure(dict(blocker_role="fixture"), task="PlaceChocolate", item="choc", catalog=catalog)
        self.assertEqual((failure["family"], failure["movable"]), ("fixed", False))
        self.assertNotIn("@geom", failure["text"])

    def test_fallback_reason_text_and_recovery_blockers(self):
        _, data, catalog, ids = tiny_scene()
        worktop = classify_failure(
            dict(motion_error=WORKTOP_REFUSAL.format(ids["kitchen_preparation_counter_island_top_0"])),
            task="PlaceChocolate",
            item="chocolate_03",
            catalog=catalog,
        )
        self.assertEqual((worktop["cause"], worktop["evidence_source"]), ("fixed_worktop", "reason_text"))
        self.assertIn("fixed worktop", worktop["text"])
        self.assertIn("not the robot", worktop["text"])
        robot = classify_failure(
            robot_blocked(ids),
            task="PlaceChocolate",
            item="chocolate_03",
            catalog=catalog,
            destination="central shared board, position 2 counting from the overhead heater",
            destination_xy=data.geom_xpos[ids["yam_left_tip_left_body"]][:2],
            geom_xpos=data.geom_xpos,
            near_destination_m=0.1,
        )
        self.assertEqual(robot["cause"], "robot_left_hand")
        self.assertTrue(robot["robot_at_destination"])
        self.assertIn(
            "is at your destination (central shared board, position 2 counting from the overhead heater)", robot["text"]
        )
        material = classify_failure(
            dict(recovery_events=[dict(blockers=["cracker_bottom_02"])]),
            task="PlaceChocolate",
            item="chocolate_03",
            catalog=catalog,
            known_items={"cracker_bottom_02"},
        )
        self.assertEqual(material["cause"], "other_material")
        effect = classify_failure(
            dict(
                motion_error="execution did not reach the task goal: not released",
                task_evaluation=dict(missing=[["released", "choc"]]),
            ),
            task="PlaceChocolate",
            item="choc",
            catalog=catalog,
        )
        self.assertEqual((effect["cause"], effect["missing_conditions"]), ("effect_not_reached", ["released"]))
        self.assertEqual(classify_failure({}, task="X", item="y")["cause"], "unidentified")


class RetryGuard(unittest.TestCase):
    def test_unchanged_same_signature_is_not_reoffered_and_park_returns(self):
        e, c, calls, observations, ids = guarded()
        physical = dict(PlaceChocolate="", ParkHeldMaterial="", PlaceBottomCracker="")
        c.agent.candidates = lambda **kwargs: dict(physical)
        c.agent.candidate_details = {t: deepcopy(c.offers[t]) for t in physical}
        with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
            before = e.human_candidates()
            self.assertIn("last resort", before["ParkHeldMaterial"])
            self.assertEqual(fail(e, ids)["count"], 1)
            c.agent.candidate_details = {t: deepcopy(c.offers[t]) for t in physical}
            once = e.human_candidates()
            self.assertEqual(once["PlaceChocolate"], "")
            self.assertEqual(once["ParkHeldMaterial"], "")
            self.assertEqual(fail(e, ids, now=100.01)["count"], 2)
            c.agent.candidate_details = {t: deepcopy(c.offers[t]) for t in physical}
            after = e.human_candidates()
        self.assertTrue(after["PlaceChocolate"].startswith("not offered now"))
        self.assertIn("fixture itself never moves", after["PlaceChocolate"])
        self.assertNotIn("PlaceChocolate", c.agent.candidate_details)
        self.assertEqual(after["ParkHeldMaterial"], "")
        self.assertEqual(after["PlaceBottomCracker"], "")
        self.assertEqual(
            e.human_timing_admission["parking_last_resort"]["kept_during_failure"], ["PlaceChocolate", "choc"]
        )
        self.assertFalse(e.human_timing_admission["task_admission"]["PlaceChocolate"]["admitted"])

    def test_model_choosing_the_blocked_command_is_rejected_without_a_tick_loop(self):
        e, c, calls, observations, ids = guarded()
        fail(e, ids)
        fail(e, ids, now=100.0)
        with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
            e.human_control(100.0, skill_ended=True)
        self.assertEqual(calls, [])
        self.assertTrue(e.command_results[-1]["reason"].startswith("not offered now"))
        self.assertGreaterEqual(e.next_human - 100.0, 0.25 - 1e-9)
        feedback = observations[0]["failure_feedback"]
        self.assertEqual(feedback["cause_category"], "fixed_worktop")
        self.assertFalse(feedback["same_command_offered_now"])
        self.assertIn("waiting does not change a fixed obstacle", feedback["options_now"])

    def test_consecutive_count_and_signature_reset(self):
        e, c, _, _, ids = guarded()
        self.assertEqual(fail(e, ids)["count"], 1)
        self.assertEqual(fail(e, ids, now=100.01)["count"], 2)
        self.assertEqual(fail(e, ids, now=100.02, **robot_blocked(ids))["count"], 1)
        self.assertEqual([row["consecutive"] for row in e.retry_guard.log], [1, 2, 1])
        self.assertEqual([row["kind"] for row in c.runtime.events].count("human_failure_feedback"), 3)

    def test_held_items_change_reoffers_and_success_clears(self):
        e, c, _, _, ids = guarded()
        fail(e, ids)
        fail(e, ids)
        with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
            self.assertTrue(e.human_candidates()["PlaceChocolate"].startswith("not offered now"))
            c.executor.human.attached = {}
            self.assertEqual(e.human_candidates()["PlaceChocolate"], "")
            c.executor.human.attached = {"choc": ("right", None, None)}
            e.note_human_result(
                dict(task="ParkHeldMaterial", info=dict(item="s1", material="choc")),
                dict(task="ParkHeldMaterial", ok=True, motion_ok=True, task_satisfied=True),
                101.0,
            )
            self.assertEqual(e.human_candidates()["PlaceChocolate"], "")
        self.assertEqual(e.retry_guard.records, {})

    def test_robot_blocker_conditional_wait_released_when_blocker_moves(self):
        e, c, calls, observations, ids = guarded()
        e.robot.executor.busy = True
        fail(e, ids, **robot_blocked(ids))
        decisions = []
        c.agent.decide = lambda observation, images: (
            decisions.append(deepcopy(observation))
            or dict(command=dict(type="wait", duration_s=30.0), partner_message=None)
        )
        with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
            e.human_control(100.0, skill_ended=True)
            feedback = decisions[0]["failure_feedback"]
            self.assertEqual(feedback["cause_category"], "robot_left_hand")
            self.assertTrue(feedback["robot_moving_now"])
            self.assertFalse(feedback["obstacle_moved_since_failure"])
            self.assertIn("conditional_wait", feedback)
            self.assertIn("PlaceChocolate", decisions[0]["human_engine"]["blocked_tasks"])
            self.assertAlmostEqual(e.next_human, 100.0 + e.conditional_wait_limit()["max_s"])
            self.assertIsNotNone(e.conditional_wait)
            e.human_control(100.5)
            self.assertEqual(len(decisions), 1)
            c.data.geom_xpos[ids["yam_left_tip_left_body"]] += [0.0, 0.0, 0.05]
            c.data.geom_xpos[ids["yam_left_gripper_collision_0"]] += [0.0, 0.0, 0.05]
            e.human_control(100.7)
        self.assertEqual(len(decisions), 2)
        second = decisions[1]
        self.assertIn("moved away", second["failure_feedback"]["woken_by"])
        self.assertTrue(second["failure_feedback"]["obstacle_moved_since_failure"])
        self.assertIn("PlaceChocolate", second["human_engine"]["available_tasks"])
        kinds = [(row["kind"], row.get("phase")) for row in c.runtime.events if row["kind"] == "human_conditional_wait"]
        self.assertEqual(kinds[:2], [("human_conditional_wait", "started"), ("human_conditional_wait", "woken")])

    def test_robot_motion_end_wakes_but_unmoved_blocker_stays_blocked(self):
        e, c, _, _, ids = guarded()
        e.robot.executor.busy = True
        fail(e, ids, **robot_blocked(ids))
        decisions = []
        c.agent.decide = lambda observation, images: (
            decisions.append(deepcopy(observation))
            or dict(command=dict(type="wait", duration_s=4.0), partner_message=None)
        )
        with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
            e.human_control(100.0, skill_ended=True)
            self.assertAlmostEqual(e.next_human, 100.0 + min(4.0, e.conditional_wait_limit()["max_s"]))
            e.robot.executor.busy = False
            e.human_control(101.0)
        self.assertEqual(len(decisions), 2)
        self.assertEqual(decisions[1]["failure_feedback"]["woken_by"], "the robot's current motion ended")
        self.assertIn("PlaceChocolate", decisions[1]["human_engine"]["blocked_tasks"])

    def test_upper_bound_returns_to_a_decision(self):
        e, c, _, _, ids = guarded()
        fail(e, ids, **robot_blocked(ids))
        decisions = []
        c.agent.decide = lambda observation, images: (
            decisions.append(deepcopy(observation))
            or dict(command=dict(type="wait", duration_s=2.0), partner_message=None)
        )
        with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
            e.human_control(100.0, skill_ended=True)
            e.human_control(101.0)
            self.assertEqual(len(decisions), 1)
            e.human_control(102.0)
        self.assertEqual(len(decisions), 2)
        self.assertEqual(decisions[1]["failure_feedback"]["woken_by"], "upper bound reached; the condition was not met")
        self.assertIn("PlaceChocolate", decisions[1]["human_engine"]["blocked_tasks"])
        self.assertEqual(decisions[1]["failure_feedback"]["same_cause_consecutive_failures"], 1)

    def test_fixed_obstacle_wait_is_an_ordinary_model_wait(self):
        e, c, _, _, ids = guarded()
        fail(e, ids)
        c.agent.decide = lambda observation, images: dict(
            command=dict(type="wait", duration_s=2.0), partner_message=None
        )
        with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
            e.human_control(100.0, skill_ended=True)
        self.assertIsNone(e.conditional_wait)
        self.assertAlmostEqual(e.next_human, 102.0)

    def test_same_task_bound_to_another_item_is_a_different_command(self):
        e, c, _, observations, ids = guarded()
        e.robot.executor.busy = True
        fail(e, ids, **robot_blocked(ids))
        c.offers["PlaceChocolate"] = dict(item="s1", rack=None, plate=1, material="choc2")
        c.agent.decide = lambda observation, images: (
            observations.append(deepcopy(observation))
            or dict(command=dict(type="wait", duration_s=1.0), partner_message=None)
        )
        with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
            e.human_control(100.0, skill_ended=True)
        feedback = observations[0]["failure_feedback"]
        self.assertIn("PlaceChocolate", observations[0]["human_engine"]["available_tasks"])
        self.assertFalse(feedback["same_command_offered_now"])
        self.assertIn("PlaceChocolate (choc2)", feedback["options_now"][0])

    def test_no_guard_keeps_previous_behavior(self):
        c = fixture(5.0)
        seed, _, _ = episode(c)
        e = Episode.__new__(Episode)
        e.__dict__.update(seed.__dict__)
        with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
            e.human_candidates()
        self.assertNotIn("retry_guard", e.human_timing_admission)
        self.assertNotIn("kept_during_failure", e.human_timing_admission["parking_last_resort"])


class PromptSnapshot(unittest.TestCase):
    def snapshot(self, e, c, observations):
        observation = observations[0]
        text = hp.QwenHuman.user_text(
            NS(turns=[], dialogue_enabled=True, execution_context=interface()["execution_guidance"]), observation
        )
        out = os.environ.get("SMORES_RETRY_SNAPSHOT")
        if out:
            with open(out, "a") as handle:
                handle.write(
                    json.dumps(
                        dict(
                            failure_feedback=observation["failure_feedback"],
                            blocked_tasks=observation["human_engine"]["blocked_tasks"],
                        ),
                        indent=1,
                    )
                    + "\n"
                )
        return text

    def test_cause_category_reaches_the_human_model_text(self):
        for name, result in (("worktop", None), ("robot", "robot")):
            with self.subTest(name=name):
                e, c, _, observations, ids = guarded()
                e.robot.executor.busy = True
                for _ in range(1 if result else 2):
                    fail(e, ids, **(robot_blocked(ids) if result else {}))
                with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
                    e.human_control(100.0, skill_ended=True)
                text = self.snapshot(e, c, observations)
                current = json.loads(text.split("CURRENT OBSERVATION ", 1)[1].split("\n", 1)[0])
                feedback = current["failure_feedback"]
                self.assertIn("failure_feedback, when present", text)
                self.assertNotIn("@geom", text)
                self.assertNotIn("blocker_geoms", text)
                if name == "worktop":
                    self.assertEqual(feedback["cause_category"], "fixed_worktop")
                    self.assertIn("fixed worktop (the counter surface under the boards)", feedback["what_happened"])
                    self.assertFalse(feedback["obstacle_can_move"])
                else:
                    self.assertEqual(feedback["cause_category"], "robot_left_hand")
                    self.assertIn("the robot's own left hand", feedback["what_happened"])
                    self.assertTrue(
                        any(
                            row.startswith("ask the robot (partner_message) to move its hand/arm away")
                            for row in feedback["options_now"]
                        )
                    )
                self.assertIn("not offered now", current["human_engine"]["blocked_tasks"]["PlaceChocolate"])

    def test_grounded_projection_keeps_failure_feedback(self):
        e, c, _, observations, ids = guarded()
        fail(e, ids)
        with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
            e.human_control(100.0, skill_ended=True)
        observation = dict(deepcopy(observations[0]), human_coordination={})
        timing = (observation.get("human_thermal") or {}).get("estimated_timing") or {}
        if timing.get("held_chain_options") is None and "held_chain_options" in timing:
            timing["held_chain_options"] = []
        self.assertEqual(model_observation(observation)["failure_feedback"], observations[0]["failure_feedback"])


if __name__ == "__main__":
    unittest.main()
