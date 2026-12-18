"""Human behaviour across the four H+R conditions (communication on/off x latency-free/aware).

Production Episode methods on the shared timing/retry fixtures; no API, no physics step.
"""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from scripts.run.smores.human_coordination import classify_failure, conditional_wait_limit
from scripts.run.smores.human_speech import HumanSpeechController
from test_smores_human_retry import fail, guarded, physical_filter, policy, robot_blocked, tiny_scene

CONDITIONS = [(talk, aware) for talk in (True, False) for aware in (False, True)]
LATENCIES = [7., 9., 8.]


def setup(talk, aware, choose="PlaceChocolate"):
    e, c, calls, observations, ids = guarded(choose, dialogue=talk)
    e.spec.update(timing="charged" if aware else "free", human_timing="freeze", robot_replan_s=2.)
    e.robot = NS(executor=NS(busy=True), run=NS(decisions=[dict(latency_s=x) for x in LATENCIES]))
    said = []
    e.talk = NS(since=lambda cursor, who: ([], cursor), log=lambda: [], say=lambda *args: said.append(args))
    return e, c, ids, said


def waiting(c, decisions, duration=60.):
    c.agent.decide = lambda observation, images: (decisions.append(deepcopy(observation)) or
                                                  dict(command=dict(type="wait", duration_s=duration),
                                                       partner_message=None))


class WaitBound(unittest.TestCase):
    def test_bound_follows_observed_robot_response(self):
        p = policy()
        self.assertIsNone(p.conditional_wait_hard_cap_s)
        free = conditional_wait_limit(p, replan_s=2., latencies=LATENCIES, latency_charged=False)
        aware = conditional_wait_limit(p, replan_s=2., latencies=LATENCIES, latency_charged=True)
        other = conditional_wait_limit(p, replan_s=2., latencies=LATENCIES, latency_charged=True, alternatives=True)
        self.assertAlmostEqual(free["max_s"], 1.4 + 2 * 2.)
        self.assertAlmostEqual(aware["max_s"], 1.4 + 2 * (2. + 8.))
        self.assertAlmostEqual(other["max_s"], 1.4 + 1 * (2. + 8.))
        self.assertEqual(aware["basis"]["measured_robot_latency_s"], 8.)
        capped = conditional_wait_limit(replace(p, conditional_wait_hard_cap_s=10.), replan_s=2.,
                                        latencies=LATENCIES, latency_charged=True)
        self.assertEqual(capped["max_s"], 10.)


class FourConditions(unittest.TestCase):
    def test_robot_moves_away_fast_wakes_immediately(self):
        for talk, aware in CONDITIONS:
            with self.subTest(talk=talk, aware=aware):
                e, c, ids, _ = setup(talk, aware)
                fail(e, ids, **robot_blocked(ids))
                decisions = []
                waiting(c, decisions)
                with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
                    e.human_control(100., skill_ended=True)
                    self.assertIsNotNone(e.conditional_wait)
                    for g in ("yam_left_tip_left_body", "yam_left_gripper_collision_0"):
                        c.data.geom_xpos[ids[g]] += [0., 0., .05]
                    e.human_control(100.3)
                self.assertEqual(len(decisions), 2)
                self.assertIn("moved away", decisions[1]["failure_feedback"]["woken_by"])
                self.assertIn("PlaceChocolate", decisions[1]["human_engine"]["available_tasks"])

    def test_robot_slow_to_move_waits_observed_bound_and_time_alone_never_reopens(self):
        bounds = {}
        for talk, aware in CONDITIONS:
            with self.subTest(talk=talk, aware=aware):
                e, c, ids, _ = setup(talk, aware)
                fail(e, ids, **robot_blocked(ids))
                decisions = []
                waiting(c, decisions)
                with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
                    e.human_control(100., skill_ended=True)
                    bound = e.next_human - 100.
                    bounds[(talk, aware)] = bound
                    self.assertAlmostEqual(bound, e.conditional_wait_limit()["max_s"])
                    e.human_control(100. + bound - .05)
                    self.assertEqual(len(decisions), 1)
                    e.human_control(100. + bound)
                self.assertEqual(len(decisions), 2)
                self.assertEqual(decisions[1]["failure_feedback"]["woken_by"],
                                 "upper bound reached; the condition was not met")
                self.assertIn("not offered now", decisions[1]["human_engine"]["blocked_tasks"]["PlaceChocolate"])
                basis = decisions[0]["failure_feedback"]["conditional_wait"]["bound_basis"]
                self.assertEqual(basis["latency_charged"], aware)
        self.assertGreater(bounds[(True, True)], bounds[(True, False)])
        self.assertEqual(bounds[(True, True)], bounds[(False, True)])
        self.assertEqual(bounds[(True, False)], bounds[(False, False)])

    def test_retry_guard_ignores_elapsed_time_in_every_condition(self):
        for talk, aware in CONDITIONS:
            with self.subTest(talk=talk, aware=aware):
                e, c, ids, _ = setup(talk, aware)
                fail(e, ids, **robot_blocked(ids))
                for t in (100., 130., 1000.):
                    c.data.time = t
                    verdict = e.retry_guard.check("PlaceChocolate", "choc", holding=e.retry_holding(), plate=1,
                                                  point=e.retry_point)
                    self.assertTrue(verdict["blocked"])
                    self.assertEqual(verdict["changes_since_failure"], [])

    def test_options_with_and_without_other_work(self):
        for talk, aware in CONDITIONS:
            for other_work in (True, False):
                with self.subTest(talk=talk, aware=aware, other_work=other_work):
                    e, c, ids, said = setup(talk, aware)
                    if not other_work:
                        c.offers = {k: v for k, v in c.offers.items() if k in ("PlaceChocolate", "ParkHeldMaterial")}
                    fail(e, ids, **robot_blocked(ids))
                    fail(e, ids, **robot_blocked(ids))
                    decisions = []
                    waiting(c, decisions)
                    with patch("scripts.run.smores.human_timing.HumanTiming.filter",
                               side_effect=physical_filter):
                        e.human_control(100., skill_ended=True)
                    feedback = decisions[0]["failure_feedback"]
                    options = " | ".join(feedback["options_now"])
                    if other_work:
                        self.assertTrue(feedback["options_now"][0].startswith("start another offered task"))
                        self.assertIn("other offered work comes first", options)
                    else:
                        self.assertIn("set the held item down temporarily with ParkHeldMaterial", options)
                        self.assertIn("the same spot stays blocked", options)
                    self.assertIn("command wait", options)
                    if talk:
                        self.assertIn("ask the robot (partner_message) to move its hand/arm away", options)
                        self.assertIn("a partner message arrives", feedback["conditional_wait"]["wakes_when"])
                        self.assertTrue(said)
                    else:
                        for word in ("ask the robot", "tell the robot", "partner"):
                            self.assertNotIn(word, options + str(feedback["conditional_wait"]))
                        self.assertEqual(said, [])


class MoveRequests(unittest.TestCase):
    def test_template_once_per_failure_and_again_on_repeat_cause(self):
        e, c, ids, said = setup(True, False)
        fail(e, ids, **robot_blocked(ids))
        decisions = []
        waiting(c, decisions, duration=1.)
        with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
            e.human_control(100., skill_ended=True)
            e.human_control(102.)
            self.assertEqual(len(said), 1)
            self.assertTrue(said[0][1].startswith("Could you move your left hand"))
            fail(e, ids, now=103., **robot_blocked(ids))
            e.human_control(103., skill_ended=True)
        self.assertEqual(len(said), 2)
        events = [row for row in c.runtime.events if row.get("kind") == "human_move_request"]
        self.assertEqual([row["consecutive_failures"] for row in events], [1, 2])

    def test_no_move_request_for_a_fixture_or_robot_motion_alone(self):
        e, c, ids, said = setup(True, False)
        fail(e, ids)
        fail(e, ids)
        c.agent.decide = lambda observation, images: dict(
            command=dict(type="wait", duration_s=1.), partner_message="Please move your hand out of my way.")
        with patch("scripts.run.smores.human_timing.HumanTiming.filter", side_effect=physical_filter):
            e.human_control(100., skill_ended=True)
        self.assertEqual(said, [])
        suppressed = [row for row in c.runtime.events if row.get("kind") == "human_speech_suppressed"]
        self.assertEqual(suppressed[0]["reason"], "move request without a measured robot blocker")

    def test_pickup_failure_location_names_the_item_not_the_destination(self):
        model, data, catalog, ids = tiny_scene()
        hand = data.geom_xpos[ids["yam_left_tip_left_body"]]
        failure = classify_failure(robot_blocked(ids), task="PlaceBottomCracker", item="robot_cracker_top_01",
                                   catalog=catalog, destination="central shared board, position 2",
                                   destination_xy=hand[:2] + [0., .25], geom_xpos=data.geom_xpos, near_destination_m=.1,
                                   source_xy=hand[:2] + [.01, .02], source_label="on the Robot's ingredient dish")
        self.assertEqual(failure["stage"], "pickup")
        self.assertIn("right next to the cracker you were picking up (on the Robot's ingredient dish)", failure["text"])
        self.assertNotIn("destination (central", failure["text"])
        from scripts.run.smores.human_requests import move_request_text
        self.assertEqual(move_request_text(failure, "PlaceBottomCracker"),
                         "Could you move your left hand away from the cracker I am reaching for on your ingredient dish?")


class Speech(unittest.TestCase):
    def snapshot(self):
        return NS(scene_token="s", generation=1, aliases={}, thermal={}, facts={}, objects={}, actor_id="0",
                  snapshot_id="x", captured_sim_time=1.)

    def receipt(self, **extra):
        return dict(decision_id="d", scene_token="s", generation=1, accepted=True, currently_running=False, **extra)

    def draft(self, claims, fragments, act="answer"):
        return dict(act=act, references=[], claims=claims, depends_on_command=False, requires_event_ids=[],
                    fragments=fragments)

    def test_move_request_text_needs_measured_blocker(self):
        text = [dict(kind="text", value="Please move your hand out of my way?")]
        withheld = HumanSpeechController().review(self.draft([], text, "help_request"), self.snapshot(), self.receipt())
        self.assertIsNone(withheld.delivered_candidate)
        self.assertIn("move request without a measured robot blocker", withheld.reasons)
        evidence = dict(text="Could you move your left hand out of my path?")
        allowed = HumanSpeechController().review(self.draft([], text, "help_request"), self.snapshot(),
                                                 self.receipt(move_request=evidence))
        self.assertEqual(allowed.delivered_candidate, "Please move your hand out of my way?")
        claim = [dict(id="m", kind="move_request", ref="robot", value="move", event_id=None)]
        typed = HumanSpeechController().review(self.draft(claim, [dict(kind="claim", value="m")]), self.snapshot(),
                                               self.receipt(move_request=evidence))
        self.assertEqual(typed.delivered_candidate, evidence["text"])

    def test_cannot_claim_renders_measured_reason(self):
        claim = [dict(id="c", kind="cannot", ref="PlaceBottomCracker", value="hands_full", event_id=None)]
        verdict = HumanSpeechController().review(self.draft(claim, [dict(kind="claim", value="c")]), self.snapshot(),
                                                 self.receipt(cannot={"PlaceBottomCracker": ["hands_full"]}))
        self.assertEqual(verdict.delivered_candidate, "I cannot place a cracker base right now because my hands are full")
        wrong = HumanSpeechController().review(self.draft(claim, [dict(kind="claim", value="c")]), self.snapshot(),
                                               self.receipt(cannot={"PlaceBottomCracker": ["no_target"]}))
        self.assertIsNone(wrong.delivered_candidate)

    def test_unresolved_own_draft_is_not_replaced_by_a_question(self):
        draft = self.draft([], [dict(kind="reference", value="unknown_ref")], "answer")
        draft["references"] = ["unknown_ref"]
        verdict = HumanSpeechController().review(draft, self.snapshot(), self.receipt())
        self.assertIsNone(verdict.delivered_candidate)


class BindingOrder(unittest.TestCase):
    def test_robot_side_item_next_to_robot_hand_is_offered_last(self):
        e, c, ids, _ = setup(True, False)
        e.robot_hand_geoms = [ids["yam_left_tip_left_body"]]
        hand = np.asarray(c.data.geom_xpos[ids["yam_left_tip_left_body"]], float)
        positions = {"robot_cracker_top_01": hand + [.02, 0., 0.], "robot_cracker_top_02": hand + [.3, 0., 0.],
                     "cracker_bottom_02": hand + [0., .4, 0.]}
        c.runtime.pos = positions.__getitem__
        candidates = [dict(item="s1", material=name) for name in positions]
        order = [row["material"] for row in e.robot_near_material_last("0", "PlaceBottomCracker", candidates)]
        self.assertEqual(order, ["robot_cracker_top_02", "cracker_bottom_02", "robot_cracker_top_01"])
        self.assertEqual(c.runtime.events[-1]["kind"], "human_binding_order")


if __name__ == "__main__":
    unittest.main()
