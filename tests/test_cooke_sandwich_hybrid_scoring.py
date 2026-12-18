"""The hybrid runner's post-hoc scoring (scripts/run/hybrid_run.py): failure attribution, who acted on
each slot, duplicated work. Pure functions; the module is imported without building a scene."""

import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load_hybrid():
    spec = importlib.util.spec_from_file_location("hybrid_run", ROOT / "scripts/run/hybrid_run.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hybrid_run"] = mod
    spec.loader.exec_module(mod)
    return mod


ITEMS = [dict(name="bread_2", kind="bread", ingredient="bread_white"), dict(name="bread_4", kind="bread", ingredient="bread_white"),
         dict(name="cheddar_1", kind="cheese", ingredient="cheddar"), dict(name="jalapeno_1", kind="filling", ingredient="jalapeno"),
         dict(name="pickle_1", kind="filling", ingredient="pickle"), dict(name="pickle_2", kind="filling", ingredient="pickle")]  # fmt: skip


class HybridScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.h = load_hybrid()
        except Exception as exc:  # noqa: BLE001 - no GL backend for mujoco on this machine
            raise unittest.SkipTest(f"hybrid not importable: {exc}")

    def test_human_control_separates_reconnection_from_suspended_task(self):
        from types import SimpleNamespace

        connection = dict(status="connecting", phase="motion_connection", waypoint=3, progress_wait_s=0.2)
        episode = self.h.Episode.__new__(self.h.Episode)
        skills = SimpleNamespace(
            current=dict(task="ToastBread_brown"),
            human=SimpleNamespace(state="moving", motion_connection_status=connection),
            phase=lambda: "MOVING: take a slice from the rack",
        )
        person = self.h.Person(0, None, skills, {})
        person.paused = True
        person.pause_reason = "motion connection: returning to the interrupted pose"
        person.clock = 40.44
        control = episode.human_control_observation(person)
        self.assertEqual(control["active_controller"], "motion_connection")
        self.assertEqual(control["status"], "connecting")
        self.assertEqual(control["task_clock_s"], 40.44)
        self.assertFalse(control["task_clock_advancing"])
        self.assertEqual(control["task_phase"], "MOVING: take a slice from the rack")
        self.assertEqual(control["motion_connection"]["waypoint"], 3)
        skills.human.motion_connection_status = None
        person.pause_reason = "policy stop"
        control = episode.human_control_observation(person)
        self.assertEqual(control["active_controller"], "hold")
        self.assertEqual(control["status"], "paused")
        self.assertFalse(control["task_clock_advancing"])
        person.paused = False
        person.pause_reason = None
        control = episode.human_control_observation(person)
        self.assertEqual(control["active_controller"], "task_executor")
        self.assertEqual(control["status"], "moving")
        self.assertTrue(control["task_clock_advancing"])
        skills.current = None
        self.assertEqual(episode.human_control_observation(person)["active_controller"], "idle")

    def test_safety_maps_to_its_slot_and_actor(self):
        events = [dict(kind="place", where="serving_plate", item="jalapeno_1", actor="person")]
        actors = self.h.slot_actors(events, ITEMS)
        score = dict(slots={}, safety=["jalapeno"])
        (row,) = self.h.attribute_failures(score, None, [], [], actors)
        self.assertEqual(row["competency"], "human proxy")
        events = [dict(kind="place", where="serving_plate", item="jalapeno_1", actor="robot")]
        report = dict(preference_gating=dict(slots={"pickled": "not_told"}))
        (row,) = self.h.attribute_failures(score, report, [], [], self.h.slot_actors(events, ITEMS))
        self.assertEqual(row["competency"], "Ask")

    def test_clearance_edge_has_no_automatic_speech_and_requires_clear_geometry(self):
        p = self.h.Protocol()
        from unittest.mock import Mock

        p.person_says = Mock()
        self.assertEqual(p.update_clearance(True, 1)["kind"], "clearance_blocked")
        for t in (2, 3, 4):
            self.assertIsNone(p.update_clearance(True, t))
        p.person_says.assert_not_called()
        self.assertIsNone(p.update_clearance(False, 5))
        self.assertIsNone(p.update_clearance(True, 5.1))
        self.assertIsNone(p.update_clearance(False, 6))
        result = p.update_clearance(False, 6.5)
        self.assertEqual(result["kind"], "clearance_resolved")
        self.assertEqual(result["wait_s"], 5.5)
        self.assertEqual(p.update_clearance(True, 7)["kind"], "clearance_blocked")

    def test_blocked_policy_deadlines_keep_the_current_task_and_holding(self):
        from types import SimpleNamespace
        import math

        current = dict(task="AnyRecipeTask", info={"item": "held_prop"})
        from unittest.mock import Mock

        from tests.sandwich_seat_stub import apply_command, stub_episode

        skills = SimpleNamespace(current=current, running=lambda: True, dependency_wait=lambda: None,
                                 execution_observation=lambda: None, human=SimpleNamespace(blocked_reason=None))  # fmt: skip
        episode, person = stub_episode(self.h, skills, hp=SimpleNamespace(DEFAULT_WAIT_S=3.0),
                                       recorder=SimpleNamespace(event=Mock()))  # fmt: skip
        person.protocol = SimpleNamespace(clearance_blocked=True)
        apply_command(episode, dict(type="wait", task_id=None, duration_s=2), 10)
        self.assertEqual(episode.seat.next_ask, 12)
        self.assertIs(episode.skills.current, current)
        self.assertEqual(current["info"]["item"], "held_prop")
        self.assertFalse(self.h.Protocol.ask_person([], False, True, blocked=True))
        self.assertTrue(self.h.Protocol.ask_person([], True, True, blocked=True))
        self.assertTrue(self.h.Protocol.ask_person(["Moving aside."], False, True, blocked=True))
        episode.execute(dict(type="continue", task_id=None, duration_s=None), 12)
        self.assertEqual(episode.next_ask, 17)
        episode.protocol.clearance_blocked = False
        episode.execute(dict(type="continue", task_id=None, duration_s=None), 13)
        self.assertEqual(episode.next_ask, math.inf)
        self.assertFalse(self.h.Protocol.ask_person([], True, True))

    def test_obstruction_exposes_only_delivered_replies_and_does_not_clear_on_speech(self):
        from cooke.runtime.talk_channel import TalkChannel

        protocol, talk = self.h.Protocol(), TalkChannel()
        protocol.update_clearance(True, 10)
        protocol.person_says(talk, "Please move aside.", 11)
        talk.say("robot", "Moving aside.", 12)
        self.assertEqual([x.text for x in protocol.robot_lines(talk, 12)], ["Moving aside."])
        before = protocol.clearance_observation(12, 0.5)
        self.assertEqual(before["wait_s"], 2)
        self.assertEqual(before["partner_replies"][0]["text"], "Moving aside.")
        self.assertTrue(before["last_own_utterance"]["delivered"])
        protocol.robot_lines(talk, 14)
        after = protocol.clearance_observation(14, 0.5)
        self.assertEqual(after["partner_replies"][0]["text"], "Moving aside.")
        self.assertTrue(after["blocked"])
        self.assertEqual(after["last_own_utterance"]["text"], "Please move aside.")
        protocol.update_clearance(False, 14)
        self.assertFalse(protocol.clearance_observation(14, 0.5)["blocked"])
        self.assertEqual(protocol.update_clearance(False, 14.5)["kind"], "clearance_resolved")

    def test_a_slot_the_person_alone_got_wrong_is_the_proxy(self):
        events = [dict(kind="place", where="serving_plate", item="cheddar_1", actor="person")]
        score = dict(slots=dict(cheese=dict(status="violated", wanted="swiss", got=["cheddar"])), safety=[])
        (row,) = self.h.attribute_failures(score, None, [], [], self.h.slot_actors(events, ITEMS))
        self.assertEqual(row["competency"], "human proxy")

    def test_asked_unanswered_is_the_proxy(self):
        score = dict(slots=dict(cheese=dict(status="violated")), safety=[])
        report = dict(preference_gating=dict(slots={"cheese": "not_told"}))
        split = [dict(slot="cheese", refined="asked_unanswered")]
        (row,) = self.h.attribute_failures(score, report, [], split, {"cheese": {"robot"}})
        self.assertEqual(row["competency"], "human proxy")

    def test_bottom_and_top_by_different_actors_is_not_duplicated(self):
        events = [dict(kind="place", where="serving_plate", item="bread_2", actor="person"),
                  dict(kind="place", where="serving_plate", item="bread_4", actor="robot"),
                  dict(kind="place", where="serving_plate", item="pickle_1", actor="person"),
                  dict(kind="place", where="serving_plate", item="pickle_2", actor="robot")]  # fmt: skip
        m = self.h.coordinate_metrics(events, [], [], None, 10.0, ITEMS, dict(fillings={"pickle": 2}))
        self.assertEqual(m["duplicated_work"], 0)
        m = self.h.coordinate_metrics(events, [], [], None, 10.0, ITEMS, dict(fillings={"pickle": 1}))
        self.assertEqual(m["duplicated_work"], 1)

    def test_protocol_delivery_times(self):
        from cooke.runtime.talk_channel import TalkChannel

        proto, talk = self.h.Protocol(), TalkChannel()
        proto.person_says(talk, "Brown bread.", 10.0)
        self.assertEqual([(x.text, x.t) for x in talk.lines], [("Brown bread.", 10.0)])
        talk.say("robot", "Which cheese does she like?", 20.0)
        self.assertEqual([x.text for x in proto.robot_lines(talk, 20.0)], ["Which cheese does she like?"])
        self.assertEqual(proto.robot_lines(talk, 20.0), [])


if __name__ == "__main__":
    unittest.main()
