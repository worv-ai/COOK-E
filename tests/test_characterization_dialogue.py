"""Characterization tests of the H-R talk protocol.

Each test PINS THE CURRENT BEHAVIOUR so that a behaviour-preserving change cannot alter it by accident.
A test here does not say the behaviour is right: several are known open issues (see the
finding IDs in each docstring). When one of them is fixed on
purpose, change its test in the same commit and say so.

No model call. Only the opening-line test builds a small MuJoCo rig (the RoboDojo YAM arms, as
tests/test_cleanup_collab.py's TalkPlumbingTest does); it is skipped without the arm sources.
"""

import io
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from cooke.runtime import talk_channel  # noqa: E402


def _have_yam() -> bool:
    try:
        from cooke.robot.robodojo_arms import arm_sources

        arm_sources("yam")
    except (FileNotFoundError, ImportError):
        return False
    return True


@unittest.skipUnless(_have_yam(), "RoboDojo YAM sources missing")
class OpeningLineTest(unittest.TestCase):
    def test_robot_hears_the_opening_line(self):
        """model_robot.ModelRobotControl._start_run reads the talk channel from the episode start (the
        runners reset it then): a person line on the channel before the robot's run starts (the human decides first
        in the same tick) reaches the robot's first observation; a later line reaches the next one."""
        from tests.test_model_robot import Replies, Rig, control_for, move

        opening, later = "Hi, I will start with the bread.", "Could you take the ketchup please?"
        with mock.patch.dict(os.environ, {"ROBOT_TALK": "on"}), tempfile.TemporaryDirectory() as folder:
            channel = talk_channel.channel()
            channel.reset()
            try:
                rig = Rig("yam")
                provider = Replies([(move(), {}) for _ in range(12)])
                control = control_for(rig, provider=provider, folder=folder, robot="yam",
                                      idle_hold_s=talk_channel.TALK_HOLD_S)  # fmt: skip
                self.assertTrue(control.talk)
                channel.say("person", opening, float(rig.data.time))
                rig.step(control, 0.01)
                self.assertIsNotNone(control.run)
                rig.run(control, lambda: len(provider.prompts) >= 1, limit=5.0)
                self.assertEqual(len(provider.prompts), 1)
                channel.say("person", later, float(rig.data.time))
                rig.run(control, lambda: len(provider.prompts) >= 3, limit=10.0)
                texts = ["\n".join(p.blocks) for p, _ in provider.prompts]
                self.assertIn(f'"{opening}"', texts[0])
                self.assertNotIn(later, texts[0])
                self.assertTrue(any(f'"{later}"' in text and "The person said" in text for text in texts[1:]))
                control.close()
            finally:
                channel.reset()


class TickOrderTest(unittest.TestCase):
    def test_characterization_sandwich_human_decides_before_the_robot_every_tick(self):
        """PINS CURRENT BEHAVIOUR, does not endorse it (known_dialogue_findings: initial_order human_first; with the
        opening-line test above this is how the first human line is lost on Sandwich).

        hybrid_run.Episode.decisions with initial_order human_first: person_decision, then robot_decision, in the same
        tick, every tick; DecisionSchedule lets the robot ask only after the human's first decision was applied."""
        from scripts.run import hybrid_run as hr
        from cooke.runtime.run_schedule import DecisionSchedule

        calls = []
        ep = hr.Episode.__new__(hr.Episode)
        ep.args = SimpleNamespace(human_only=False)
        ep.robot_frozen_at = None
        ep.schedule = DecisionSchedule("human_first", 0.0)
        ep.person_decision = lambda now: calls.append(("human", now))
        ep.robot_decision = lambda now, targets, defer=False: calls.append(("robot", now))
        ep.decisions(0.0)
        ep.schedule.mark("human", 0.0)
        ep.decisions(0.01)
        self.assertEqual(calls, [("human", 0.0), ("robot", 0.0), ("human", 0.01), ("robot", 0.01)])
        fresh = DecisionSchedule("human_first", 0.0)
        self.assertTrue(fresh.allows("human", 0.0))
        self.assertFalse(fresh.allows("robot", 0.0))
        fresh.mark("human", 0.0)
        self.assertTrue(fresh.allows("robot", 0.0))
        self.assertFalse(fresh.allows("human", 0.0))
        fresh.issue("robot", 0.0)
        self.assertTrue(fresh.allows("human", 0.0))

    def test_characterization_fruit_tick_updates_the_human_before_the_robot(self):
        """PINS CURRENT BEHAVIOUR (fruit-01: the human goes first in the same tick; with the reader fix his opening
        line reaches the robot).

        fruit_skewer.collab.CollabWorld._tick: skills.update (the person decides; a started task speaks) runs before
        model_robot.update; CollabWorld itself does not gate the robot (HybridWorld does, the next test)."""
        from scripts.run.fruit_skewer import collab as fc

        calls = []
        w = object.__new__(fc.CollabWorld)
        w.model_robot = SimpleNamespace(update=lambda targets: calls.append("robot"))
        w.blocking, w.model_robot_frozen = False, False
        w.skills = SimpleNamespace(update=lambda hold, dt: calls.append("human"))
        w.model = w.data = None
        w.dt, w.gr1_act, w.joint_actuators, w.substeps = 0.01, (), {}, 0
        w.contact_policy = w.fixtures = w.rule = w.watch = w.recorder = None
        w._physics_guard = SimpleNamespace(data=None, model=None, step=lambda nstep=1: None)
        w._tick()
        self.assertEqual(calls, ["human", "robot"])
        calls.clear()
        w.model_robot_frozen = True
        w._tick()
        self.assertEqual(calls, ["human"])

    def test_fruit_robot_asks_only_after_the_persons_first_decision(self):
        """FIXED ON PURPOSE (initial_order human_first on every task; Fruit ignored it before):
        fruit_skewer.episode.HybridWorld gates model_robot.request_enabled on HybridPerson.human_ready, which his first
        decision (or being parked / finished) sets in the same tick, before the robot's update."""
        sys.path.insert(0, str(ROOT / "scripts/run"))
        from scripts.run.fruit_skewer import episode as fh

        seen = []
        w = object.__new__(fh.HybridWorld)
        w.model_robot = SimpleNamespace(request_enabled=None)
        w.model_robot.update = lambda targets: seen.append(w.model_robot.request_enabled)
        w.blocking, w.model_robot_frozen = False, False
        person = SimpleNamespace(human_ready=False)
        person.update = lambda hold, dt: None
        w.skills = person
        w.model = w.data = None
        w.dt, w.gr1_act, w.joint_actuators, w.substeps = 0.01, (), {}, 0
        w.contact_policy = w.fixtures = w.rule = w.watch = w.recorder = None
        w._physics_guard = SimpleNamespace(data=None, model=None, step=lambda nstep=1: None)
        w._tick()
        person.update = lambda hold, dt: setattr(person, "human_ready", True)
        w._tick()
        w._tick()
        self.assertEqual(seen, [False, True, True])
        self.assertFalse(fh.HybridPerson.human_ready)

    def test_cleanup_robot_asks_only_after_the_persons_first_decision(self):
        """FIXED ON PURPOSE (initial_order human_first on every task; Cleanup ignored it before):
        the runner's robot_control_step sets request_enabled = human_ready, which person_decide sets (step 2 of the
        tick, before the robot's step 4)."""
        sys.path.insert(0, str(ROOT / "scripts/run/cleanup"))
        import cleanup_collab as runner

        from cooke.runtime.run_schedule import require_human_first

        self.assertEqual(require_human_first(), "human_first")
        seen = []
        c = object.__new__(runner.Collab)
        c.args, c.robot_end = SimpleNamespace(on_robot_end="freeze"), None
        c.in_call, c.robot_hold, c.human_ready = 0, {}, False
        c.robot = SimpleNamespace(request_enabled=None)
        c.robot.update = lambda targets: seen.append(c.robot.request_enabled)
        c.robot_control_step()
        c.human_ready = True
        c.robot_control_step()
        self.assertEqual(seen, [False, True])

    def test_characterization_canape_robot_asks_only_after_the_first_human_decision(self):
        """PINS CURRENT BEHAVIOUR, does not endorse it (canape-pair-01; known_dialogue_findings: Canapé reads
        human_first through human_ready).

        collab_partner.CollabPartner.robot_tick updates the robot every tick (so its run starts at tick 0) but sets
        request_enabled = human_ready, which only the human's applied decision sets (collab_person.CollabPerson.applied,
        after his seat applied the answer)."""
        from canape_person_stub import answer, person
        from scripts.run.canape import collab_partner as cp

        seen = []
        p = cp.CollabPartner.__new__(cp.CollabPartner)
        p.settings = dict(robot_end="still", human_idle_s=5.0, human_decisions=400)
        p.robot_retired, p.human_ready = None, False
        p.robot = SimpleNamespace(request_enabled=None, executor=SimpleNamespace(busy=False))
        p.robot.update = lambda targets: seen.append(p.robot.request_enabled)
        p.model, p.data, p.t0, p.script, p.seed, p.out, p.usage = None, SimpleNamespace(time=0.0), 0.0, {}, 0, None, None
        p.robot_tick(recorder=None)
        p.resolved, p.talk = dict(dialogue_enabled=True), SimpleNamespace(active=True, say=lambda *a: None, lines=[])
        p.timeline, p.task_doc, p.recipe_text = io.StringIO(), None, ""
        p.human_meters, p.partner_noun = [SimpleNamespace(refused=0)], "robot"
        human = person(p)
        answer(human, 0.0, dict(type="wait", duration_s=1.0))
        p.robot_tick(recorder=None)
        self.assertEqual(seen, [False, True])


class SpeakerLabelTest(unittest.TestCase):
    def test_characterization_dialogue_label_lookup_reads_who_not_speaker(self):
        """PINS CURRENT BEHAVIOUR, does not endorse it (human-sandwich-01).

        human_policy._speaker_observation marks a recent_dialogue row as the human's own only when ``who == "person"``
        and then overwrites ``speaker``. Fruit's rows (fruit_skewer.live_person: ``speaker`` "you" / "robot", no
        ``who``) are therefore all labelled as the robot's, the person's own lines included. Sandwich / Canapé / Cleanup
        rows carry ``who`` and are labelled right."""
        from cooke.human.human_policy import _speaker_observation

        partner, own = "partner (robot)", "self (human/person)"
        fruit = _speaker_observation(dict(recent_dialogue=[dict(speaker="you", t=1.0, text="I take the kiwi."),
                                                           dict(speaker="robot", t=2.0, text="OK.")]))  # fmt: skip
        self.assertEqual([r["speaker"] for r in fruit["recent_dialogue"]], [partner, partner])
        self.assertEqual([r["text"] for r in fruit["recent_dialogue"]], ["I take the kiwi.", "OK."])
        shared = _speaker_observation(dict(recent_dialogue=[dict(who="person", t=1.0, text="a"),
                                                            dict(who="robot", t=2.0, text="b")],
                                           partner_messages=[dict(t=2.0, text="b")]))  # fmt: skip
        self.assertEqual([r["speaker"] for r in shared["recent_dialogue"]], [own, partner])
        self.assertEqual([r["addressee"] for r in shared["recent_dialogue"]], [partner, own])
        self.assertEqual(shared["partner_messages"][0]["speaker"], partner)


class SpeechTimingTest(unittest.TestCase):
    def test_speech_is_delivered_at_once_on_every_task(self):
        """Cleanup (scenarios/cleanup_collab.TalkProtocol) delivers both sides' lines at once, as Sandwich
        (hybrid_run.Protocol "immediate-v1"); and every line is delivered (its repeat rule was removed)."""
        from scripts.run import hybrid_run as hr
        from cooke.tasks.cleanup import collab as ccl

        person, robot = "Could you take the mayonnaise?", "Which bin should it go in?"
        self.assertFalse(hasattr(ccl, "REACTION_DELAY_S"))
        self.assertEqual(ccl.delivery_time(10.0, person, "person"), 10.0)
        self.assertEqual(ccl.delivery_time(13.0, robot, "robot"), 13.0)
        channel = talk_channel.TalkChannel()
        proto = ccl.TalkProtocol(channel)
        self.assertTrue(proto.person_says(person, 10.0))
        self.assertTrue(proto.person_says(person, 10.5))
        self.assertEqual((channel.lines[0].who, channel.lines[0].t), ("person", 10.0))
        self.assertEqual((proto.sent[0]["said_t"], proto.sent[0]["delivered_t"]), (10.0, 10.0))
        channel.say("robot", robot, 13.0)
        self.assertEqual([x.t for x in proto.robot_lines(13.0)], [13.0])

        talk = talk_channel.TalkChannel()
        sandwich = hr.Protocol()
        self.assertEqual(sandwich.name, "immediate-v1")
        sandwich.person_says(talk, person, 10.0)
        sandwich.person_says(talk, person, 10.5)
        self.assertEqual([(x.who, x.t) for x in talk.lines], [("person", 10.0), ("person", 10.5)])
        self.assertEqual((sandwich.sent[0]["said_t"], sandwich.sent[0]["delivered_t"]), (10.0, 10.0))
        talk.say("robot", robot, 13.0)
        self.assertEqual([x.text for x in sandwich.robot_lines(talk, 13.0)], [robot])


class CanapeSpeechTest(unittest.TestCase):
    def test_talk_delivers_the_persons_words_and_silent_records_a_muted_line(self):
        import json

        from canape_person_stub import answer, host, person

        phrases = ["Canape 2 is ready.", "Canapé 2 is ready.", "Put it on plate_1.", "I'll take the salmon."]
        for dialogue in (True, False):
            with self.subTest(dialogue=dialogue):
                p = person(host(dialogue=dialogue, t0=0.25))
                for t, text in enumerate(phrases, start=1):
                    answer(p, float(t), dict(type="wait"), text)
                spoken = [(line.who, line.text, line.t) for line in p.talk.lines]
                expected = [("person", text, t + 0.25) for t, text in enumerate(phrases, start=1)]
                self.assertEqual(spoken, expected if dialogue else [])
                rows = [json.loads(line) for line in p.timeline.getvalue().splitlines()]
                recorded = [(row["partner_message"], row["rejected_partner_message"],
                             row["rejected_partner_message_reason"]) for row in rows]
                self.assertEqual(recorded, [(text, None, None) if dialogue else (None, text, "dialogue_disabled")
                                            for text in phrases])


if __name__ == "__main__":
    unittest.main()
