"""Run configuration and scheduling checks; no scene, inference or GPU."""

import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest
from unittest.mock import Mock

from cooke.runtime.run_schedule import DecisionSchedule
from cooke.runtime.run_spec import ROOT, load_experiment, prompt_profile
from cooke.runtime.run_usage import RunUsage
from cooke.runtime.talk_channel import TalkChannel


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RunConfigTests(unittest.TestCase):
    def test_terminal_engine_row_uses_final_physics_state_and_time(self):
        mod = load("scripts/run/hybrid_run.py", "hybrid_final")
        e = mod.Episode.__new__(mod.Episode)
        e.t0, e.data, e.profile = 10.0, NS(time=10.47), {}
        latest = {"steps": {"served": {"done_at": 10.47}}, "sandwich": {"closed": True}, "holders": {}}
        latest.update(where={"bread_5": "table"}, toast_levels={"bread_5": 1})
        e.engine = NS(
            observe=Mock(return_value=latest),
            slot_steps=lambda profile: {"served": True},
            item_progress=lambda profile: {"top_bread": True},
        )
        e.engine_log = io.StringIO()
        result = e.record_engine(final=True)
        row = json.loads(e.engine_log.getvalue())
        self.assertAlmostEqual(row["t"], 0.47)
        self.assertTrue(row["final"])
        self.assertTrue(row["sandwich"]["closed"])
        self.assertEqual(row["state"], {"where": {"bread_5": "table"}, "toast_levels": {"bread_5": 1}})
        self.assertIs(result, latest)
        e.engine.observe.assert_called_once_with()

    def test_event_calls_keep_fixed_idle_grid(self):
        from cooke.human import human_policy

        from tests.sandwich_seat_stub import apply_command, stub_episode

        h = load("scripts/run/hybrid_run.py", "hybrid_grid")
        skills = NS(running=lambda: False, dependency_wait=lambda: None)
        e, person = stub_episode(h, skills, t0=10, idle_s=5, hp=human_policy)
        person.protocol = NS(clearance_blocked=False)
        for now, expected in ((10, 15), (13, 15), (14, 15), (15, 20), (27, 30)):
            apply_command(e, {"type": "continue"}, now)
            self.assertEqual(e.seat.next_ask, expected)
        e.skills.running = lambda: True
        apply_command(e, {"type": "continue"}, 13)
        self.assertEqual(e.seat.next_ask, float("inf"))
        e.skills.running = lambda: False
        apply_command(e, {"type": "wait", "duration_s": 7}, 13)
        self.assertEqual(e.seat.next_ask, 20)

    def test_preview_rate_is_separate_from_full_state_recording(self):
        mod = load("scripts/run/sandwich/launch.py", "preview_run")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preview.yaml"
            path.write_text("version: 1\nrecording:\n  state_hz: 10\n  preview_hz: 0.5\n")
            for condition in ("solo", "pair"):
                _, env, _ = mod.sandwich_command(condition, None, Path("/tmp/unused"), experiment=path)
                self.assertEqual(env["PAIR_STATE_HZ"], "10")
                self.assertEqual(env["PAIR_PREVIEW_HZ"], "0.5")
            with self.assertRaises(ValueError):
                mod.sandwich_command("collab", None, Path("/tmp/unused"), experiment=path)
            for value in ("0", "-1", ".nan", "true"):
                path.write_text(f"version: 1\nrecording:\n  preview_hz: {value}\n")
                with self.assertRaises(ValueError):
                    load_experiment(path)

    def test_prompt_profile_keeps_contract_and_snapshots_sources(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "short.md").write_text("Speak briefly.")
            (path / "prompt.yaml").write_text("version: 1\nextra_files: [short.md]\n")
            text, goal, hashes = prompt_profile(path / "prompt.yaml", "Contract.", "Goal.")
            self.assertEqual(text, "Contract.\nSpeak briefly.")
            self.assertEqual(goal, "Goal.")
            self.assertEqual(len(hashes), 2)

    def test_invalid_settings_fail_before_run(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.yaml"
            for text in (
                "version: 1\ntiming:\n  human_inference: charged\n",
                "version: 1\nschedule:\n  unknown: true\n",
            ):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    load_experiment(path)

    def test_initial_gap_is_from_application_and_no_speech_is_required(self):
        for order, first, second in (("human_first", "human", "robot"), ("robot_first", "robot", "human")):
            s = DecisionSchedule(order, 0.1)
            self.assertTrue(s.allows(first, 0))
            self.assertFalse(s.allows(second, 20))
            s.mark(first, 20)
            self.assertFalse(s.allows(second, 20.099))
            self.assertTrue(s.allows(second, 20.1))
            self.assertFalse(s.allows(first, 20.1))
            s.mark(second, 20.1)
            self.assertTrue(s.allows(first, 20.1))

    def test_real_runner_initial_phases(self):
        h = load("scripts/run/hybrid_run.py", "hybrid_phases")
        for order in ("human_first", "robot_first", "simultaneous"):
            e = h.Episode.__new__(h.Episode)
            e.args = NS(human_only=False)
            e.schedule = DecisionSchedule(order, 0)
            seen, delivered = {}, []
            e.robot = NS(defer_application=False)

            def apply(now):
                delivered.append("robot")
                e.schedule.mark("robot", now)

            def robot(now, targets, defer=False):
                seen["robot"] = list(delivered)
                if not defer:
                    apply(now)

            def human(now):
                seen["human"] = list(delivered)
                delivered.append("human")
                e.schedule.mark("human", now)

            e.robot.apply_pending = apply
            e.robot_decision, e.person_decision = robot, human
            e.decisions(0)
            if order == "simultaneous":
                self.assertEqual(seen, {"human": [], "robot": []})
            elif order == "human_first":
                self.assertEqual(seen["robot"], ["human"])
            else:
                self.assertEqual(seen["human"], ["robot"])

    def test_disabled_wakeup_preserves_message_until_idle_deadline(self):
        h = load("scripts/run/hybrid_run.py", "hybrid_inbox")
        e = h.Episode.__new__(h.Episode)
        e.args = NS(human_only=False, human_decisions=20, human_wake_message=False, person_views="head", idle_ask_s=5)
        e.t0 = 0
        e.protocol, e.talk = h.Protocol(), TalkChannel()
        e.person_inbox = []
        e.note_robot_claims = Mock()
        e.recorder = NS(event=Mock(), tick=lambda t: t)
        e.schedule = DecisionSchedule()
        e.schedule.mark("human", 0)
        e.schedule.mark("robot", 0)
        e.qwen, e.skills = NS(turns=[]), NS(running=lambda: False, dependency_wait=lambda: None)
        e.next_ask, e.stopped, e.view = 5, False, None
        e.head_view = lambda: None
        received = []
        e.decide = lambda lines, grid: received.extend(x.text for x in lines)
        e.talk.say("robot", "Can you move?", 1)
        e.person_decision(1)
        self.assertEqual(received, [])
        e.person_decision(5)
        self.assertEqual(received, ["Can you move?"])
        self.assertEqual(e.person_inbox, [])
        self.assertTrue(h.Protocol.ask_person([1], False, True, wake_message=True))
        self.assertFalse(h.Protocol.ask_person([1], False, True, wake_message=False))

    def test_invalid_response_consumes_obstruction_wakeup(self):
        h = load("scripts/run/hybrid_run.py", "hybrid_retry")
        e = h.Episode.__new__(h.Episode)
        e.args = NS(human_only=False, human_decisions=20, human_wake_message=True, person_views="head", idle_ask_s=5)
        e.t0 = 0
        e.protocol, e.talk = h.Protocol(), TalkChannel()
        e.protocol.update_clearance(True, 8.1)
        e.person_inbox, e.note_robot_claims = [], Mock()
        e.recorder = NS(event=Mock(), tick=lambda t: t)
        e.schedule = DecisionSchedule()
        e.schedule.mark("human", 0)
        e.schedule.mark("robot", 0)
        e.qwen, e.skills = NS(turns=[]), NS(running=lambda: True, dependency_wait=lambda: None)
        e.next_ask, e.next_reason, e.stopped, e.view = 8.1, "obstruction", False, None
        e.head_view = lambda: None
        e.decide = Mock()
        for now in (8.1, 8.11, 8.12, 9.99):
            e.person_decision(now)
        self.assertEqual(e.decide.call_count, 1)
        self.assertEqual(e.next_ask, 10)
        e.person_decision(10)
        self.assertEqual(e.decide.call_count, 2)
        e.talk.say("robot", "The path is clear now.", 10.1)
        e.person_decision(10.1)
        self.assertEqual(e.decide.call_count, 3)
        self.assertEqual(e.next_ask, 15)

    def test_robot_wakeup_interrupts_busy_cadence_and_defers_application(self):
        from cooke.robot.model_robot import ModelRobotControl

        robot = ModelRobotControl.__new__(ModelRobotControl)
        robot.executor = NS(update=lambda targets, now: None, busy=True)
        robot.run = NS(human_label=None, pending=None, calls=0, finished=False, retry_at=100, reask=True, decisions=[])
        robot._timeline = lambda: None
        robot.paused, robot.replan_s, robot.wake_reason = False, 0, None
        robot.max_calls, robot.request_enabled, robot.defer_application = 10, True, True
        asked = []
        robot._ask = lambda now: asked.append(now)
        robot._step({}, 1)
        self.assertEqual(asked, [])
        robot.request_decision("partner_message")
        robot._step({}, 1)
        self.assertEqual(asked, [1])
        self.assertFalse(robot.run.reask)
        robot.run.pending = {"not_due_yet": True}
        robot._collect = Mock()
        robot.apply_pending(1)
        robot._collect.assert_not_called()

    def test_human_repair_attempts_reach_run_ledger(self):
        from cooke.human.human_policy import QwenHuman

        with tempfile.TemporaryDirectory() as d:
            calls = []

            def client(body):
                calls.append(body)
                return {"answer_text": "invalid JSON", "prompt_tokens": 10, "new_tokens": 3}

            human = QwenHuman(Path(d) / "human", "candidates", {}, "card", "unused", "fake", client=client)
            human.usage_log = RunUsage(d)
            human.decide({"human_engine": {"available_tasks": []}}, [])
            self.assertEqual(len(calls), 2)
            self.assertEqual(human.usage_log.save()["human"]["totals"]["input"], 20)
            self.assertIn("retry", calls[1])

    def test_usage_counts_repairs_and_unknowns_without_double_counting(self):
        with tempfile.TemporaryDirectory() as d:
            log = RunUsage(d)
            for attempt in range(2):
                log.write("request", "human", str(attempt))
                log.response(
                    "human",
                    str(attempt),
                    {
                        "raw": {
                            "usage": {
                                "prompt_tokens": 100,
                                "completion_tokens": 20,
                                "prompt_tokens_details": {"cached_tokens": 80},
                                "completion_tokens_details": {"reasoning_tokens": 10},
                                "cost": 0.001,
                            }
                        }
                    },
                )
            log.write("request", "robot", 0)
            pending = log.save()
            self.assertIsNone(pending["total"]["totals"]["input"])
            log.response("robot", 0, {"prompt_tokens": 30, "new_tokens": 5})
            totals = log.save()
            self.assertEqual(totals["total"]["totals"]["input"], 230)
            self.assertEqual(totals["total"]["totals"]["output"], 45)
            self.assertEqual(totals["human"]["cached_share"], 0.8)
            self.assertIsNone(totals["total"]["totals"]["cached_input"])
            self.assertIsNone(totals["robot"]["totals"]["cost_usd"])
            self.assertEqual(json.loads((Path(d) / "usage.json").read_text()), totals)
