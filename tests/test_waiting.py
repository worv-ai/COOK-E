"""Held dependencies remain actionable without reporting recipe completion."""

import math
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from cooke.human.human_skills import HumanTaskExecutor, HumanMotionController
from cooke.human import human_policy as hp


class WaitingTest(unittest.TestCase):
    def test_policy_started_recovery_is_exempt_from_sim_stall_watchdog(self):
        from scripts.run import hybrid_run
        from tests.sandwich_seat_stub import apply_command, stub_episode

        for raises in (False, True):
            with self.subTest(raises=raises):
                runner, person = stub_episode(hybrid_run, NS(dependency_wait=lambda: None, running=lambda: False))
                person.protocol = NS(clearance_blocked=False)

                def start(cmd):
                    self.assertTrue(runner.in_call)
                    if raises:
                        raise RuntimeError("search budget exhausted")
                    return None

                person.agent = NS(start=start)
                with patch.object(time, "time", return_value=121):
                    if raises:
                        with self.assertRaisesRegex(RuntimeError, "search budget exhausted"):
                            apply_command(runner, dict(type="start_task", task_id="pick"), 1)
                    else:
                        self.assertEqual(
                            apply_command(runner, dict(type="start_task", task_id="pick"), 1),
                            ("started pick", True),
                        )
                self.assertFalse(runner.in_call)
                self.assertEqual(runner.progress_wall, 121)

    def test_history_retains_actions_and_speech_without_repeating_private_assessments(self):
        policy = hp.QwenHuman.__new__(hp.QwenHuman)
        policy.mode = "candidates"
        command = dict(type="wait", task_id=None, duration_s=5)
        policy.turns = [
            dict(
                observation=dict(
                    observation_id=1,
                    sim_time_s=5,
                    partner_messages=[],
                    human_engine=dict(available_tasks=["StaleUnstartableTask"]),
                ),
                response=dict(
                    assessment="mistaken obstacle",
                    intent="wait for obstacle",
                    goal_complete=True,
                    command=command,
                    partner_message="Can you move back?",
                ),
            )
        ]
        history = [dict(command=command, accepted=True, result="wait 5 s", partner_message="Can you move back?")]
        text = policy.user_text(
            dict(partner_messages=[], command_history=history, dependency_wait={"reason": "bread missing"})
        )
        import json

        current = next(line for line in text.splitlines() if line.startswith("CURRENT OBSERVATION "))
        self.assertEqual(
            json.loads(current[len("CURRENT OBSERVATION ") :])["command_history"],
            history,
        )
        self.assertNotIn("mistaken obstacle", text)
        self.assertNotIn("StaleUnstartableTask", text)
        self.assertIn("bread missing", text)
        self.assertEqual(policy.turns[0]["response"]["assessment"], "mistaken obstacle")

    def test_phase_reports_the_current_prerequisite(self):
        skills = HumanTaskExecutor.__new__(HumanTaskExecutor)
        skills.execution_time = 12.0
        skills.engine = NS(
            assembly_status=lambda: dict(ready=False, closed=False, reasons=["No bottom bread on the plate."])
        )
        skills.pnp_replay = None
        skills.human = NS(
            state="idle",
            frames=[],
            failed=None,
            attached={"turkey": object()},
            queue=[dict(kind="hold", wait_reason="placement_admission", t_start=5.0)],
            phase_name="wait for placement prerequisites",
        )
        skills.current = dict(info={"placement_wait_reason": "no recognized bottom bread on the plate"})
        self.assertEqual(skills.phase(), "WAITING: no recognized bottom bread on the plate")
        self.assertEqual(skills.dependency_wait()["elapsed_s"], 7.0)
        skills.current["info"]["placement_wait_reason"] = "another actor is placing on bread"
        self.assertEqual(skills.phase(), "WAITING: another actor is placing on bread")
        skills.human.frames = [object()]
        skills.human.state, skills.human.phase_name = "moving", "lower ingredient"
        self.assertEqual(skills.phase(), "MOVING: lower ingredient")

    def test_dependency_survives_old_deadline_and_resumes(self):
        ready, finished = [], []
        phase = dict(kind="hold", until=lambda h: bool(ready), timeout=math.inf, t_start=0)
        h = NS(t0=0, failed=None, queue=[phase], _result=lambda *a: None, _finish=lambda now: finished.append(now))
        HumanMotionController._decide(h, 121)
        self.assertEqual(h.queue, [phase])
        self.assertEqual(finished, [])
        ready.append(True)
        HumanMotionController._decide(h, 122)
        self.assertEqual(finished, [122])

    def test_obsolete_transfer_stops_without_retrying_or_releasing(self):
        from cooke.human.human_skills import TaskSuperseded
        from cooke.human.scripted_human import ScriptedPickPlaceHuman
        from unittest.mock import Mock

        def obsolete(h):
            raise TaskSuperseded("required quantity is already present")

        attached = {"pickle": ("r", object())}
        phase = dict(kind="hold", until=obsolete, timeout=math.inf, t_start=0)
        h = NS(t0=0, failed=None, queue=[phase], attached=attached, block=Mock())
        with patch.object(ScriptedPickPlaceHuman, "block") as stop:
            HumanMotionController._decide(h, 1)
        stop.assert_called_once_with(h, "required quantity is already present", 1)
        h.block.assert_not_called()
        self.assertEqual(h.queue, [])
        self.assertIs(h.attached, attached)

    def test_partner_completion_interrupts_carriage_at_motion_boundary(self):
        from unittest.mock import Mock
        from cooke.human.scripted_human import ScriptedPickPlaceHuman

        skills = HumanTaskExecutor.__new__(HumanTaskExecutor)
        h = NS(frames=[object()], queue=[object()], blocked_reason=None, attached={"pickle": object()}, prepare=Mock())
        skills.human, skills.pnp_replay, skills.pending_pnp_fallback = h, None, None
        skills.shared_contact_policy = NS(refresh=Mock())
        skills.current = dict(task="PlaceFilling_pickle", info=dict(item="pickle", defer_destination=True))
        skills.engine = NS(
            phase_status=Mock(return_value=dict(status="obsolete", reason="quantity filled", evaluation={}))
        )
        with patch.object(ScriptedPickPlaceHuman, "block") as stop:
            skills.prepare(1)
            stop.assert_not_called()
            h.frames = []
            skills.prepare(2)
            stop.assert_called_once_with(h, "quantity filled", 2)
        self.assertEqual(skills.current["info"]["stage"], "replan_required")
        self.assertEqual(h.queue, [])
        self.assertIn("pickle", h.attached)

    def test_wait_wakes_even_with_running_task(self):
        from scripts.run import hybrid_run
        from tests.sandwich_seat_stub import apply_command, stub_episode

        runner, person = stub_episode(hybrid_run, NS(dependency_wait=lambda: {}, running=lambda: True), idle_s=5, hp=hp)
        person.protocol = NS(clearance_blocked=False)
        result = apply_command(runner, dict(type="wait", duration_s=5), 12)
        self.assertTrue(result[1])
        self.assertEqual(runner.seat.next_ask, 17)
        self.assertEqual(runner.seat.next_reason, "wait_elapsed")
        result = apply_command(runner, dict(type="stop", duration_s=None), 18)
        self.assertTrue(result[1])
        self.assertTrue(runner.seat.own_stop)
        self.assertEqual(runner.seat.next_reason, "paused_review")
        self.assertEqual(runner.seat.next_ask, 20)
        runner.skills.human = NS(blocked_reason="resume rejected: tracking error increased during hold")
        result = apply_command(runner, dict(type="continue", duration_s=None), 22)
        self.assertTrue(result[1])
        self.assertEqual(runner.seat.next_ask, 25)


if __name__ == "__main__":
    unittest.main()
