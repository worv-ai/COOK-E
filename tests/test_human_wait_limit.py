"""The human's wait limit (all tasks), the same on every task: QwenHuman.decide.

Only while the person has an own job it could start: a chosen wait lasts at most idle_wait_max_s; after
idle_wait_limit waits in a row a further wait is sent back once (the one-repair path) with the jobs it can start; a wait
chosen again in that repair stands (capped); any other command resets the count; no limit with nothing to start.
No model call (a scripted client).
"""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from cooke.runtime.run_spec import human_setting
from cooke.human import human_policy as hp

TASK = "PlaceBottomBread_brown"


def answer(kind, duration=None, task=None):
    return dict(goal_complete=False, assessment="a", partner_work=[], intent="i", partner_message=None,
                command=dict(type=kind, task_id=task, duration_s=duration))  # fmt: skip


class WaitLimitTest(unittest.TestCase):
    def run_decisions(self, replies, observations):
        calls = []
        replies = iter(replies)

        def client(body):
            calls.append(body)
            return dict(answer_text=json.dumps(next(replies)))

        with tempfile.TemporaryDirectory() as tmp:
            q = hp.QwenHuman(Path(tmp), "candidates", {TASK: "place bottom bread"}, "card", "unused", "fake",
                             client=client)  # fmt: skip
            out = [q.decide(obs, []) for obs in observations]
        return out, calls

    def test_settings_hold_the_decided_values(self):
        self.assertEqual((human_setting("idle_wait_limit"), human_setting("idle_wait_max_s")), (3, 5))
        self.assertEqual((hp.IDLE_WAIT_LIMIT, hp.IDLE_WAIT_MAX_S), (3, 5.0))

    @mock.patch.object(hp, "IDLE_WAIT_LIMIT", 3)
    @mock.patch.object(hp, "IDLE_WAIT_MAX_S", 5.0)
    def test_fourth_wait_is_sent_back_once_with_the_jobs(self):
        idle = dict(human_engine=dict(available_tasks=[TASK]))
        replies = [answer("wait", 30), answer("wait"), answer("wait", 2), answer("wait", 4), answer("wait", 9),
                   answer("wait"), answer("wait", 1)]  # fmt: skip
        out, calls = self.run_decisions(replies, [idle] * 5)
        self.assertEqual([o["command"]["type"] for o in out], ["wait"] * 5)
        self.assertEqual([o["command"]["duration_s"] for o in out[:3]], [5.0, None, 2])
        self.assertEqual(hp.wait_seconds(out[1]["command"]), hp.DEFAULT_WAIT_S)
        self.assertEqual([o["command_source"] for o in out], ["qwen", "qwen", "qwen", "qwen_repair", "qwen_repair"])
        self.assertEqual(len(calls), 7)
        nudge = calls[4]["retry"]["error"]
        self.assertIn("3 times in a row", nudge)
        self.assertIn(f"you have jobs you can start: {json.dumps([TASK])}", nudge)
        self.assertIn("4 times in a row", calls[6]["retry"]["error"])
        self.assertEqual(out[3]["command"]["duration_s"], 5.0)

    @mock.patch.object(hp, "IDLE_WAIT_LIMIT", 3)
    @mock.patch.object(hp, "IDLE_WAIT_MAX_S", 5.0)
    def test_the_nudge_can_turn_into_work_and_any_other_command_resets(self):
        idle = dict(human_engine=dict(available_tasks=[TASK]))
        replies = [answer("wait"), answer("wait"), answer("start_task", task=TASK), answer("wait"), answer("wait"),
                   answer("wait"), answer("wait"), answer("start_task", task=TASK)]  # fmt: skip
        out, calls = self.run_decisions(replies, [idle] * 7)
        self.assertEqual(len(calls), 8)
        self.assertNotIn("retry", calls[3])
        self.assertIn("jobs you can start", calls[7]["retry"]["error"])
        self.assertEqual(out[-1]["command"]["type"], "start_task")
        self.assertEqual(out[-1]["command_source"], "qwen_repair")

    @mock.patch.object(hp, "IDLE_WAIT_LIMIT", 3)
    @mock.patch.object(hp, "IDLE_WAIT_MAX_S", 5.0)
    def test_no_limit_without_an_own_job_to_start(self):
        for obs in (dict(human_engine=dict(available_tasks=[])),
                    dict(human_engine=dict(available_tasks=[TASK]), running_skill=TASK),
                    dict(human_engine=dict(available_tasks=[TASK]), blocked_skill=dict(task=TASK, reason="r"))):
            with self.subTest(obs=obs):
                kind = "continue" if obs.get("running_skill") or obs.get("blocked_skill") else "wait"
                out, calls = self.run_decisions([answer("wait", 30)] * 6, [obs] * 6)
                self.assertEqual(len(calls), 6)
                self.assertTrue(all(o["command"]["duration_s"] == 30 for o in out), kind)

    @mock.patch.object(hp, "IDLE_WAIT_LIMIT", 0)
    @mock.patch.object(hp, "IDLE_WAIT_MAX_S", 0.0)
    def test_zero_is_off(self):
        idle = dict(human_engine=dict(available_tasks=[TASK]))
        out, calls = self.run_decisions([answer("wait", 30)] * 6, [idle] * 6)
        self.assertEqual(len(calls), 6)
        self.assertEqual({o["command"]["duration_s"] for o in out}, {30})

    def test_canape_keeps_only_its_held_transfer_check(self):
        import sys

        root = Path(__file__).resolve().parents[1]
        sys.path[:0] = [str(root / "scripts/run")]
        from scripts.run.canape import collab_partner as cp

        check = cp.held_transfer_rule()
        check(dict(type="wait"), dict(human_engine=dict(available_tasks=[TASK])))
        with self.assertRaisesRegex(ValueError, "still hold the piece"):
            check(dict(type="wait"), dict(blocked_skill=dict(task=TASK, reason="r"),
                                          put_down_available=dict(destinations=[dict(on="board")])))  # fmt: skip


if __name__ == "__main__":
    unittest.main()
