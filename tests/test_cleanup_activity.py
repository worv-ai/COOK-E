"""Cleanup records the person's activity intervals like the other tasks (recording only): the
``human_activity`` events of interfaces.jsonl.gz (started_s, ended_s, category, task, wait_reason) and
episode.json ``human_activity``, which the interference metric reads. No scene, no model call."""

import gzip
import inspect
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run"), str(ROOT / "scripts/run/cleanup")]

from cooke.runtime.episode_runtime import Recorder  # noqa: E402
from cooke.tasks.cleanup import collab as ccl  # noqa: E402


class FakeSkills:
    def __init__(self, category, task, reason=None):
        self.row = dict(category=category, recovery=False, task=task, execution_id=None, attempt_id=None, phase="p",
                        wait_reason=reason, held=[])  # fmt: skip

    def activity(self):
        return dict(self.row)


class PersonActivityTest(unittest.TestCase):
    def test_recovery_and_guard_pauses_are_labelled(self):
        self.assertFalse(ccl.person_activity(FakeSkills("active_work", "PutAway_fork"))["recovery"])
        self.assertTrue(ccl.person_activity(FakeSkills("active_work", "Recover_drop_fork"))["recovery"])
        paused = ccl.person_activity(FakeSkills("active_work", "PutAway_fork"), "shared space: yam_left_link6")
        self.assertEqual((paused["category"], paused["wait_reason"]), ("wait", "shared space: yam_left_link6"))
        idle = ccl.person_activity(FakeSkills("wait", None, "no_running_task"))
        self.assertEqual((idle["category"], idle["wait_reason"]), ("wait", "no_running_task"))

    def test_the_recorder_writes_intervals_with_start_and_end(self):
        model = SimpleNamespace(opt=SimpleNamespace(timestep=0.0005))
        with tempfile.TemporaryDirectory() as folder:
            rec = Recorder.__new__(Recorder)
            rec.out, rec.model, rec.dt = Path(folder), model, 0.0005
            rec.file = gzip.open(Path(folder) / "interfaces.jsonl.gz", "wt")
            rec.event_lock, rec.pending, rec.activities, rec.activity_totals = threading.Lock(), {}, {}, {}
            rec.episode_id = "e"
            for t, skills in ((1.0, FakeSkills("wait", None, "no_running_task")),
                              (2.0, FakeSkills("active_work", "Recover_drop_fork")),
                              (3.5, FakeSkills("active_work", "PutAway_fork"))):  # fmt: skip
                rec.activity("human", t, **ccl.person_activity(skills))
            rec._finish_activity("human", 4.0)
            rec.file.close()
            rows = [json.loads(x) for x in gzip.open(Path(folder) / "interfaces.jsonl.gz", "rt")]
        acts = [r["payload"] for r in rows if r["event_type"] == "human_activity"]
        self.assertEqual([(a["started_s"], a["ended_s"], a["category"], a["task"]) for a in acts],
                         [(1.0, 2.0, "wait", None), (2.0, 3.5, "recovery", "Recover_drop_fork"),
                          (3.5, 4.0, "active_work", "PutAway_fork")])  # fmt: skip
        self.assertEqual(rec.activity_summary()["actors"]["human"]["recovery_s"], 1.5)

    def test_both_runners_record_it(self):
        import cleanup_collab as hr_runner
        import cleanup_run

        loop = inspect.getsource(hr_runner.Collab.loop)
        self.assertIn('self.recorder.activity("human", data.time, **ccl.person_activity(', loop)
        self.assertIn('episode["human_activity"] = self.recorder.activity_summary()', inspect.getsource(hr_runner))
        run = inspect.getsource(cleanup_run.run)
        self.assertIn('recorder.activity(str(i), data.time, **ccl.person_activity(a["skills"]))', run)
        self.assertIn('episode["human_activity"] = recorder.activity_summary()', run)


if __name__ == "__main__":
    unittest.main()
