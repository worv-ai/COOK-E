"""The fruit Qwen person's opt-in repeated-failure guard (FRUIT_PERSON_FAIL_GUARD) and the opt-in robot infrastructure
retries (model_robot infra_retries), both added for the v4n layout."""

import importlib
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]


def load_qwen(guard: str | None):
    os.environ.pop("FRUIT_PERSON_FAIL_REPEAT", None)
    if guard is None:
        os.environ.pop("FRUIT_PERSON_FAIL_GUARD", None)
    else:
        os.environ["FRUIT_PERSON_FAIL_GUARD"] = guard
    from cooke.tasks.fruit_skewer import qwen_person as fruit_skewer_qwen

    return importlib.reload(fruit_skewer_qwen)


def policy(mod):
    pol = mod.QwenFruitPolicy.__new__(mod.QwenFruitPolicy)
    pol.last_result, pol.fail_streak, pol.masked, pol.guard_note = None, None, {}, None
    pol.repeat_streak = None
    return pol


def fail(task, t, dur=0.0, ok=False):
    return dict(task=task, ok=ok, result="stopped: above the top piece: right hand pose unreachable",
                t_start=t, t_end=t + dur)


class FailGuardTest(unittest.TestCase):
    def tearDown(self):
        load_qwen(None)

    def test_off_by_default(self):
        mod = load_qwen(None)
        pol = policy(mod)
        for i in range(5):
            pol.note_result(fail("TakeOffTop_4", 100.0 + i))
        self.assertEqual(pol.masked, {})
        self.assertIsNone(pol.guard_note)

    def test_masks_after_identical_instant_failures(self):
        mod = load_qwen("2")
        pol = policy(mod)
        pol.note_result(fail("TakeOffTop_4", 100.0))
        self.assertEqual(pol.masked, {})
        pol.note_result(fail("TakeOffTop_4", 100.6))
        self.assertAlmostEqual(pol.masked["TakeOffTop_4"], 100.6 + mod.FAIL_MASK_S)
        self.assertIn("TakeOffTop_4 failed 2 times in a row", pol.guard_note)

    def test_a_real_attempt_or_another_task_resets_the_streak(self):
        mod = load_qwen("2")
        pol = policy(mod)
        pol.note_result(fail("TakeOffTop_4", 100.0))
        pol.note_result(fail("TakeOffTop_4", 101.0, dur=20.0))
        pol.note_result(fail("TakeOffTop_4", 122.0))
        self.assertEqual(pol.masked, {})
        pol.note_result(fail("PickSkewer_1", 123.0))
        self.assertEqual(pol.masked, {})


class InfraRetriesTest(unittest.TestCase):
    def test_constructor_default_keeps_first_error_fatal(self):
        import inspect

        from cooke.robot import model_robot as mr

        sig = inspect.signature(mr.ModelRobotControl.__init__)
        self.assertEqual(sig.parameters["infra_retries"].default, 0)


if __name__ == "__main__":
    unittest.main()
