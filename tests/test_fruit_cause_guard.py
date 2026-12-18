"""The Fruit model person's failure guards also count failures in a row by (held skewer, reason) (F4).

One run (Argon, latency-aware, silent, 97.8-239.5 s): with his empty skewer_2 in hand he alternated four
SkewerPiece jobs, each refused at once with "pinch: forearm up from your side: right hand pose unreachable (...)", 207
times. Both guards counted one task in a row, so neither fired."""

import importlib
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]
KEYS = ("FRUIT_PERSON_FAIL_REPEAT", "FRUIT_PERSON_FAIL_GUARD")
FOREARM = ("stopped: pinch: forearm up from your side: right hand pose unreachable (the body or carried object would "
           "intersect a fixture). This motion was not executed. No feasible reach after {} standing-pose plan")  # fmt: skip
FOUR = ["SkewerPiece_kiwi_2", "SkewerPiece_orange_2", "SkewerPiece_pineapple_2", "SkewerPiece_strawberry_2"]


def load(**env):
    for k in KEYS:
        os.environ.pop(k, None)
    os.environ.update(env)
    from cooke.tasks.fruit_skewer import qwen_person as fruit_skewer_qwen

    return importlib.reload(fruit_skewer_qwen)


def policy(mod, held="skewer_2", offered=FOUR):
    pol = mod.QwenFruitPolicy.__new__(mod.QwenFruitPolicy)
    pol.last_result, pol.fail_streak, pol.masked, pol.guard_note, pol.repeat_streak = None, None, {}, None, None
    pol.engine = SimpleNamespace(state=dict(skewers={"skewer_2": dict(where="held_person" if held else "holder_person")}))
    pol.rows = [dict(t=97.0, running_skill=None, available=list(offered))]
    return pol


def fail(task, t, result=FOREARM.format(1), dur=0.0):
    return dict(task=task, ok=False, result=result, t_start=t, t_end=t + dur)


class CauseGuardTest(unittest.TestCase):
    def tearDown(self):
        load()

    def test_recorded_run_alternating_jobs_with_one_reason_are_masked(self):
        mod = load(FRUIT_PERSON_FAIL_REPEAT="3", FRUIT_PERSON_FAIL_GUARD="2")
        pol = policy(mod)
        pol.note_result(fail("SkewerPiece_kiwi_2", 97.8))
        self.assertEqual(pol.masked, {})
        pol.note_result(fail("SkewerPiece_strawberry_2", 98.5, FOREARM.format(2)))
        self.assertEqual(set(pol.masked), {"SkewerPiece_kiwi_2", "SkewerPiece_strawberry_2"})
        self.assertAlmostEqual(pol.masked["SkewerPiece_kiwi_2"], 98.5 + mod.FAIL_MASK_S)
        self.assertIn("for the same reason", pol.guard_note)
        pol.rows.append(dict(t=99.0, running_skill=None, available=FOUR[1:3]))
        pol.note_result(fail("SkewerPiece_orange_2", 99.2))
        pol.note_result(fail("SkewerPiece_pineapple_2", 99.9))
        self.assertAlmostEqual(pol.masked["SkewerPiece_pineapple_2"], 99.9 + mod.SERVE_FAIL_MASK_S)
        self.assertEqual(set(pol.masked), set(FOUR))

    def test_slow_failures_count_for_the_repeat_guard(self):
        mod = load(FRUIT_PERSON_FAIL_REPEAT="3")
        pol = policy(mod)
        for i, task in enumerate(FOUR[:3]):
            pol.note_result(fail(task, 100.0 + 5 * i, dur=4.0))
        self.assertEqual(set(pol.masked), set(FOUR[:3]))
        self.assertAlmostEqual(pol.masked[FOUR[0]], 114.0 + mod.FAIL_REPEAT_MASK_S)

    def test_another_reason_a_success_no_skewer_or_the_robots_block_break_the_run(self):
        mod = load(FRUIT_PERSON_FAIL_REPEAT="3", FRUIT_PERSON_FAIL_GUARD="2")
        blocked = "stopped: gave up after 15 s: the robot kept your way blocked (shared space)"
        for name, rows, held in (
            ("another reason", [fail(FOUR[0], 1.0), fail(FOUR[1], 2.0, "stopped: no orange left in its bowl")], True),
            ("a success between", [fail(FOUR[0], 1.0), dict(fail(FOUR[2], 2.0), ok=True), fail(FOUR[1], 3.0)], True),
            ("no skewer in hand", [fail(FOUR[0], 1.0), fail(FOUR[1], 2.0)], False),
        ):
            with self.subTest(name):
                pol = policy(mod, held="skewer_2" if held else None)
                for row in rows:
                    pol.note_result(row)
                self.assertEqual(pol.masked, {})
        pol = policy(mod)
        pol.note_result(fail(FOUR[0], 1.0))
        pol.note_result(fail(FOUR[2], 2.0, blocked, dur=15.0))
        pol.note_result(fail(FOUR[1], 18.0))
        self.assertEqual(set(pol.masked), {FOUR[0], FOUR[1]})

    def test_one_job_repeating_keeps_its_own_guards_words_and_mask(self):
        mod = load(FRUIT_PERSON_FAIL_REPEAT="3", FRUIT_PERSON_FAIL_GUARD="2")
        pol = policy(mod)
        pol.note_result(fail("SkewerPiece_kiwi_2", 100.0))
        pol.note_result(fail("SkewerPiece_kiwi_2", 100.6))
        self.assertEqual(pol.masked, {"SkewerPiece_kiwi_2": 100.6 + mod.FAIL_MASK_S})
        self.assertIn("SkewerPiece_kiwi_2 failed 2 times in a row without moving (", pol.guard_note)
        self.assertIsNone(pol.cause_streak)


if __name__ == "__main__":
    unittest.main()
