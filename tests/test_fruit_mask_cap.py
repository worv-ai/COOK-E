"""A mask that would leave the Fruit model person nothing to do while he holds a skewer lasts at most 10 s (F3).

One run (Astra, latency-aware, talk): SkewerPiece_strawberry_2 failed three times in a row (232-243 s, "pinch:
directly above: right hand pose unreachable (the body ends 4.6/4.7/4.7 cm from the target)"), FAIL_REPEAT masked it
120 s, and with his loaded skewer_2 in hand nothing else was offered until 365 s (a loaded skewer is never put down)."""

import importlib
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]
KEYS = ("FRUIT_PERSON_FAIL_REPEAT", "FRUIT_PERSON_FAIL_GUARD")
PINCH = "stopped: pinch: directly above: right hand pose unreachable (the body ends {} cm from the target). This motion " \
        "was not executed."  # fmt: skip
MASKED_JOB_RUN = [(232.32, 236.09, "4.6"), (236.7, 239.73, "4.7"), (240.34, 243.37, "4.7")]


def load(**env):
    for k in KEYS:
        os.environ.pop(k, None)
    os.environ.update(env)
    from cooke.tasks.fruit_skewer import qwen_person as fruit_skewer_qwen

    return importlib.reload(fruit_skewer_qwen)


def policy(mod, held="skewer_2", offered=("SkewerPiece_strawberry_2",)):
    pol = mod.QwenFruitPolicy.__new__(mod.QwenFruitPolicy)
    pol.last_result, pol.fail_streak, pol.masked, pol.guard_note, pol.repeat_streak = None, None, {}, None, None
    skewers = {"skewer_2": dict(where="held_person" if held else "holder_person"), "skewer_3": dict(where="plate")}
    pol.engine = SimpleNamespace(state=dict(skewers=skewers))
    pol.rows = [dict(t=230.0, running_skill=None, available=list(offered)),
                dict(t=231.0, running_skill="SkewerPiece_kiwi_2", available=[])]
    return pol


def replay(pol, task="SkewerPiece_strawberry_2"):
    for start, end, cm in MASKED_JOB_RUN:
        pol.note_result(dict(task=task, ok=False, result=PINCH.format(cm), t_start=start, t_end=end))


class MaskCapTest(unittest.TestCase):
    def tearDown(self):
        load()

    def test_recorded_run_the_only_job_is_masked_10_s_not_120(self):
        mod = load(FRUIT_PERSON_FAIL_REPEAT="3", FRUIT_PERSON_FAIL_GUARD="2")
        pol = policy(mod)
        replay(pol)
        self.assertAlmostEqual(pol.masked["SkewerPiece_strawberry_2"], 243.37 + mod.SERVE_FAIL_MASK_S)
        self.assertIn("not offered for the next 10 s", pol.guard_note)

    def test_another_job_offered_or_no_skewer_in_hand_keeps_120_s(self):
        mod = load(FRUIT_PERSON_FAIL_REPEAT="3", FRUIT_PERSON_FAIL_GUARD="2")
        for pol in (policy(mod, offered=("SkewerPiece_strawberry_2", "SkewerPiece_kiwi_2")), policy(mod, held=None)):
            replay(pol)
            self.assertAlmostEqual(pol.masked["SkewerPiece_strawberry_2"], 243.37 + mod.FAIL_REPEAT_MASK_S)

    def test_the_other_job_masked_already_counts_as_gone_until_its_mask_ends(self):
        mod = load(FRUIT_PERSON_FAIL_REPEAT="3", FRUIT_PERSON_FAIL_GUARD="2")
        offered = ("SkewerPiece_strawberry_2", "SkewerPiece_kiwi_2")
        pol = policy(mod, offered=offered)
        pol.masked["SkewerPiece_kiwi_2"] = 250.0
        replay(pol)
        self.assertAlmostEqual(pol.masked["SkewerPiece_strawberry_2"], 243.37 + mod.SERVE_FAIL_MASK_S)
        pol = policy(mod, offered=offered)
        pol.masked["SkewerPiece_kiwi_2"] = 240.0
        replay(pol)
        self.assertAlmostEqual(pol.masked["SkewerPiece_strawberry_2"], 243.37 + mod.FAIL_REPEAT_MASK_S)

    def test_the_instant_guard_is_capped_the_same_way(self):
        mod = load(FRUIT_PERSON_FAIL_GUARD="2")
        pol = policy(mod)
        for t in (100.0, 100.6):
            pol.note_result(dict(task="SkewerPiece_strawberry_2", ok=False, result=PINCH.format("4.7"), t_start=t,
                                 t_end=t + 0.1))  # fmt: skip
        self.assertAlmostEqual(pol.masked["SkewerPiece_strawberry_2"], 100.7 + mod.SERVE_FAIL_MASK_S)
        pol = policy(mod, held=None)
        for t in (100.0, 100.6):
            pol.note_result(dict(task="SkewerPiece_strawberry_2", ok=False, result=PINCH.format("4.7"), t_start=t,
                                 t_end=t + 0.1))  # fmt: skip
        self.assertAlmostEqual(pol.masked["SkewerPiece_strawberry_2"], 100.7 + mod.FAIL_MASK_S)

    def test_the_held_skewer_from_his_observation_when_the_engine_has_none(self):
        mod = load()
        pol = mod.QwenFruitPolicy.__new__(mod.QwenFruitPolicy)
        pol.turns = [dict(observation=dict(human_engine=dict(you_hold=dict(skewer="skewer_4"))))]
        self.assertEqual(pol._held_skewer(), "skewer_4")
        pol.turns = [dict(observation=dict(you_hold=None))]
        self.assertIsNone(pol._held_skewer())
        pol.turns = []
        self.assertIsNone(pol._held_skewer())


if __name__ == "__main__":
    unittest.main()
