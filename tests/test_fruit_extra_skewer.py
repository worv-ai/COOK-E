"""A served skewer no target uses is remaining work, and "finished" is exact success.

Before, V was 0 as soon as every target skewer was matched, so four right skewers plus a fifth loaded one on the plate
read as finished with p = 1 (the 2 s held "served" stop ended the run) while exact success was False.

    python -m pytest tests/test_fruit_extra_skewer.py -q
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cooke.evaluation import fruit_metrics as fm  # noqa: E402
from cooke.tasks.fruit_skewer import profile as fp  # noqa: E402
from cooke.tasks.fruit_skewer import score as fs  # noqa: E402

SCRIPT = yaml.safe_load((ROOT / "configs/tasks/fruit-skewer/recipe.yaml").read_text())
PROF = fp.sample_types2x2(7, SCRIPT)
A, B = (list(t) for t in PROF["types"])
STOCK = {k: 4 for k in SCRIPT["fruits"]}
D = dict(fs.DEFAULT_TIMES)
OFF = D["gap"] + D["PickSkewer"]
COSTS = dict(median_s={"PickSkewer": 20.0, "SkewerPiece": 50.0, "TakeOffTop": 30.0, "ServeSkewer": 25.0}, gap_s=1.0)
FM_OFF = 21.0
OFFICIAL = [A, A, B, B]
SPARE_KIWI = ["kiwi"]


def engine(served, held=None, profile=PROF):
    """A FruitSkewerState with a hand-made table (no MuJoCo scene): its verdict() only."""
    from cooke.tasks.fruit_skewer import state as fst

    st = object.__new__(fst.FruitSkewerState)
    st.profile, st.times, st.scene = profile, D, None
    skewers = {f"skewer_{i + 1}": dict(stack=list(m), served=True, where="plate", owner="shared")
               for i, m in enumerate(served)}  # fmt: skip
    for j in range(max(0, 4 - len(served))):
        skewers[f"skewer_{20 + j}"] = dict(stack=[], served=False, where="holder_shared", owner="shared")
    if held is not None:
        skewers["skewer_9"] = dict(stack=list(held), served=False, where="held_person", owner="shared")
    used = {k: sum(m.count(k) for m in [*served, held or []]) for k in STOCK}
    st.state = dict(skewers=skewers, pieces={}, stock={k: max(0, n - used[k]) for k, n in STOCK.items()}, saucer=[])
    st.start_state = fs.SkewerState.start(stock=STOCK, free_sticks=4)
    return st.verdict()


class VerdictTests(unittest.TestCase):
    def test_official_four_is_unchanged(self):
        v = engine(OFFICIAL)
        got = (v["V"], v["p"], v["exact_success"], v["finished"], v["extra_skewers"])
        self.assertEqual(got, (0.0, 1.0, True, True, 0))

    def test_four_right_plus_an_extra_is_not_finished(self):
        v = engine([*OFFICIAL, SPARE_KIWI])
        self.assertFalse(v["finished"])
        self.assertFalse(v["exact_success"])
        self.assertEqual(v["extra_skewers"], 1)
        self.assertAlmostEqual(v["V"], round(OFF, 1))
        self.assertLess(v["p"], 1.0)
        self.assertGreater(v["p"], 0.9)
        v2 = engine([*OFFICIAL, A, SPARE_KIWI])
        self.assertAlmostEqual(v2["V"], round(2 * OFF, 1))
        self.assertFalse(v2["finished"])

    def test_banned_item_on_the_plate_is_not_finished(self):
        for extra in (["cherry_tomato"], ["strawberry", "olive_green"]):
            v = engine([*OFFICIAL, extra])
            self.assertFalse(v["finished"], extra)
            self.assertTrue(v["banned_on_plate"], extra)
            self.assertGreater(v["V"], 0.0)
        prof = dict(PROF, must_not=["kiwi"])
        v = engine(OFFICIAL, profile=prof)
        self.assertFalse(v["finished"])
        self.assertFalse(v["exact_success"])

    def test_a_skewer_in_his_hand_does_not_matter(self):
        v = engine(OFFICIAL, held=SPARE_KIWI)
        self.assertEqual((v["V"], v["finished"], v["exact_success"]), (0.0, True, True))

    def test_three_right_and_one_missing(self):
        v = engine([A, A, B])
        self.assertFalse(v["finished"])
        self.assertGreater(v["V"], 0.0)


class PlannerTests(unittest.TestCase):
    STATES = [
        dict(served=OFFICIAL),
        dict(served=[list(reversed(A)), A, B, list(reversed(B))]),
        dict(served=[*OFFICIAL, SPARE_KIWI]),
        dict(served=[*OFFICIAL, ["cherry_tomato"]]),
        dict(served=[*OFFICIAL, A]),
        dict(served=OFFICIAL, held=SPARE_KIWI),
        dict(served=[A, A, B]),
        dict(served=[A, A, B, A]),
        dict(served=[A, A, B, ["kiwi", "kiwi", "orange"]]),
    ]

    def _states(self):
        for kw in self.STATES:
            used = {k: sum(m.count(k) for m in [*kw["served"], kw.get("held") or []]) for k in STOCK}
            yield fs.SkewerState(served=[list(m) for m in kw["served"]], held=kw.get("held"), loose=[], free_sticks=4,
                                 stock={k: max(0, n - used[k]) for k, n in STOCK.items()})  # fmt: skip

    def test_zero_work_iff_exact_success_on_both_planners(self):
        for s in self._states():
            ok = fs.score(s.served, PROF)["exact_success"]
            self.assertEqual(fs.V(s, PROF, D) == 0.0, ok, s)
            self.assertEqual(fm.V(s, PROF, COSTS) == 0.0, ok, s)

    def test_extra_costs_one_take_off_on_both_planners(self):
        done = fs.SkewerState(served=[*OFFICIAL, SPARE_KIWI], stock={})
        self.assertAlmostEqual(fs.V(done, PROF, D), OFF)
        self.assertAlmostEqual(fm.V(done, PROF, COSTS), FM_OFF)
        self.assertEqual(fs.person_alone_plan(done, PROF, D)[1], [fs.OFF_PLATE])

    def test_wrong_served_skewer_adds_its_take_off_mid_run(self):
        right3 = fs.SkewerState(served=[A, A, B], free_sticks=1, stock=dict(STOCK, strawberry=1, orange=1, kiwi=3))
        wrong = fs.SkewerState(served=[A, A, B, ["pineapple"]], free_sticks=1,
                               stock=dict(STOCK, strawberry=1, orange=1, kiwi=3, pineapple=1))  # fmt: skip
        self.assertTrue(math.isfinite(fs.V(right3, PROF, D)))
        self.assertAlmostEqual(fs.V(wrong, PROF, D), fs.V(right3, PROF, D) + OFF)
        self.assertAlmostEqual(fm.V(wrong, PROF, COSTS), fm.V(right3, PROF, COSTS) + FM_OFF)

    def test_committed_scorer_does_not_charge_an_empty_stick(self):
        s = fs.SkewerState(served=[*OFFICIAL, []], stock={})
        self.assertEqual(fm.V(s, PROF, COSTS), 0.0)
        self.assertAlmostEqual(fs.V(s, PROF, D), OFF)

    def test_pattern4x4_fix_charges_an_unused_wrong_skewer(self):
        s = fs.SkewerState(served=[A, A, B, ["kiwi"], ["pineapple"]], free_sticks=0,
                           stock=dict(strawberry=1, orange=1, kiwi=0, pineapple=0))  # fmt: skip
        self.assertTrue(math.isinf(fs.plan_4x4(s, PROF, lambda t: 1.0)[0]))
        cost, tasks = fm.plan(s, PROF, COSTS)
        self.assertTrue(math.isfinite(cost))
        self.assertEqual(tasks.count(fs.OFF_PLATE), 1)


if __name__ == "__main__":
    unittest.main()
