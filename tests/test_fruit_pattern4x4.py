"""The 4 x 4 fruit task (pattern4x4, opt-in): sampler, scorer, person-alone plan and the cost model.

    python -m unittest tests.test_fruit_pattern4x4
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cooke.evaluation import fruit_metrics as fm
from cooke.tasks.fruit_skewer import profile as fp
from cooke.tasks.fruit_skewer import score as fs

SCRIPT = dict(fruits=["strawberry", "grape_green", "grape_red", "banana", "pineapple", "melon", "kiwi"],
              usual=dict(must_not=["kiwi"]), task_setup="pattern4x4",
              pattern4x4=dict(people=["Mia", "Leo", "Mum", "Sam"], pieces=4, changes=[1, 2], stock=5, sticks=4))  # fmt: skip
P = ["pineapple", "grape_green", "banana", "strawberry"]


def profile(skewers=None, strict=None, must_not=("kiwi",)):
    skewers = skewers or [list(P) for _ in range(4)]
    return dict(setup="pattern4x4", skewers=[list(s) for s in skewers], strict=strict or [[] for _ in skewers],
                must_not=list(must_not), people=["Mia", "Leo", "Mum", "Sam"])  # fmt: skip


class SamplerTests(unittest.TestCase):
    def test_pattern_plus_one_or_two_single_fruit_changes(self):
        for seed in range(60):
            p = fp.sample_pattern4x4(seed, SCRIPT)
            self.assertEqual(len(p["skewers"]), 4)
            self.assertEqual(len(set(p["pattern"])), 4)
            self.assertNotIn("kiwi", p["pattern"])
            self.assertTrue(set(p["pattern"]) <= set(SCRIPT["fruits"]) - {"kiwi"})
            changed = [i for i, s in enumerate(p["skewers"]) if s != p["pattern"]]
            self.assertIn(len(changed), (1, 2))
            self.assertEqual(len(p["changes"]), len(changed))
            for i in changed:
                diff = [j for j in range(4) if p["skewers"][i][j] != p["pattern"][j]]
                self.assertEqual(len(diff), 1)
                self.assertNotIn(p["skewers"][i][diff[0]], p["pattern"][:diff[0]] + p["pattern"][diff[0] + 1:])
            for c in p["changes"]:
                self.assertEqual(c["place"] in p["strict"][c["skewer"]], c["kind"] == "place")
            flat = Counter(k for s in p["skewers"] for k in s)
            self.assertTrue(all(n + 1 <= 5 for n in flat.values()), flat)
            self.assertFalse(set(flat) & ({"kiwi"} | set(fp.TRAPS)))
            fp.check_profile(p)
            self.assertEqual(p["usual"]["skewers"], [p["pattern"]] * 4)

    def test_deterministic_per_seed(self):
        self.assertEqual(fp.sample_pattern4x4(7, SCRIPT), fp.sample_pattern4x4(7, SCRIPT))
        self.assertNotEqual(fp.sample_pattern4x4(7, SCRIPT)["skewers"], fp.sample_pattern4x4(8, SCRIPT)["skewers"])

    def test_four_piece_stock_preserves_order_without_a_spare(self):
        four = dict(SCRIPT, pattern4x4=dict(SCRIPT["pattern4x4"], stock=4, spare=0))
        for seed in range(60):
            p = fp.sample_pattern4x4(seed, four)
            self.assertEqual(p, fp.sample_pattern4x4(seed, SCRIPT))
            self.assertTrue(all(n <= 4 for n in fp.needs(p).values()))
        self.assertFalse(fp._stock_ok(profile(), 4))
        self.assertTrue(fp._stock_ok(profile(), 4, spare=0))

    def test_goals(self):
        p = fp.sample_pattern4x4(7, SCRIPT)
        self.assertEqual(fp.goal_4x4(p, "private-recipe"), fp.GOAL_FAMILY)
        pub = fp.goal_4x4(p, "public-recipe")
        for name in ("Mia", "Leo", "Mum", "Sam"):
            self.assertIn(name, pub)
        self.assertNotIn("change", pub)
        self.assertIn("usual", fp.goal_4x4(p, "usual"))


class ScoreTests(unittest.TestCase):
    def test_archived_seed_seven_solo_and_pair_scores(self):
        """Full final scores and served order recorded in the seed 7 H and H-H reference archives."""
        path = Path(__file__).parent / "fixtures/fruit_seed7_scores.json"
        case = json.loads(path.read_text())
        for condition, served in case["served"].items():
            with self.subTest(condition=condition):
                self.assertEqual(fs.score_pattern4x4(served, case["profile"]), case["expected"])

    def test_success_is_multiset_and_order_is_separate(self):
        prof = profile()
        rev = [list(reversed(P)) for _ in range(4)]
        sc = fs.score(rev, prof)
        self.assertTrue(sc["success"] and sc["exact_success"])
        self.assertFalse(sc["order_exact"])
        self.assertEqual(sc["order_score"], 0.0)
        self.assertEqual(sc["ok_skewers"], 4)
        sc = fs.score([list(P) for _ in range(4)], prof)
        self.assertTrue(sc["order_exact"])
        self.assertEqual(sc["order_score"], 1.0)
        self.assertEqual(sc["order_edit_mean"], 0.0)

    def test_wrong_fruit_missing_skewer_extra_and_banned(self):
        prof = profile()
        wrong = [list(P) for _ in range(3)] + [["pineapple", "grape_green", "banana", "melon"]]
        sc = fs.score(wrong, prof)
        self.assertFalse(sc["success"])
        self.assertEqual(sc["ok_skewers"], 3)
        self.assertEqual(sc["headline"], 0.75)
        sc = fs.score([list(P) for _ in range(3)], prof)
        self.assertFalse(sc["success"])
        self.assertEqual(sc["order_score"], 0.75)
        sc = fs.score([list(P) for _ in range(5)], prof)
        self.assertFalse(sc["success"])
        self.assertEqual(sc["extra_skewers"], 1)
        kiwi = [list(P) for _ in range(3)] + [["pineapple", "grape_green", "banana", "kiwi"]]
        sc = fs.score(kiwi, prof)
        self.assertEqual(sc["banned_on_plate"], ["kiwi"])
        self.assertFalse(sc["success"])

    def test_best_assignment_any_serving_order(self):
        leo = ["pineapple", "grape_green", "melon", "strawberry"]
        prof = profile([P, leo, P, P])
        served = [list(leo), list(P), list(P), list(P)]
        sc = fs.score(served, prof)
        self.assertTrue(sc["success"])
        self.assertEqual(sc["per_target"][1]["made"], leo)
        self.assertEqual(sc["order_score"], 1.0)

    def test_strict_place_is_pass_fail(self):
        mum = ["pineapple", "grape_green", "banana", "melon"]
        prof = profile([P, P, mum, P], strict=[[], [], [3], []])
        swapped = ["pineapple", "melon", "banana", "grape_green"]
        sc = fs.score([list(P), list(P), swapped, list(P)], prof)
        self.assertFalse(sc["success"])
        self.assertFalse(sc["per_target"][2]["strict_ok"])
        other = ["grape_green", "pineapple", "banana", "melon"]
        sc = fs.score([list(P), list(P), other, list(P)], prof)
        self.assertTrue(sc["success"])
        self.assertEqual(sc["per_target"][2]["order_match"], 0.5)


class PlanTests(unittest.TestCase):
    STOCK = {k: 5 for k in ("strawberry", "grape_green", "grape_red", "banana", "pineapple", "melon", "kiwi")}

    def test_keep(self):
        self.assertEqual(fs.keep_4x4(["grape_green", "pineapple"], P), 2)
        self.assertEqual(fs.keep_4x4(["grape_green", "melon"], P), 1)
        self.assertEqual(fs.keep_4x4(["banana"], ["pineapple", "grape_green", "banana", "melon"], [0]), 0)
        self.assertEqual(fs.keep_4x4(["melon", "banana"], ["pineapple", "grape_green", "banana", "melon"], [3]), 0)

    def test_plan_counts_and_done(self):
        prof = profile()
        times = dict(fs.DEFAULT_TIMES)
        start = fs.SkewerState.start(stock=self.STOCK, free_sticks=4)
        t, tasks = fs.person_alone_plan(start, prof, times)
        self.assertEqual(Counter(x.partition("_")[0] for x in tasks),
                         Counter(PickSkewer=4, SkewerPiece=16, ServeSkewer=4))  # fmt: skip
        self.assertTrue(math.isfinite(t))
        served = fs.SkewerState(served=[list(reversed(P))] * 4, stock=self.STOCK)
        self.assertEqual(fs.V(served, prof, times), 0.0)
        short = fs.SkewerState.start(stock=dict(self.STOCK, banana=3), free_sticks=4)
        self.assertTrue(math.isinf(fs.V(short, prof, times)))
        few = fs.SkewerState.start(stock=self.STOCK, free_sticks=3)
        self.assertTrue(math.isinf(fs.V(few, prof, times)))

    def test_cost_model_4x4(self):
        prof = profile()
        costs = dict(median_s=dict(PickSkewer=20.0, SkewerPiece=50.0, SkewerPiece_banana=40.0, ServeSkewer=30.0,
                                   TakeOffTop=30.0), gap_s=1.0)  # fmt: skip
        start = fs.SkewerState.start(stock=self.STOCK, free_sticks=4)
        v0 = fm.V(start, prof, costs)
        self.assertAlmostEqual(v0, 4 * 21 + 12 * 51 + 4 * 41 + 4 * 31)
        held = fs.SkewerState(held=["grape_green", "pineapple"], free_sticks=3, stock=self.STOCK)
        self.assertAlmostEqual(fm.V(held, prof, costs), v0 - 21 - 2 * 51)
        row = dict(t=0.0, skewers={"skewer_1": dict(where="holder_shared", stack=[]),
                                   "skewer_2": dict(where="held_person", stack=["pineapple"]),
                                   "skewer_3": dict(where="plate", stack=list(reversed(P)))},
                   state=dict(stock=self.STOCK))  # fmt: skip
        s = fm.state_of_row(row)
        self.assertEqual((s.held, s.free_sticks, len(s.served)), (["pineapple"], 1, 1))
        a = fm.auc([dict(t=0.0, progress=0.0), dict(t=50.0, progress=1.0)], 100.0)
        self.assertAlmostEqual(a, 0.5)


class SharedSkewerTests(unittest.TestCase):
    def test_opt_in_serving_spacing_preserves_defaults(self):
        import os
        from cooke.tasks.fruit_skewer import skills as sk

        four = SimpleNamespace(skewers=["skewer_4"])
        three = SimpleNamespace(skewers=["skewer_person_1", "skewer_person_2", "skewer_person_3"])
        with patch.dict(os.environ):
            os.environ.pop("FRUIT_SERVE_LANE_SPACING_M", None)
            self.assertEqual(sk.serve_lanes(four), sk.SERVE_LANES_4_M)
            os.environ["FRUIT_SERVE_LANE_SPACING_M"] = "0.044"
            self.assertEqual(sk.serve_lanes(three), sk.SERVE_LANES_M)
            for actual, expected in zip(sk.serve_lanes(four), (-.022, .022, -.066, .066)):
                self.assertAlmostEqual(actual, expected)

    def test_serving_clearance_uses_actual_shifted_positions(self):
        import os
        import numpy as np
        from cooke.tasks.fruit_skewer import skills as sk
        from cooke.tasks.fruit_skewer import transfer_plans

        checked = []

        def clearance(scene, skewer, xy):
            checked.append(xy.copy())
            return float(abs(xy[0] - .6))

        with patch.dict(os.environ, FRUIT_SERVE_LANE_SPACING_M="0.044"), patch.object(transfer_plans, "lane_clearance", clearance):
            candidates = transfer_plans.serve_candidates(SimpleNamespace(skewers=["skewer_4"]), "skewer_4",
                                             np.array([.6, -.1]), np.array([1., 0.]), True)
        self.assertEqual(len(candidates), 12)
        self.assertTrue(all(abs(xy[1] - (-.13)) < 1e-8 for xy in checked))
        self.assertAlmostEqual(candidates[0][1][0], .6 - .066 - .05)

    def test_stick_names(self):
        from cooke.tasks.fruit_skewer import skills as sk

        v4 = SimpleNamespace(skewers=["skewer_1", "skewer_2"])
        v3 = SimpleNamespace(skewers=["skewer_person_1", "skewer_robot_1"])
        self.assertEqual(sk.stick_of(v4, "2"), "skewer_2")
        self.assertEqual(sk.stick_of(v3, "1"), "skewer_person_1")
        self.assertEqual(sk.stick_of(v3, "skewer_robot_1"), "skewer_robot_1")
        self.assertIn("skewer_6", sk.PERSON_SKEWERS)
        self.assertIsNone(sk.in_holder(v3, "skewer_person_4"))


class RulePersonTests(unittest.TestCase):
    def test_other_needed_fruit_when_the_next_one_fails(self):
        from cooke.tasks.fruit_skewer.scripted_person import RulePerson

        prof = profile()
        engine = SimpleNamespace(profile=prof, feasible=lambda: {}, scene=SimpleNamespace(skewers=["skewer_1"]))
        person = RulePerson(engine)
        state = dict(skewers={"skewer_1": dict(where="held_person", owner="shared", stack=["pineapple"], served=False)},
                     saucer=[], pieces={}, stock={})  # fmt: skip
        self.assertEqual(person.next(state), "SkewerPiece_grape_green_1")
        for _ in range(2):
            person.note_result(dict(task="SkewerPiece_grape_green_1", ok=False, result="could not start"))
        self.assertEqual(person.next(state), "SkewerPiece_banana_1")
        state["skewers"]["skewer_1"]["stack"] = ["grape_green", "pineapple"]
        person2 = RulePerson(engine)
        self.assertEqual(person2.next(state), "SkewerPiece_banana_1")
        state["skewers"]["skewer_1"]["stack"] = ["pineapple", "banana"]
        self.assertEqual(RulePerson(engine).next(state), "SkewerPiece_grape_green_1")
        state["skewers"]["skewer_1"]["stack"] = ["pineapple", "banana", "grape_green"]
        self.assertEqual(RulePerson(engine).next(state), "SkewerPiece_strawberry_1")


class QwenFamilyTests(unittest.TestCase):
    def test_family_observation_and_prompt(self):
        import tempfile

        from cooke.tasks.fruit_skewer import qwen_person as fq

        prof = dict(fp.sample_pattern4x4(1, SCRIPT))
        engine = SimpleNamespace(profile=prof, feasible=lambda: {"PickSkewer_1": ""})
        with tempfile.TemporaryDirectory() as tmp:
            pol = fq.QwenFruitPolicy(engine, Path(tmp), "http://127.0.0.1:1/none")
            pol.family = True
            pol.prompt = pol.system_prompt_family()
            state = dict(t=0.0, skewers={"skewer_1": dict(where="holder_shared", owner="shared", stack=[],
                                                          served=False)},
                         pieces={}, stock={"banana": 5}, person_holds=[], robot_holds=[])  # fmt: skip
            obs = pol.observation(state, None)
        self.assertNotIn("family_order", obs)
        fam = obs["order"]
        self.assertEqual([x["person"] for x in fam["skewers"]], ["Mia", "Leo", "Mum", "Sam"])
        self.assertEqual(obs["your_empty_skewers"], ["1"])
        self.assertEqual(fam["notes"], prof["differs"])
        self.assertIn("one for each of four people", pol.prompt)
        self.assertNotIn("Mia's order", pol.prompt)


if __name__ == "__main__":
    unittest.main()
