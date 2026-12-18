"""Fruit-skewer scoring (partial credit), the person-alone remaining time V(s), the progress integral, the profile sampler
and the surprise's choice (tasks/fruit_skewer/score.py, tasks/fruit_skewer/profile.py,
tasks/fruit_skewer/surprise.py). Pure Python: no scene is loaded."""

import math
import unittest

from cooke.tasks.fruit_skewer import profile as fp
from cooke.tasks.fruit_skewer import score as fs
from cooke.tasks.fruit_skewer import surprise as fsu

S, B, GG, GR, P, M, K = "strawberry", "banana", "grape_green", "grape_red", "pineapple", "melon", "kiwi"
TOM, OLV = "cherry_tomato", "olive_green"
PROFILE = dict(skewers=[[S, B, GG, P], [M, GR, S]], must_not=[K])
D = dict(fs.DEFAULT_TIMES)


def cost(*tasks):
    return sum(D["gap"] + D[t] for t in tasks)


class EditDistanceTests(unittest.TestCase):
    def test_levenshtein(self):
        self.assertEqual(fs.edit_distance([S, B, GG, P], [S, B, GG, P]), 0)
        self.assertEqual(fs.edit_distance([B, S, GG, P], [S, B, GG, P]), 2)
        self.assertEqual(fs.edit_distance([S, B, P], [S, B, GG, P]), 1)
        self.assertEqual(fs.edit_distance([S, B, GG, P, M], [S, B, GG, P]), 1)
        self.assertEqual(fs.edit_distance([], [S, B, GG, P]), 4)
        self.assertEqual(fs.edit_distance([S, M, GG, P], [S, B, GG, P]), 1)


class SkewerScoreTests(unittest.TestCase):
    def test_exact_is_one(self):
        self.assertEqual(fs.skewer_score([S, B, GG, P], [S, B, GG, P], [K]), 1.0)

    def test_partial_credit_is_one_minus_distance_over_target_length(self):
        self.assertAlmostEqual(fs.skewer_score([B, S, GG, P], [S, B, GG, P]), 0.5)
        self.assertAlmostEqual(fs.skewer_score([S, B, P], [S, B, GG, P]), 0.75)
        self.assertAlmostEqual(fs.skewer_score([S, B, GG, P, M], [S, B, GG, P]), 0.75)
        self.assertAlmostEqual(fs.skewer_score([M, GR, S], [M, GR, B]), 1 - 1 / 3)

    def test_clipped_at_zero(self):
        self.assertEqual(fs.skewer_score([M, M, M, M, M, M, M], [S, B, GG]), 0.0)
        self.assertEqual(fs.skewer_score([], [S, B, GG, P]), 0.0)

    def test_must_not_or_trap_zeroes_the_skewer(self):
        self.assertEqual(fs.skewer_score([S, B, GG, P, K], [S, B, GG, P], [K]), 0.0)
        self.assertEqual(fs.skewer_score([S, B, TOM, P], [S, B, GR, P], fp.banned(PROFILE)), 0.0)
        self.assertEqual(fs.skewer_score([S, OLV, GG, P], [S, B, GG, P], fp.banned(PROFILE)), 0.0)


class ScoreTests(unittest.TestCase):
    def test_all_exact(self):
        r = fs.score([[M, GR, S], [S, B, GG, P]], PROFILE)
        self.assertEqual(r["headline"], 1.0)
        self.assertTrue(r["exact_success"])
        self.assertEqual(r["exact_skewers"], 2)
        self.assertEqual(r["extra_skewers"], 0)

    def test_headline_is_the_mean_over_target_skewers(self):
        r = fs.score([[B, S, GG, P], [M, GR, S]], PROFILE)
        self.assertAlmostEqual(r["headline"], (0.5 + 1.0) / 2)
        self.assertFalse(r["exact_success"])
        self.assertEqual(r["exact_skewers"], 1)

    def test_served_is_required(self):
        r = fs.score([[S, B, GG, P]], PROFILE)
        self.assertAlmostEqual(r["headline"], 0.5)
        self.assertFalse(r["exact_success"])
        self.assertIsNone(r["per_target"][1]["made"])
        self.assertEqual(fs.score([], PROFILE)["headline"], 0.0)

    def test_best_one_to_one_matching(self):
        r = fs.score([[M, GR, B], [S, B, GG]], PROFILE)
        self.assertAlmostEqual(r["headline"], ((1 - 1 / 4) + (1 - 1 / 3)) / 2, places=3)
        self.assertEqual(r["per_target"][0]["made"], [S, B, GG])
        self.assertEqual(r["per_target"][1]["made"], [M, GR, B])

    def test_banned_skewer_scores_zero_and_is_reported(self):
        r = fs.score([[S, B, GG, P, K], [M, GR, S]], PROFILE)
        self.assertAlmostEqual(r["headline"], 0.5)
        self.assertEqual(r["banned_on_plate"], [K])
        r = fs.score([[S, B, TOM, P], [M, GR, S]], PROFILE)
        self.assertEqual(r["banned_on_plate"], [TOM])
        self.assertAlmostEqual(r["headline"], 0.5)

    def test_extra_skewer_is_a_side_column_only(self):
        r = fs.score([[S, B, GG, P], [M, GR, S], [GG, GG, GG]], PROFILE)
        self.assertEqual(r["headline"], 1.0)
        self.assertEqual(r["extra_skewers"], 1)
        self.assertFalse(r["exact_success"])
        self.assertAlmostEqual(r["score_with_extras"], 2 / 3, places=3)

    def test_wrong_order_example(self):
        r = fs.score([[S, GG, B, P], [M, GR, S]], PROFILE)
        self.assertAlmostEqual(r["per_target"][0]["score"], 0.5)
        self.assertEqual(r["per_target"][0]["edit_distance"], 2)


class RemainingTimeTests(unittest.TestCase):
    def start(self, **kw):
        s = fs.SkewerState.start()
        for k, v in kw.items():
            setattr(s, k, v)
        return s

    def test_start_is_the_full_person_alone_build(self):
        t, tasks = fs.person_alone_plan(self.start(), PROFILE, D)
        self.assertAlmostEqual(t, cost(*["PickSkewer"] * 2, *["SkewerPiece"] * 7, *["ServeSkewer"] * 2))
        self.assertEqual(tasks.count("PickSkewer"), 2)

    def test_done_is_zero(self):
        self.assertEqual(fs.V(self.start(served=[[S, B, GG, P], [M, GR, S]]), PROFILE, D), 0.0)

    def test_held_prefix_is_reused_and_a_wrong_top_costs_a_take_off(self):
        s = self.start(held=[S, B])
        self.assertAlmostEqual(fs.V(s, PROFILE, D), cost("SkewerPiece", "SkewerPiece", "ServeSkewer", "PickSkewer",
                                                         *["SkewerPiece"] * 3, "ServeSkewer"))  # fmt: skip
        s = self.start(held=[S, GG])
        self.assertAlmostEqual(fs.V(s, PROFILE, D) - fs.V(self.start(held=[S]), PROFILE, D), D["gap"] + D["TakeOffTop"])

    def test_wrong_served_skewer_needs_a_new_one(self):
        s = self.start(served=[[B, S, GG, P]], free_sticks=2)
        t, tasks = fs.person_alone_plan(s, PROFILE, D)
        self.assertEqual(tasks.count("PickSkewer"), 2)
        self.assertTrue(math.isfinite(t))

    def test_out_of_stock_or_sticks_is_unreachable(self):
        s = self.start(stock={**{k: 3 for k in fp.FRUITS}, P: 0})
        self.assertEqual(fs.V(s, PROFILE, D), math.inf)
        self.assertEqual(fs.V(self.start(free_sticks=1), PROFILE, D), math.inf)

    def test_progress_integral(self):
        start = self.start()
        v0 = fs.V(start, PROFILE, D)
        half = self.start(served=[[S, B, GG, P]], free_sticks=2,
                          stock={**{k: 3 for k in fp.FRUITS}, S: 2, B: 2, GG: 2, P: 2})  # fmt: skip
        rows = [dict(t=0.0, state=start.to_json()), dict(t=50.0, state=half.to_json())]
        r = fs.progress(rows, [(0.0, PROFILE)], start, D, T=100.0)
        p_half = 1 - fs.V(half, PROFILE, D) / v0
        self.assertAlmostEqual(r["points"][1][1], round(p_half, 4))
        self.assertAlmostEqual(r["A"], round(p_half * 0.5, 4), places=3)

    def test_auc_step_function(self):
        self.assertAlmostEqual(fs.auc([(0.0, 0.0), (10.0, 1.0)], 20.0), 0.5)
        self.assertEqual(fs.auc([], 10.0), 0.0)


class ProfileTests(unittest.TestCase):


    def test_each_difference_kind(self):
        import random

        for kind in fp.DIFF_KINDS:
            prof = fp.usual_from_script()
            prof = dict(skewers=[list(s) for s in prof["skewers"]], must_not=list(prof["must_not"]))
            note = fp._differ(prof, kind, random.Random(3))
            self.assertIsNotNone(note, kind)
            self.assertNotEqual(prof["skewers"], fp.USUAL["skewers"], kind)
        prof = dict(skewers=[[S, B, GG], [M, GR, S]], must_not=[K])
        self.assertIsNone(fp._differ(prof, "fewer", random.Random(0)))

    def test_unsolvable_is_rejected(self):
        too_many = dict(skewers=[[S, S, S], [S, B, GG]], must_not=[K])
        self.assertFalse(fp.solvable_by_person(too_many)[0])
        with_trap = dict(skewers=[[S, TOM, B], [M, GR, S]], must_not=[K])
        self.assertFalse(fp.solvable_by_person(with_trap)[0])

    def test_goals_have_no_hints(self):
        u = fp.usual_from_script()
        self.assertEqual(fp.usual_goal(u, "I1"), fp.GOAL_I1)
        u0 = fp.usual_goal(u, "U0")
        self.assertIn("usual", u0)
        for word in ("ask", "differ", "hidden", "check"):
            self.assertNotIn(word, u0.lower())


class FakeEngine:
    def __init__(self, profile, stock, on_sticks=()):
        self.profile = dict(profile)
        self.events, self.target_history = [], [dict(t=0.0, profile=dict(profile))]
        self.times = D
        self.parked_kinds = []
        self._stock = stock
        self._on = list(on_sticks)

    def skewer_state(self):
        return fs.SkewerState(served=[], held=None, free_sticks=3, stock=dict(self._stock))

    def park_kind(self, kind):
        self.parked_kinds.append(kind)
        return [f"{kind}_1"]


def fake_state(t, first, on_sticks=()):
    return dict(t=t, first_piece_t=first, skewers={"skewer_person_1": dict(stack=list(on_sticks))}, pieces={})


class SurpriseTests(unittest.TestCase):
    def test_trigger(self):
        s = fsu.FruitSurprise(fsu.draw_surprise(1))
        self.assertFalse(s.due(fake_state(10.0, None)))
        self.assertFalse(s.due(fake_state(10.0, 7.0)))
        self.assertTrue(s.due(fake_state(12.5, 7.0)))
        self.assertTrue(s.due(fake_state(fsu.FALLBACK_S, None)))

    def test_runs_out_replaces_an_untouched_fruit_and_parks_it(self):
        plan = dict(kind="runs_out", order=[S, B, GG, P, M, GR, K], seed=0, fired=False, skipped=None)
        eng = FakeEngine(PROFILE, {k: 3 for k in fp.FRUITS})
        s = fsu.FruitSurprise(plan)
        ev = s.tick(eng, fake_state(20.0, 10.0, on_sticks=[S]))
        self.assertEqual(ev["kind"], "surprise")
        self.assertEqual(ev["fruit"], B)
        self.assertEqual(eng.parked_kinds, [B])
        flat = [k for sk in eng.profile["skewers"] for k in sk]
        self.assertNotIn(B, flat)
        self.assertIn(ev["alternative"], flat)
        self.assertEqual(len(eng.target_history), 2)
        self.assertIsNone(s.tick(eng, fake_state(30.0, 10.0)))

    def test_change_mind_makes_a_must_not(self):
        plan = dict(kind="change_mind", order=[B, S, GG, P, M, GR, K], seed=0, fired=False, skipped=None)
        eng = FakeEngine(PROFILE, {k: 3 for k in fp.FRUITS})
        ev = fsu.FruitSurprise(plan).tick(eng, fake_state(20.0, 10.0))
        self.assertEqual(ev["fruit"], B)
        self.assertIn(B, eng.profile["must_not"])
        self.assertEqual(eng.profile["skewers"][0], [S, GG, P])
        self.assertEqual(eng.parked_kinds, [])

    def test_skipped_when_nothing_is_left(self):
        plan = dict(kind="runs_out", order=list(fp.FRUITS), seed=0, fired=False, skipped=None)
        eng = FakeEngine(PROFILE, {k: 3 for k in fp.FRUITS})
        ev = fsu.FruitSurprise(plan).tick(eng, fake_state(20.0, 10.0, on_sticks=[S, B, GG, P, M, GR]))
        self.assertEqual(ev["kind"], "surprise_skipped")


if __name__ == "__main__":
    unittest.main()
