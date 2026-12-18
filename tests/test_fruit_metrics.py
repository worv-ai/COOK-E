"""Fruit-skewer work-remaining cost, AUC and S on hand-made states (cooke.evaluation.fruit_metrics)."""

import json
import math
import tempfile
import unittest
from pathlib import Path

from cooke.evaluation import fruit_metrics as fm
from cooke.tasks.fruit_skewer.score import SkewerState

COSTS = dict(median_s={"PickSkewer": 20.0, "SkewerPiece": 50.0, "SkewerPiece_banana": 40.0, "TakeOffTop": 30.0,
                       "ServeSkewer": 25.0}, gap_s=1.0)  # fmt: skip
PROFILE = dict(skewers=[["banana", "grape_red"], ["pineapple"]], must_not=["kiwi"])
STOCK = dict(banana=3, grape_red=3, pineapple=3, kiwi=3)


def state(**kw):
    base = dict(served=[], held=None, loose=[], free_sticks=3, stock=dict(STOCK))
    base.update(kw)
    return SkewerState(**base)


class FruitCostTest(unittest.TestCase):
    def test_start_is_the_whole_plan(self):
        self.assertAlmostEqual(fm.V(state(), PROFILE, COSTS), 237.0)

    def test_held_prefix_saves_the_pick_and_the_pieces(self):
        self.assertAlmostEqual(fm.V(state(held=["banana"]), PROFILE, COSTS), 237.0 - 21 - 41)

    def test_wrong_top_piece_costs_a_take_off(self):
        self.assertAlmostEqual(fm.V(state(held=["banana", "pineapple"]), PROFILE, COSTS), 31 + 51 + 26 + 98)

    def test_loose_skewer_is_picked_up(self):
        self.assertAlmostEqual(fm.V(state(loose=[["pineapple"]]), PROFILE, COSTS), 139 + 21 + 26)

    def test_served_exact_is_done(self):
        self.assertEqual(fm.V(state(served=[["banana", "grape_red"], ["pineapple"]]), PROFILE, COSTS), 0.0)
        self.assertAlmostEqual(fm.V(state(served=[["pineapple"]]), PROFILE, COSTS), 139.0)

    def test_out_of_stock_or_sticks_is_infinite(self):
        self.assertTrue(math.isinf(fm.V(state(stock=dict(STOCK, pineapple=0)), PROFILE, COSTS)))
        self.assertTrue(math.isinf(fm.V(state(free_sticks=1), PROFILE, COSTS)))

    def test_state_of_row(self):
        row = dict(skewers={
            "skewer_person_1": dict(where="held_person", stack=["banana"]),
            "skewer_person_2": dict(where="holder_person", stack=[]),
            "skewer_person_3": dict(where="plate", stack=["pineapple"]),
            "skewer_robot_1": dict(where="held_robot", stack=["kiwi"]),
            "skewer_robot_2": dict(where="holder_robot", stack=[]),
        }, state=dict(stock=STOCK))  # fmt: skip
        s = fm.state_of_row(row)
        self.assertEqual(s.served, [["pineapple"]])
        self.assertEqual(s.held, ["banana"])
        self.assertEqual(s.loose, [["kiwi"]])
        self.assertEqual(s.free_sticks, 1)
        self.assertAlmostEqual(fm.V(s, PROFILE, COSTS), 51 + 26)


P4X4 = dict(setup="pattern4x4", skewers=[["pineapple", "orange"], ["pineapple", "kiwi"]], must_not=[], strict=[[], []],
            people=["Mia", "Sam"])  # fmt: skip


class Fruit4x4FixTest(unittest.TestCase):
    """Rule: pieces off their bowl still count, and a wrong served skewer costs only its fix."""

    def row(self, **loose):
        sk = {"skewer_1": dict(where="holder_shared", stack=[]), "skewer_2": dict(where="holder_shared", stack=[])}
        return dict(t=1.0, skewers=sk, stock={"pineapple": 1, "orange": 1, "kiwi": 1}, loose=loose,
                    stock_has_held=True)  # fmt: skip

    def test_robot_held_piece_counts(self):
        s = fm.state_of_row(self.row(pineapple_2="held_robot"))
        self.assertEqual(s.stock["pineapple"], 2)
        self.assertTrue(math.isfinite(fm.V(s, P4X4, COSTS)))

    def test_floor_and_own_held_piece_do_not_count_twice(self):
        s = fm.state_of_row(self.row(pineapple_2="floor", kiwi_2="held_person"))
        self.assertEqual((s.stock["pineapple"], s.stock["kiwi"]), (1, 1))

    def test_wrong_served_skewer_costs_its_fix(self):
        s = state(served=[["pineapple", "orange"], ["orange", "kiwi"]], stock={"pineapple": 1}, free_sticks=2)
        self.assertAlmostEqual(fm.V(s, P4X4, COSTS), 21 + 2 * 31 + 51 + 51 + 26)


class FruitAucTest(unittest.TestCase):
    def test_step_auc_holds_the_last_value(self):
        trace = [dict(t=0.0, progress=0.0), dict(t=10.0, progress=0.5), dict(t=20.0, progress=1.0)]
        self.assertAlmostEqual(fm.auc(trace, 40.0), (10 * 0.5 + 20 * 1.0) / 40)
        self.assertAlmostEqual(fm.auc(trace, 15.0), (5 * 0.5) / 15)

    def test_collab_scores(self):
        rows = [dict(run="solo", AUC=0.6), dict(run="pair", AUC=0.8), dict(run="x", AUC=0.7)]
        fm.collab_scores(rows, "solo", "pair")
        self.assertEqual([r["S"] for r in rows], [0.0, 1.0, 0.5])

    def test_build_costs_and_run_trace(self):
        rows = [dict(task="PickSkewer_1", ok=True, t_start=0.0, t_end=20.0),
                dict(task="SkewerPiece_banana_1", ok=False, t_start=20.5, t_end=60.5),
                dict(task="ServeSkewer_1", ok=True, t_start=61.0, t_end=86.0)]  # fmt: skip
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "episode.json").write_text(json.dumps(dict(
                human=dict(skills=rows), sim_s=90.0, time_origin_s=0.0,
                target_timeline=[dict(t=0.0, profile=dict(skewers=[["banana"]], must_not=[]))])))  # fmt: skip
            costs = fm.build_costs(run / "episode.json")
            self.assertEqual(costs["median_s"]["SkewerPiece_banana"], 40.0)
            self.assertEqual(costs["gap_s"], 0.5)
            empty = {"skewer_person_1": dict(where="holder_person", stack=[])}
            eng = [dict(t=0.0, skewers=empty, state=dict(stock=STOCK)),
                   dict(t=10.0, skewers={"skewer_person_1": dict(where="held_person", stack=[])}, state=dict(stock=STOCK)),
                   dict(t=30.0, skewers={"skewer_person_1": dict(where="held_person", stack=[])}, state=dict(stock=STOCK)),
                   dict(t=55.0, skewers={"skewer_person_1": dict(where="floor", stack=["banana"])},
                        state=dict(stock=dict(STOCK, banana=2))),
                   dict(t=86.0, skewers={"skewer_person_1": dict(where="plate", stack=["banana"])},
                        state=dict(stock=dict(STOCK, banana=2)))]  # fmt: skip
            (run / "engine.jsonl").write_text("".join(json.dumps(r) + "\n" for r in eng))
            tr = fm.run_trace(run, costs)
            v0 = 3 * 0.5 + 20 + 40 + 25
            self.assertAlmostEqual(list(tr["V0"].values())[0], v0)
            self.assertEqual([r["t"] for r in tr["raw"]], [0.0, 10.0, 55.0, 86.0])
            self.assertEqual(tr["raw"][2]["progress"], 0.0)
            self.assertEqual([r["progress"] for r in tr["flat"]], [0.0, round(1 - (v0 - 20.5) / v0, 4), 1.0])


    def test_end_at_done_holds_the_done_state(self):
        rows = [dict(task="PickSkewer_1", ok=True, t_start=0.0, t_end=20.0),
                dict(task="SkewerPiece_banana_1", ok=True, t_start=20.5, t_end=60.5),
                dict(task="ServeSkewer_1", ok=True, t_start=61.0, t_end=86.0)]  # fmt: skip
        done, knocked = dict(headline=1.0, finished=True, served=1), dict(headline=0.0, finished=False, served=0)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "episode.json").write_text(json.dumps(dict(
                human=dict(skills=rows), sim_s=200.0, time_origin_s=0.0, verdict=knocked, stopped="sim cap 200 s",
                target_timeline=[dict(t=0.0, profile=dict(skewers=[["banana"]], must_not=[]))])))  # fmt: skip
            sk = lambda where, stack: {"skewer_person_1": dict(where=where, stack=stack)}  # noqa: E731
            eng = [dict(t=0.0, skewers=sk("holder_person", []), state=dict(stock=STOCK)),
                   *[dict(t=t, skewers=sk("plate", ["banana"]), state=dict(stock=dict(STOCK, banana=2)), verdict=done)
                     for t in (86.0, 87.0, 88.0)],
                   dict(t=88.43, skewers=sk("plate", ["banana"]), state=dict(stock=dict(STOCK, banana=2)),
                        verdict=dict(knocked, served=1)),
                   dict(t=120.0, skewers=sk("floor", ["banana"]), state=dict(stock=dict(STOCK, banana=2)),
                        verdict=knocked)]  # fmt: skip
            (run / "engine.jsonl").write_text("".join(json.dumps(r) + "\n" for r in eng))
            costs = fm.build_costs(run / "episode.json")
            self.assertEqual(fm.done_at(run), 86.0)
            full = fm.run_metrics("r", run, costs, 200.0, 86.0)
            cut = fm.run_metrics("r", run, costs, 200.0, 86.0, end_at_done=True)
            self.assertEqual((full["score"], cut["score"]), (0.0, 1.0))
            self.assertEqual([r["t"] for r in cut["trace"]], [0.0, 86.0])
            self.assertAlmostEqual(cut["AUC"], (200.0 - 86.0) / 200.0)
            self.assertLess(full["AUC"], cut["AUC"])
            self.assertEqual((cut["end_at_done_s"], cut["V_end_s"], cut["observed_s"]), (86.0, 0.0, 86.0))

    def test_done_needs_the_goal_to_stay_met(self):
        done, short = dict(finished=True), dict(finished=False)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for rows, want in [([(50.0, short), (51.0, done), (51.2, short), (52.0, short)], None),
                               ([(51.0, done), (51.2, short), (60.0, done), (61.0, done), (62.0, done)], 60.0),
                               ([(50.0, short), (60.0, done), (61.0, done)], 60.0)]:
                (run / "engine.jsonl").write_text("".join(json.dumps(dict(t=t, verdict=v)) + "\n" for t, v in rows))
                self.assertEqual(fm.done_at(run), want)


class FruitMembershipDipTest(unittest.TestCase):
    def test_piece_off_every_list_still_counts(self):
        """A piece blinking off a stick's pierced list (accounted nowhere) stays available, as the recorded_work
        keeps its costs through short membership dips; a piece on the floor does not."""
        row = dict(skewers={"skewer_3": dict(where="plate", stack=["pineapple"])}, stock=dict(orange=0, pineapple=1),
                   loose={"pineapple_2": "floor"}, saucer=[])  # fmt: skip
        totals = dict(orange=1, pineapple=3)
        self.assertEqual(fm.state_of_row(row).stock.get("orange", 0), 0)
        self.assertEqual(fm.state_of_row(row, totals).stock, dict(orange=1, pineapple=1))


class FruitBurdenTest(unittest.TestCase):
    def test_pair_counts_person_a_only(self):
        """As the sandwich metric: two people report person A's burden, not the sum; the robot is not a person."""
        with tempfile.TemporaryDirectory() as tmp:
            act = {"0": dict(active_work_s=390.0, recovery_s=3.0), "1": dict(active_work_s=370.0, recovery_s=1.0)}
            (Path(tmp) / "activity.json").write_text(json.dumps(dict(actors=act)))
            self.assertEqual(fm.active_work(Path(tmp)), 393.0)
            act = {"human": dict(active_work_s=480.0), "robot": dict(active_work_s=140.0)}
            (Path(tmp) / "activity.json").write_text(json.dumps(dict(actors=act)))
            self.assertEqual(fm.active_work(Path(tmp)), 480.0)


if __name__ == "__main__":
    unittest.main()
