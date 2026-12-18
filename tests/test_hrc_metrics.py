"""The paper metrics B, W, C and R (cooke.evaluation.hrc_metrics) on small hand-made run
records."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from cooke.evaluation.hrc_metrics import __main__ as cli
from cooke.evaluation.hrc_metrics.contribution import contribution
from cooke.evaluation.hrc_metrics.delayed_time import delayed_time
from cooke.evaluation.hrc_metrics.efficiency import Efficiency, pick_refs
from cooke.evaluation.hrc_metrics.intervals import cut, intersect, length, minus, union
from cooke.evaluation.hrc_metrics.records import episode_dir, seed_of, task_of
from cooke.evaluation.hrc_metrics.response import response
from cooke.evaluation.hrc_metrics.tasks import adapter


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def write_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    if path.suffix == ".gz":
        with gzip.open(path, "wt") as f:
            f.write(text)
    else:
        path.write_text(text)


def activity(start, end, category, task="", wait_reason=""):
    return dict(event_type="human_activity", actor_id="0",
                payload=dict(started_s=start, ended_s=end, category=category, task=task, wait_reason=wait_reason))  # fmt: skip


def canape_run(root):
    """A Canape run: blocked 8 s, waiting 5 s, fixing 6 + 3 s before the robot's last command at 80 s."""
    run = root / "final-canape-test-r1-1"
    ep = run / "seed-0/episode/run-1"
    write(run / "seed-0/case.json", {"task": "canape"})
    write(ep / "episode.json", {"sim_s": 100.0, "robot_frozen_at_s": 80.0,
                                "human_blocked": {"events": [{"t": 10.0, "t_end": 15.0}, {"t": 82.0, "t_end": 90.0}]}})  # fmt: skip
    write_lines(ep / "interfaces.jsonl.gz", [
        activity(14.0, 18.0, "wait", wait_reason="shared space: right hand / yam_left_link6"),
        activity(20.0, 30.0, "wait", wait_reason="no_running_task"),
        activity(40.0, 46.0, "recovery", task="TakeOffLayer_cracker"),
        activity(50.0, 53.0, "recovery", task="PutDownHeld"),
        activity(85.0, 95.0, "wait", wait_reason="no_running_task"),
    ])  # fmt: skip
    write_lines(ep / "engine.jsonl", [{"t": 0.0, "state": {"holders": {}}},
                                      {"t": 22.0, "state": {"holders": {"cracker_r_1": ["robot", "left"]}}},
                                      {"t": 27.0, "state": {"holders": {}}}])  # fmt: skip
    write_lines(ep / "timeline.jsonl", [
        {"t": 39.8, "command": {"type": "start_task", "task_id": "TakeOffLayer_cracker", "binding": "cracker_r_1"}},
        {"t": 49.9, "command": {"type": "put_down"}, "running_skill": "PlaceLayer_ham"},
    ])  # fmt: skip
    write(ep / "metrics.json", {"horizon_s": 200.0, "runs": [{"trace": [{"t": 0.0, "progress": 0.0}],
          "layers_counted": 3, "layer_provenance": {"a": {"placed_by": "robot"}, "b": {"placed_by": "person"},
                                                    "c": {"placed_by": "person"}}}]})  # fmt: skip
    write_lines(ep / "robot/model_policy/layout_68/trace.jsonl",
                [{"kind": "decision", "k": k, "latency_s": s, "sim_issue": 2.0 * k} for k, s in enumerate((2.0, 9.0, 4.0))])  # fmt: skip
    return run


class IntervalTest(unittest.TestCase):
    def test_union_minus_cut(self):
        self.assertEqual(union([(5, 7), (0, 2), (1, 3), (4, 4)]), [[0, 3], [5, 7]])
        self.assertEqual(minus([(0, 10)], union([(2, 3), (5, 6)])), [(0, 2), (3, 5), (6, 10)])
        self.assertEqual(cut([(0, 10), (12, 20)], 5, 15), [[5, 10], [12, 15]])
        self.assertEqual(length([[0, 3], [5, 7]]), 5)
        self.assertEqual(intersect([(0, 10), (12, 20)], [(5, 13), (19, 30)]), [[5, 10], [12, 13], [19, 20]])
        self.assertEqual(intersect([(0, 1)], [(1, 2)]), [])


class PaperBurdenTest(unittest.TestCase):
    """B is the paper's human burden, (A + V(s_end)) / A_H, the task scorer's own B."""

    class FakeAdapter:
        name = "smores"

        def efficiency_scorer(self, solos, pairs, limit, options):
            return lambda folder: (dict(S=-0.74, B=(130.2 + 4.4) / 110.52, A_H=110.52, AUC=0.61, success=True,
                                        observed_s=150.4), 222.74, "ok")  # fmt: skip

    def test_b_is_the_scorers_paper_b(self):
        refs = [dict(task="smores", seed=0, condition=c, folder=f"/refs/{c}", sim_s=111.37) for c in ("solo", "pair")]
        out = Efficiency(refs, {"smores": 222.74}).score(self.FakeAdapter(), 0, "/runs/x/seed-0")
        self.assertEqual(out["B"], (130.2 + 4.4) / 110.52)
        self.assertEqual(out["A_H_s"], 110.52)
        self.assertEqual([k for k in out if k.startswith("B")], ["B"])

    def test_one_b_column(self):
        self.assertEqual([c for c in cli.COLUMNS if c.startswith("B")], ["B"])


class DelayedTimeTest(unittest.TestCase):
    def test_canape_parts(self):
        with tempfile.TemporaryDirectory() as d:
            run = canape_run(Path(d))
            w = delayed_time(run, adapter("canape"), solo_s=100.0, limit=225.54, success=True)
        self.assertAlmostEqual(w["blocked_s"], 8.0)
        self.assertAlmostEqual(w["waiting_s"], 5.0)
        self.assertAlmostEqual(w["fixing_s"], 9.0)
        self.assertAlmostEqual(w["W"], 0.22)
        self.assertAlmostEqual(w["W_blocked"] + w["W_waiting"] + w["W_fixing"], w["W"])
        self.assertAlmostEqual(w["idle_other_s"], 5.0)
        self.assertEqual(w["robot_last_s"], 80.0)
        self.assertEqual(w["w_horizon_s"], 200.0)
        self.assertFalse(w["robot_stopped_early"])

    def test_sandwich_record_needs_the_activity_log(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "sw"
            write(
                run / "seed-204/episode.json", {"sim_s": 60.0, "human_blocked": {"events": [{"t": 5.0, "t_end": 15.0}]}}
            )
            write_lines(run / "seed-204/interfaces.jsonl.gz", [
                activity(8.0, 10.0, "wait", wait_reason="shared space: left hand / yam_right_link5")])  # fmt: skip
            w = delayed_time(run, adapter("sandwich"), solo_s=50.0, limit=153.56, success=True)
        self.assertAlmostEqual(w["blocked_s"], 2.0)

    def test_robot_stopped_early(self):
        with tempfile.TemporaryDirectory() as d:
            run = canape_run(Path(d))
            w = delayed_time(run, adapter("canape"), solo_s=100.0, limit=225.54, success=False)
        self.assertTrue(w["robot_stopped_early"])


class ContributionTest(unittest.TestCase):
    def test_canape_layers(self):
        with tempfile.TemporaryDirectory() as d:
            c = contribution(canape_run(Path(d)), adapter("canape"))
        self.assertEqual((c["C_robot_units"], c["C_units"]), (1, 3))
        self.assertAlmostEqual(c["C"], 1 / 3)

    def test_sandwich_units(self):
        frames = [
            {"t": 0.0, "holders": {"bread_1": ["person"]}, "sandwich": {"stack": []}},
            {"t": 1.0, "holders": {"bread_1": ["person"]}, "sandwich": {"stack": ["bread_1"]}},
            {"t": 2.0, "holders": {"pickle_1": ["robot"]}, "sandwich": {"stack": ["bread_1"]}},
            {"t": 3.0, "holders": {}, "sandwich": {"stack": ["bread_1", "pickle_1"]}},
            {"t": 4.0, "holders": {"red_bottle_1": ["robot"]}, "sandwich": {"stack": ["bread_1", "pickle_1"]}},
            {"t": 5.0, "holders": {"bread_2": ["person"]},
             "sandwich": {"stack": ["bread_1", "pickle_1", "bread_2"], "closed": True}, "steps": {"sauce": 4.1},
             "item_progress": {"preparation": {"stages": {"loaded": {"items": ["bread_1"]},
                                                          "toasted": {"items": ["bread_1"], "required": 1}}}}},
        ]  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            write_lines(Path(d) / "sw/seed-204/engine.jsonl", frames)
            write(Path(d) / "sw/seed-204/episode.json", {"sim_s": 6.0})
            c = contribution(Path(d) / "sw", adapter("sandwich"))
            self.assertEqual((c["C_robot_units"], c["C_units"]), (2, 6))
            rec = adapter("sandwich").contribution(Path(d) / "sw/seed-204")
            self.assertEqual([u["by"] for u in rec["units"] if u["unit"] == "toaster lever"], [None])
            press = {"event_type": "execution_result", "payload": {"result": {
                "task": "PressToasterLever", "ok": True, "t_start": 5.2, "t_end": 5.4}}}  # fmt: skip
            write_lines(Path(d) / "sw/seed-204/interfaces.jsonl.gz", [press])
            c = contribution(Path(d) / "sw", adapter("sandwich"))
            self.assertEqual((c["C_robot_units"], c["C_units"]), (2, 6))
            rec = adapter("sandwich").contribution(Path(d) / "sw/seed-204")
            self.assertEqual([u["by"] for u in rec["units"] if u["unit"] == "toaster lever"], ["person"])
            press["payload"]["result"]["task"] = "PlaceCheese_swiss"
            write_lines(Path(d) / "sw/seed-204/interfaces.jsonl.gz", [press])
            c = contribution(Path(d) / "sw", adapter("sandwich"))
        self.assertEqual((c["C_robot_units"], c["C_units"]), (3, 6))

    def test_sandwich_lever_goes_by_the_toaster_the_bread_was_toasted_in(self):
        """A toasted slice later carried past the robot's toaster keeps the person's lever press."""
        prep = lambda *toasted: {"preparation": {"stages": {"loaded": {"items": ["bread_1"]},
                                                            "toasted": {"items": list(toasted), "required": 1}}}}  # fmt: skip  # noqa: E731
        frames = [
            {"t": 1.0, "holders": {"bread_1": ["person"]}, "sandwich": {"stack": []}, "item_progress": prep(),
             "state": {"where": {"bread_1": "toaster:toaster_human"}}},
            {"t": 9.0, "holders": {}, "sandwich": {"stack": []}, "item_progress": prep("bread_1"),
             "state": {"where": {"bread_1": "toaster:toaster_human"}}},
            {"t": 12.0, "holders": {"bread_1": ["person"]}, "sandwich": {"stack": []}, "item_progress": prep("bread_1"),
             "state": {"where": {"bread_1": "toaster:toaster_robot"}}},
        ]  # fmt: skip
        press = {"event_type": "execution_result", "payload": {"result": {
            "task": "PressToasterLever", "ok": True, "t_start": 2.0, "t_end": 4.0}}}  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            write_lines(Path(d) / "sw/seed-204/engine.jsonl", frames)
            write_lines(Path(d) / "sw/seed-204/interfaces.jsonl.gz", [press])
            write(Path(d) / "sw/seed-204/episode.json", {"sim_s": 13.0})
            rec = adapter("sandwich").contribution(Path(d) / "sw/seed-204")
        self.assertEqual([(u["unit"], u["by"]) for u in rec["units"]], [("toast", "person"), ("toaster lever", "person")])

    def test_fruit_staged_piece(self):
        sk = lambda stack: {"skewer_person_1": {"stack": stack, "where": "held_person"}}  # noqa: E731
        held = {"robot": [], "person": ["skewer_person_1"]}
        frames = [
            {"t": 0.0, "loose": {"grape_1": "bowl_robot", "kiwi_1": "board_person"}, "skewers": sk([]), "held": held},
            {"t": 1.0, "loose": {"grape_1": "held_robot", "kiwi_1": "board_person"}, "skewers": sk([]), "held": held},
            {"t": 2.0, "loose": {"grape_1": "board_person", "kiwi_1": "board_person"}, "skewers": sk([]), "held": held},
            {"t": 3.0, "loose": {"kiwi_1": "board_person"}, "skewers": sk(["grape"]), "held": held},
            {"t": 4.0, "loose": {}, "skewers": sk(["grape", "kiwi"]), "held": held},
        ]  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            write_lines(Path(d) / "fr/seed-7/engine.jsonl", frames)
            write(Path(d) / "fr/seed-7/episode.json", {"sim_s": 5.0})
            c = contribution(Path(d) / "fr", adapter("fruit-skewer"))
            rec = adapter("fruit-skewer").contribution(Path(d) / "fr" / "seed-7")
        self.assertEqual((c["C_robot_units"], c["C_units"]), (0, 3))
        self.assertEqual((rec["skewers_picked"], rec["pieces_added"], rec["skewers_served"]), (1, 2, 0))
        self.assertEqual(rec["by_robot_staged"], 1)

    def test_fruit_robot_threads_a_piece(self):
        held = {"robot": ["skewer_robot_1"], "person": []}
        sk = lambda stack: {"skewer_robot_1": {"stack": stack, "where": "held_robot"}}  # noqa: E731
        frames = [
            {"t": 0.0, "loose": {"grape_1": "held_robot"}, "skewers": sk([]), "held": held},
            {"t": 1.0, "loose": {}, "skewers": sk(["grape"]), "held": held},
        ]  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            write_lines(Path(d) / "fr/seed-7/engine.jsonl", frames)
            write(Path(d) / "fr/seed-7/episode.json", {"sim_s": 2.0})
            c = contribution(Path(d) / "fr", adapter("fruit-skewer"))
        self.assertEqual((c["C_robot_units"], c["C_units"]), (2, 2))

    def test_fruit_pick_thread_and_serve(self):
        """A skewer counts as picked when it carries fruit at the end, as served when on the plate with fruit; each
        goes to whoever held it at that step. A bare skewer out of the holder counts nothing, and lifting a served
        skewer and putting it back unchanged moves no credit."""
        def frame(t, a, b, held_p=(), held_r=()):
            return {"t": t, "loose": {}, "held": {"person": list(held_p), "robot": list(held_r)},
                    "skewers": {"skewer_1": {"where": a[0], "stack": a[1]}, "skewer_2": {"where": b[0], "stack": b[1]},
                                "skewer_3": {"where": "holder_shared", "stack": []}}}  # fmt: skip
        frames = [
            frame(0.0, ("holder_shared", []), ("holder_shared", [])),
            frame(1.0, ("held_robot", []), ("holder_shared", []), held_r=["skewer_1"]),
            frame(2.0, ("held_robot", ["kiwi"]), ("held_person", []), held_p=["skewer_2"], held_r=["skewer_1"]),
            frame(3.0, ("held_person", ["kiwi"]), ("table", []), held_p=["skewer_1"]),
            frame(4.0, ("plate", ["kiwi"]), ("table", [])),
            frame(5.0, ("held_robot", ["kiwi"]), ("held_robot", []), held_r=["skewer_1", "skewer_2"]),
            frame(6.0, ("plate", ["kiwi"]), ("held_robot", []), held_r=["skewer_2"]),
        ]  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            write_lines(Path(d) / "fr/seed-7/engine.jsonl", frames)
            write(Path(d) / "fr/seed-7/episode.json", {"sim_s": 5.0})
            c = contribution(Path(d) / "fr", adapter("fruit-skewer"))
            rec = adapter("fruit-skewer").contribution(Path(d) / "fr" / "seed-7")
        self.assertEqual((c["C_robot_units"], c["C_units"]), (2, 3))
        self.assertEqual((rec["by_robot_picks"], rec["by_robot_threads"], rec["by_robot_serves"]), (1, 1, 0))

    def test_smores_layer_after_a_robot_release(self):
        f, t = False, True
        ep = {"sim_s": 40.0, "goal_progress": [{"t": 0.0, "slots": {"1": [f, f, f, f]}},
                                               {"t": 10.0, "slots": {"1": [t, f, f, f]}},
                                               {"t": 30.0, "slots": {"1": [t, t, f, f]}}],
              "atomic_results": [{"task": "PlaceChocolate", "item": "s1", "ok": True, "t_start": 28.0, "t_end": 31.0}]}  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            write(Path(d) / "sm/seed-0/episode.json", ep)
            write_lines(Path(d) / "sm/seed-0/actor-diagnostics.jsonl",
                        [{"t": 8.0, "robot_holding": ["cracker_1"]}, {"t": 9.0, "robot_holding": []}])  # fmt: skip
            c = contribution(Path(d) / "sm", adapter("smores"))
        self.assertEqual((c["C_robot_units"], c["C_units"]), (1, 2))

    def test_cleanup_facts_and_missing_records(self):
        with tempfile.TemporaryDirectory() as d:
            write(Path(d) / "cl/seed-401/episode.json", {"M3_time": {"sim_s": 300.0}})
            self.assertIsNone(contribution(Path(d) / "cl", adapter("cleanup"))["C"])
            write(Path(d) / "cl/seed-401/score.json", {"details": {"by_actor": {"final": {"robot": 2, "person": 6}}}})
            self.assertIsNone(contribution(Path(d) / "cl", adapter("cleanup"))["C"])
            write_lines(Path(d) / "cl/seed-401/facts.jsonl", [{"t": 0.0, "add": ["start"]}])
            c = contribution(Path(d) / "cl", adapter("cleanup"))
        self.assertAlmostEqual(c["C"], 0.25)

    def test_cleanup_sweeping_by_who_held_the_brush(self):
        """Paper Sec. 3.4: a swept zone goes to the partner holding the shared brush when its crumbs entered a
        dustpan, split by the share of crumbs if both swept it."""
        facts = [
            {"t": 1.0, "add": ["held hand_brush person"]},
            {"t": 5.0, "add": ["collected crumb_9"]},
            {"t": 6.0, "del": ["held hand_brush person"], "add": ["held hand_brush robot"]},
            {"t": 9.0, "add": ["collected crumb_13", "swept far_left"]},
            {"t": 12.0, "add": ["collected crumb_14", "swept near_left"]},
            {"t": 13.0, "del": ["held hand_brush robot"]},
            {"t": 15.0, "add": ["collected crumb_20"]},
            {"t": 20.0, "add": ["held hand_brush person"]},
            {"t": 22.0, "add": ["collected crumb_21", "swept far_right"]},
        ]  # fmt: skip
        groups = {"T3_sweeping": {"total": 3, "person": 3}}
        score = {"details": {"by_actor": {"final": {"robot": 1, "person": 9}, "groups": groups}}}
        with tempfile.TemporaryDirectory() as d:
            write(Path(d) / "cl/seed-401/episode.json", {"M3_time": {"sim_s": 300.0}})
            write(Path(d) / "cl/seed-401/score.json", score)
            write_lines(Path(d) / "cl/seed-401/facts.jsonl", facts)
            c = contribution(Path(d) / "cl", adapter("cleanup"))
            self.assertEqual((c["C_robot_units"], c["C_units"]), (1 + 0.5 + 1 + 0.5, 10))
            self.assertAlmostEqual(c["C"], 0.3)
            write_lines(Path(d) / "cl/seed-401/facts.jsonl", facts + [{"t": 30.0, "add": ["collected crumb_14"]}])
            c = contribution(Path(d) / "cl", adapter("cleanup"))
            self.assertEqual(c["C_robot_units"], 1 + 0.5 + 0 + 0.5)
            write(Path(d) / "cl/seed-401/score.json", {"details": {"by_actor": {"final": {"robot": 1, "person": 9},
                                                                                "groups": {"T3_sweeping": {"person": 2}}}}})  # fmt: skip
            self.assertIsNone(contribution(Path(d) / "cl", adapter("cleanup"))["C"])



def smores_strict(folder, gp, diag, binding, atom=()):
    """A S'mores episode with one slot '1' whose top layer is disabled (no top cracker), as the final goal; ``diag``:
    [(t, robot_holding, human_holding)]. Returns the adapter's contribution record."""
    f, t = False, True
    flags = {"F": f, "T": t}
    ep = {"sim_s": 60.0, "goal_progress": [{"t": tt, "slots": {"1": [flags[c] for c in v]}} for tt, v in gp],
          "native_goal": {"slots": {"1": {"observed_binding": binding, "evidence": {"top": {"disabled": True}}}}},
          "atomic_results": list(atom)}  # fmt: skip
    write(folder / "seed-0/episode.json", ep)
    write_lines(folder / "seed-0/actor-diagnostics.jsonl",
                [{"t": tt, "robot_holding": r, "human_holding": h} for tt, r, h in diag])  # fmt: skip
    return adapter("smores").contribution(folder / "seed-0")


class SmoresStrictCreditTest(unittest.TestCase):
    """The paper's strict S'mores rule: the item bound to the layer, the robot its last
    holder, its release within [flip - 3 s, flip + 0.5 s], no re-touch, no human step of that layer running."""

    OWN = {"bottom": "robot_cracker_bottom_01", "chocolate": "chocolate_01", "skewer": "R01", "top": None}

    def test_robot_places_its_own_items(self):
        diag = [(0, [], []), (5, ["robot_cracker_bottom_01"], []), (9, [], []), (20, [], ["chocolate_01"]),
                (24, [], []), (30, ["robot_skewer_01", "robot_marshmallow_01"], []), (40, [], [])]  # fmt: skip
        gp = [(0, "FFFF"), (10, "TFFF"), (25, "TTFF"), (41, "TTTT")]
        with tempfile.TemporaryDirectory() as d:
            c = smores_strict(Path(d), gp, diag, self.OWN)
        self.assertEqual((c["by_robot"], c["final_layers"], c["by_robot_late"]), (2, 3, 0))

    def test_retouch_and_other_items_near_the_flip_are_not_credit(self):
        bind = {"bottom": "cracker_bottom_02", "chocolate": "chocolate_01", "skewer": "01", "top": None}
        diag = [(0, [], []), (2, [], ["cracker_bottom_02"]), (6, [], []),
                (20, ["cracker_bottom_02", "robot_chocolate_01"], []), (22, [], [])]  # fmt: skip
        gp = [(0, "FFFF"), (7, "TFFF"), (21, "FFFF"), (23, "TFFF")]
        with tempfile.TemporaryDirectory() as d:
            c = smores_strict(Path(d), gp, diag, bind)
        self.assertEqual((c["by_robot"], c["final_layers"]), (0, 1))

    def test_late_flip_is_information_only(self):
        diag = [(0, [], []), (5, ["robot_cracker_bottom_01"], []), (9, [], [])]
        with tempfile.TemporaryDirectory() as d:
            c = smores_strict(Path(d), [(0, "FFFF"), (15, "TFFF")], diag, self.OWN)
        self.assertEqual((c["by_robot"], c["final_layers"], c["by_robot_late"]), (0, 1, 1))

    def test_he_held_it_after_the_robot(self):
        diag = [(0, [], []), (5, ["robot_cracker_bottom_01"], []), (9, [], []), (12, [], ["robot_cracker_bottom_01"]),
                (14, [], [])]  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            c = smores_strict(Path(d), [(0, "FFFF"), (14.5, "TFFF")], diag, self.OWN)
        self.assertEqual((c["by_robot"], c["final_layers"]), (0, 1))

    def test_his_step_of_that_layer_running_at_the_flip(self):
        diag = [(0, [], []), (5, ["robot_cracker_bottom_01"], []), (9, [], [])]
        busy = [{"task": "PlaceBottomCracker", "item": "s1", "ok": True, "t_start": 8.0, "t_end": 10.5}]
        with tempfile.TemporaryDirectory() as d:
            c = smores_strict(Path(d), [(0, "FFFF"), (10, "TFFF")], diag, self.OWN, busy)
            self.assertEqual(c["by_robot"], 0)
            c = smores_strict(Path(d), [(0, "FFFF"), (10, "TFFF")], diag, self.OWN)
            self.assertEqual(c["by_robot"], 1)


class SmoresSkewerStepsTest(unittest.TestCase):
    """Skewer steps count for skewers in use at the end: take, rack and unrack, each to who held the skewer then."""

    def run_rods(self, rods, heat, diag, n_slots=1, between=()):
        f = False
        slots = {str(k + 1): [f, f, f, f] for k in range(n_slots)}
        mid = [{"t": t, "slots": slots, "rods": {r: [p] for r, p in ph.items()}} for t, ph in between]
        ep = {"sim_s": 90.0, "goal_progress": [{"t": 0.0, "slots": slots, "rods": {r: ["supply"] for r in rods}}, *mid,
                                               {"t": 80.0, "slots": slots, "rods": {r: [p] for r, p in rods.items()}}],
              "heat_report": {"items": {r: {"intervals": [{"entry_t": a, "exit_t": b, "admitted": True}
                                                           for a, b in v]} for r, v in heat.items()}},
              "atomic_results": []}  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            write(Path(d) / "seed-0/episode.json", ep)
            write_lines(Path(d) / "seed-0/actor-diagnostics.jsonl",
                        [{"t": tt, "robot_holding": r, "human_holding": h} for tt, r, h in diag])  # fmt: skip
            return adapter("smores").contribution(Path(d) / "seed-0")

    def test_person_racks_robot_takes_it_off(self):
        diag = [(0, [], []), (5, [], ["human_skewer_01"]), (12, [], []), (58, ["human_skewer_01"], []), (66, [], [])]
        c = self.run_rods({"01": "held_removed", "R01": "supply"}, {"01": [(10.0, 60.0)]}, diag)
        self.assertEqual([(x["step"], x["by"]) for x in c["steps"]],
                         [("take", "person"), ("rack", "person"), ("unrack", "robot")])  # fmt: skip
        self.assertEqual((c["subtasks_done"], c["by_robot"], c["final_layers"]), (3, 1, 0))

    def test_take_goes_to_who_picked_it_up_for_the_rack(self):
        """The robot lifts its skewer and drops it; the person picks it up later and racks it: the take is his."""
        diag = [(0, [], []), (5, ["robot_skewer_01"], []), (6, [], []), (20, [], ["robot_skewer_01"]), (27, [], [])]
        between = [(5.0, {"R01": "held_loaded"}), (6.0, {"R01": "displaced"}), (20.0, {"R01": "held_loaded"})]
        c = self.run_rods({"R01": "on_rack"}, {"R01": [(25.0, None)]}, diag, between=between)
        self.assertEqual([(x["step"], x["by"]) for x in c["steps"]], [("take", "person"), ("rack", "person")])

    def test_skewers_not_heated_out_of_use_or_beyond_the_slots_do_not_count(self):
        diag = [(0, [], []), (5, ["robot_skewer_01"], ["human_skewer_01"]), (12, ["robot_skewer_01"], []),
                (20, [], ["human_skewer_02"]), (25, [], [])]  # fmt: skip
        rods = {"01": "on_rack", "02": "held_loaded", "03": "held_removed", "R01": "displaced"}
        heat = {"01": [(10.0, None)], "03": [(21.0, 24.0)]}
        c = self.run_rods(rods, heat, diag)
        self.assertEqual([(x["rod"], x["step"]) for x in c["steps"]], [("03", "take"), ("03", "rack"), ("03", "unrack")])
        c = self.run_rods(rods, heat, diag, n_slots=3)
        self.assertEqual([(x["rod"], x["step"], x["by"]) for x in c["steps"]],
                         [("03", "take", None), ("03", "rack", None), ("03", "unrack", None),
                          ("01", "take", "person"), ("01", "rack", "person")])  # fmt: skip


class ResponseTest(unittest.TestCase):
    def test_failed_agent_call_counts(self):
        rows = [{"kind": "decision", "k": 0, "latency_s": 3.0, "meta": {"model": "m", "tokens": {"input": 9}}},
                {"kind": "decision", "k": 1, "latency_s": 9.0, "args": None, "meta": {"error": "HTTP 403"}}]  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            write_lines(Path(d) / "a/seed-0/robot/model_policy/l/trace.jsonl", rows)
            r = response(Path(d) / "a")
        self.assertEqual((r["R"], r["R_decisions"]), (6.0, 2))

    def test_agent_median(self):
        with tempfile.TemporaryDirectory() as d:
            r = response(canape_run(Path(d)))
        self.assertEqual((r["R"], r["R_decisions"]), (4.0, 3))

    def test_scripted_plan_is_not_an_agent(self):
        rows = [{"kind": "decision", "k": 0, "latency_s": 0.0, "meta": {"tokens": {"input": 0, "output": 0}},
                 "args": {"tool": "instruct_vla", "instruct_vla": {"note": "State Engine step 0: PlaceCracker"}}},
                {"kind": "decision", "k": 1, "latency_s": 0.005, "meta": {"tokens": {"input": 0, "output": 0}},
                 "args": {"tool": "instruct_vla", "instruct_vla": {"text": None, "note": "plan finished"}}},
                {"kind": "vla_call", "k": 0, "latency_s": 0.16}, {"kind": "vla_call", "k": 1, "latency_s": 0.16}]  # fmt: skip
        with tempfile.TemporaryDirectory() as d:
            write_lines(Path(d) / "v/seed-0/robot/model_policy/l/trace.jsonl", rows)
            r = response(Path(d) / "v")
        self.assertEqual((r["R"], r["R_agent"], r["R_vla_calls"]), (0.16, None, 2))


class RecordsAndCliTest(unittest.TestCase):
    def test_discovery(self):
        with tempfile.TemporaryDirectory() as d:
            run = canape_run(Path(d))
            self.assertEqual(Path(episode_dir(run)), run / "seed-0/episode/run-1")
            self.assertEqual((task_of(run), seed_of(run)), ("canape", 0))
            bare = Path(d) / "final-fruit-skewer-latency-free-comm-on-astra-r1-7"
            write(bare / "seed-8/episode.json", {"sim_s": 1.0})
            self.assertEqual((task_of(bare), seed_of(bare)), ("fruit-skewer", 8))

    def test_pick_refs_own_seed(self):
        refs = [dict(task="canape", seed=s, condition=c, folder=f"{c}{s}", sim_s=100 + s) for s in (0, 1)
                for c in ("solo", "pair")]  # fmt: skip
        self.assertEqual(pick_refs(refs, "canape", 1), (["solo1"], ["pair1"], [1]))
        with self.assertRaises(LookupError):
            pick_refs(refs, "canape", 2)

    def test_zero_work_episode_is_scored_with_c_undefined(self):
        """Nobody completed a unit: C = 0/0 is undefined (as in the paper), a valid result, so the run stays
        "scored" and the CLI exits 0; a missing C record is still an error."""
        with tempfile.TemporaryDirectory() as d:
            run = canape_run(Path(d))
            ep = run / "seed-0/episode/run-1"
            write(Path(d) / "h/seed-0/episode/run-9/episode.json", {"sim_s": 100.0})
            (Path(d) / "refs.tsv").write_text(f"canape\t0\tsolo\t{Path(d) / 'h'}\t\n")
            args = [str(run), "--refs", str(Path(d) / "refs.tsv"), "--metrics", "W,C,R", "--out", str(Path(d) / "o.json")]
            m = json.loads((ep / "metrics.json").read_text())
            m["runs"][0].update(layers_counted=0, layer_provenance={})
            write(ep / "metrics.json", m)
            rc = cli.main(args)
            row = json.loads((Path(d) / "o.json").read_text())["runs"][0]
            self.assertEqual((rc, row["status"], row["C"], row["C_units"], row["error"]), (0, "scored", None, 0, None))
            m["runs"][0].pop("layers_counted")
            write(ep / "metrics.json", m)
            rc = cli.main(args)
            row = json.loads((Path(d) / "o.json").read_text())["runs"][0]
            self.assertEqual((rc, row["status"]), (1, "partial"))

    def test_cli_w_c_r_without_the_scorers(self):
        with tempfile.TemporaryDirectory() as d:
            run = canape_run(Path(d))
            write(Path(d) / "h/seed-0/episode/run-9/episode.json", {"sim_s": 100.0})
            (Path(d) / "refs.tsv").write_text(f"canape\t0\tsolo\t{Path(d) / 'h'}\t\n")
            out = Path(d) / "out.json"
            rc = cli.main([str(run), "--refs", str(Path(d) / "refs.tsv"), "--metrics", "W,C,R", "--out", str(out),
                           "--tsv", str(Path(d) / "out.tsv")])  # fmt: skip
            row = json.loads(out.read_text())["runs"][0]
            head = (Path(d) / "out.tsv").read_text().splitlines()[0].split("\t")
        self.assertEqual(rc, 0)
        self.assertEqual((row["task"], row["seed"], row["status"]), ("canape", 0, "scored"))
        self.assertAlmostEqual(row["W"], 0.22)
        self.assertAlmostEqual(row["C"], 1 / 3)
        self.assertEqual(row["R"], 4.0)
        self.assertEqual(head[:8], ["run", "task", "seed", "status", "S", "B", "W", "W_blocked"])


if __name__ == "__main__":
    unittest.main()
