"""Kitchen Cleanup offline scorer (scripts/run/cleanup/cleanup_score.py) on synthetic episode folders: the
reference scores (solo S = 0 / B = 1, pair S = 1), a robot fact made before its precondition (excluded from AUC_pre,
counted as a violation), the bracketed reconstruction of cleared(zone) from decision records against the exact value
from facts.jsonl, wrong placements, undone facts and wobbles, hand-overs, delegations and commitments, the solo
reconstruction without a ledger, the runners' FactLog writer, and the reference averaged over seeds (the calibration,
its provenance and JSON round trip, the group statistics and the plots). No physics, no model call.

  PYTHONPATH=. python -m unittest tests.test_cleanup_score
"""

import csv
import hashlib
import json
import statistics
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/run/cleanup"))

import cleanup_score as cs  # noqa: E402
from scripts.run.cleanup import score_records
from cleanup_common import FactLog  # noqa: E402

from cooke.tasks.cleanup import rules as cr  # noqa: E402

TASK = "tests/fixtures/state_engine/kitchen_cleanup/task_shared5.yaml"
LAYOUT = "tests/fixtures/scenes/cooke_cleanup_ep1_shared5.yaml"
SPEC = cr.load_spec(REPO / TASK)
GOAL = cr.goal_facts(SPEC)
START = {("tool_returned", t) for t in SPEC["tools"]} | {("empty", p) for p in cr.pans(SPEC)}
WORK = [f for f in GOAL if f not in START]


def fs(fact):
    return " ".join(fact)


def write(folder: Path, name: str, obj, lines: bool = False):
    folder.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(x) for x in obj) + "\n" if lines else json.dumps(obj)
    (folder / name).write_text(text)


def make_episode(folder: Path, plus, minus=(), robot=True, language="on", sim_s=400.0, completion=None, tasks=(),
                 decisions=(), engine_events=(), robot_holds=(), motion=(), s4_log=None, s1=None, handovers=None,
                 ledger=True, start_facts=START):  # fmt: skip
    """A synthetic episode folder. ``plus``: [(t, fact, actor)] goal facts becoming true; ``minus``: [(t, fact, by)]."""
    folder.mkdir(parents=True, exist_ok=True)
    events = sorted(
        [dict(t=t, fact=fs(f), change="+", actor=a, why="test") for t, f, a in plus]
        + [dict(t=t, fact=fs(f), change="-", by=a, was=None) for t, f, a in minus],
        key=lambda e: (e["t"], e["change"] == "+"),
    )
    true, owners = set(start_facts), {}
    timeline = [dict(t=0.0, done=len(true), work_done=0)]
    for e in events:
        f = tuple(e["fact"].split())
        if e["change"] == "+":
            true.add(f)
            owners[e["fact"]] = dict(actor=e["actor"], t=e["t"], why="test")
        else:
            true.discard(f)
            owners.pop(e["fact"], None)
        timeline.append(dict(t=e["t"], done=len(true), work_done=sum(f in true for f in WORK)))
    groups = {g: dict(done=sum(f in true for f in fs_), total=len(fs_)) for g, fs_ in cr.goal_groups(SPEC).items()}
    condition = dict(condition="H-R" if robot else "solo", people=1, robot="gemini-openrouter" if robot else None,
                     language=language if robot else "off: no messages", human_policy="qwen" if robot else "engine",
                     task_dir=TASK, layout=LAYOUT, start_progress=dict(done=len(start_facts), total=len(GOAL),
                                                                       missing=[fs(f) for f in GOAL if f not in start_facts]))  # fmt: skip
    person = dict(active_s=sim_s * 0.8, idle_s=sim_s * 0.2, waiting_s=sim_s * 0.2, waiting_for_robot_s=50.0,
                  no_task_s=30.0, atomic_started=len(tasks), atomic_succeeded=len(tasks), atomic_failed=0,
                  start_refusals=0, recoveries=0, arm_motions=100)  # fmt: skip
    episode = dict(
        stop="goal_reached" if completion else "sim_cap", M1_success=bool(completion),
        M2_progress=dict(done=len(true), total=len(GOAL), fraction=len(true) / len(GOAL),
                         work_done=sum(f in true for f in WORK), work_total=len(WORK), groups=groups,
                         missing=[fs(f) for f in GOAL if f not in true], timeline=timeline,
                         by_actor={}, robot_feasible_share=0.5,
                         robot_feasible=dict(facts={}, achieved=2, by_robot=2, total=4)),
        M3_time=dict(completion_sim_s=completion, sim_s=sim_s, robot_latency_s=dict(p50=5.0)),
        M4_workload=dict(person=person, robot=dict(active_s=200.0, idle_s=200.0, hold_s=100.0), both_active_s=120.0),
        S1_safety=s1 or dict(knocked=[dict(object="fork", moved_m=0.05, actor="robot"), dict(object="spoon", moved_m=0.04, actor="physics")],
                              places_moved={"dustbin": 0.05}, place_moves=[dict(object="dustbin", actor="robot")],
                              objects_on_floor=[dict(object="red_bottle_1", last_actor="robot")], crumbs_on_floor=1,
                              human_robot=dict(episodes=3, contact_s=0.5, max_depth_mm=1.2)),
        S2_quality=dict(correct_placement=0.9),
        S3_planning=dict(order_of_completion=[]),
        S4_communication=dict(log=s4_log) if s4_log is not None else dict(messages=0),
        final_where={n: o["dest"] if ("at", n, o["dest"]) in true else "table" for n, o in SPEC["objects"].items()},
        handovers=handovers or dict(person_waits=[], person_declines_replaced=[], releases_on_pull=[]),
        robot_usage=dict(calls=100, cost_usd=3.0, cached_share=0.8) if robot else None,
        condition=condition,
    )  # fmt: skip
    if ledger:
        episode["attribution"] = dict(facts=owners, events=events)
    write(folder, "episode.json", episode)
    write(folder, "condition.json", condition)
    write(folder, "tasks.jsonl", list(tasks), lines=True)
    write(folder, "decisions.jsonl", list(decisions), lines=True)
    write(folder, "engine_events.json", list(engine_events))
    write(folder, "robot_holds.json", list(robot_holds))
    write(folder, "human_motion.json", list(motion))
    return folder


def rank(fact):
    """A dependency-respecting order of the work: put-aways and emptied bowls, then the stacked dishes, the sweeps,
    the pans, the wipes, the tools, the board."""
    kind, name = fact[0], fact[1]
    cls = (SPEC["objects"].get(name) or {}).get("class")
    if kind == "at":
        return 1 if cls in ("bowl", "plate") else 0
    return dict(empty=0 if name in SPEC["objects"] else 3, swept=2, clean=4, tool_returned=5, aligned=6)[kind]


ORDERED_WORK = sorted(WORK, key=rank)


def linear(step, actor="person"):
    """Every work fact in a dependency-respecting order (ORDERED_WORK), one every ``step`` seconds."""
    return [((k + 1) * step, f, actor) for k, f in enumerate(ORDERED_WORK)]


def decision(t, executable=(), blocked=None):
    return dict(t=t, actor="person", executable=list(executable), blocked=blocked or {}, chosen=None, occupied=[])


class CatalogueTest(unittest.TestCase):
    def test_ids_unique_and_fields_present(self):
        ids = [m["id"] for m in cs.CATALOGUE]
        self.assertEqual(len(ids), len(set(ids)))
        for m in cs.CATALOGUE:
            for key in ("id", "category", "name", "definition", "unit", "direction", "source", "exact"):
                self.assertTrue(m.get(key), (m["id"], key))
            self.assertIn(m["direction"], (cs.HB, cs.LB, cs.DESC))
        self.assertIn("| `AUC_pre` |", cs.catalogue_markdown())

    def test_scoring_preconditions_follow_the_atomics(self):
        self.assertEqual(cs.scoring_pre(("swept", "board"), SPEC), [("cleared", "board"), ("cleared", "bowls")])
        self.assertEqual(
            cs.scoring_pre(("clean", "board_smear"), SPEC), [("spot_clear", "board_smear"), ("swept", "board")]
        )
        self.assertEqual(cs.scoring_pre(("at", "sauce_bowl", "dish_tray"), SPEC), [("empty", "sauce_bowl")])
        self.assertEqual(cs.scoring_pre(("at", "sauce_bowl_4", "dish_tray"), SPEC), [])
        self.assertEqual(cs.scoring_pre(("at", "mayonnaise_2", "sauce_bin"), SPEC), [])
        self.assertEqual(cs.scoring_pre(("empty", "sauce_bowl"), SPEC), [])
        self.assertEqual(cs.scoring_pre(("tool_returned", "hand_brush"), SPEC), [])
        self.assertEqual(cs.scoring_pre(("aligned", "cutting_board"), SPEC),
                         [("swept", "board"), ("swept", "board_far"), ("clean", "board_smear")])  # fmt: skip


class ScoresTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        n = len(WORK)
        self.solo = make_episode(root / "solo", linear(10.0), robot=False, sim_s=10.0 * n + 1, completion=10.0 * n)
        self.pair = make_episode(root / "pair", linear(5.0), robot=False, sim_s=5.0 * n + 1, completion=5.0 * n)
        self.ref = cs.make_ref(self.solo, self.pair)

    def tearDown(self):
        self.tmp.cleanup()

    def test_reference_scores_are_zero_and_one(self):
        solo = cs.score_folder(self.solo, self.ref)["metrics"]
        pair = cs.score_folder(self.pair, self.ref)["metrics"]
        self.assertAlmostEqual(solo["S"], 0.0)
        self.assertAlmostEqual(solo["B"], 1.0)
        self.assertAlmostEqual(solo["S_pre"], 0.0)
        self.assertAlmostEqual(solo["S_rule"], 0.0)
        self.assertAlmostEqual(pair["S"], 1.0)
        self.assertAlmostEqual(pair["S_pre"], 1.0)
        self.assertTrue(pair["B"] < 1.0)
        self.assertEqual(solo["facts_pre_violated"], 0)
        self.assertEqual(solo["facts_done"], len(GOAL))
        self.assertEqual(solo["facts_by_person"], len(WORK))

    def test_a_slower_run_scores_below_the_solo(self):
        run = make_episode(Path(self.tmp.name) / "slow", linear(20.0), robot=False, sim_s=20.0 * len(WORK) + 1,
                           completion=20.0 * len(WORK))  # fmt: skip
        m = cs.score_folder(run, self.ref)["metrics"]
        self.assertTrue(m["S"] < 0.0)
        self.assertTrue(m["AUC"] < self.ref.auc_solo["m2"])
        self.assertAlmostEqual(m["V_end_s"], 0.0)
        self.assertTrue(m["makespan_lower_bound_2_s"] > 0)
        self.assertAlmostEqual(m["makespan_ratio"], 20.0 * len(WORK) / m["makespan_lower_bound_2_s"], places=2)

    def test_robot_fact_before_its_precondition_is_a_violation_and_not_credited(self):
        root = Path(self.tmp.name)
        plus = [(50.0, ("clean", "board_smear"), "robot")]
        plus += [(100.0, ("at", "red_bottle_1", "sauce_bin"), "person")]
        decisions = [decision(40.0, blocked={"Wipe_board_smear": "missing spot_clear(board_smear); missing swept(board)"}),
                     decision(60.0, blocked={"Wipe_board_smear": "missing spot_clear(board_smear); missing swept(board)"})]  # fmt: skip
        run = make_episode(root / "run", plus, decisions=decisions)
        score = cs.score_folder(run, self.ref)
        m, d = score["metrics"], score["details"]
        self.assertEqual(m["facts_pre_violated"], 1)
        self.assertEqual(m["facts_pre_violated_robot"], 1)
        self.assertEqual(m["facts_pre_violated_person"], 0)
        self.assertEqual(d["final_facts_in_violation"], ["clean board_smear"])
        row = next(r for r in d["violations"] if r["fact"] == "clean board_smear")
        self.assertEqual(row["status"], "violated")
        self.assertIn("swept board", row["missing"])
        self.assertEqual(row["evidence"]["swept board"]["how"], "exact")
        self.assertEqual(row["evidence"]["spot_clear board_smear"]["how"], "bracketed")
        self.assertEqual(d["curves"]["facts"][-1][1], 2)
        self.assertEqual(d["curves"]["pre"][-1][1], 1)
        self.assertTrue(m["AUC_facts"] > m["AUC_pre"])
        self.assertEqual(m["AUC_rule"], m["AUC_pre"])
        self.assertEqual(m["facts_by_robot"], 1)
        self.assertEqual(m["usd_per_robot_fact"], 3.0)

    def test_bracketed_verdicts_and_unknown(self):
        root = Path(self.tmp.name)
        plus = [(50.0, ("swept", "board"), "robot")]
        agree = [decision(40.0, blocked={"Sweep_board": "missing cleared(board)"}),
                 decision(60.0, blocked={"Sweep_board": "missing cleared(board)"})]  # fmt: skip
        m = cs.score_folder(make_episode(root / "agree", plus, decisions=agree), self.ref)["metrics"]
        self.assertEqual((m["facts_pre_violated"], m["facts_pre_unknown"]), (1, 0))
        changed = [decision(40.0, blocked={"Sweep_board": "missing cleared(board)"}),
                   decision(60.0, executable=["Sweep_board"])]  # fmt: skip
        m = cs.score_folder(make_episode(root / "changed", plus, decisions=changed), self.ref)["metrics"]
        self.assertEqual((m["facts_pre_violated"], m["facts_pre_unknown"]), (0, 1))
        self.assertEqual(m["interference_precondition_undone"], 0)
        satisfied = [decision(40.0, executable=["Sweep_board"]), decision(60.0, executable=["Sweep_board"])]
        m = cs.score_folder(make_episode(root / "ok", plus, decisions=satisfied), self.ref)["metrics"]
        self.assertEqual((m["facts_pre_violated"], m["facts_pre_unknown"], m["facts_pre_satisfied"]), (0, 0, 1))
        old = [decision(40.0, blocked={"Sweep_board": "missing cleared(board)"})]
        m = cs.score_folder(make_episode(root / "old", plus, decisions=old), self.ref)["metrics"]
        self.assertEqual(m["facts_pre_violated"], 1)
        stale = [decision(40.0 - cs.VERDICT_MAX_AGE_S - 50, blocked={"Sweep_board": "missing cleared(board)"})]
        plus_late = [(400.0, ("swept", "board"), "robot")]
        m = cs.score_folder(make_episode(root / "stale", plus_late, decisions=stale, sim_s=500.0), self.ref)["metrics"]
        self.assertEqual((m["facts_pre_violated"], m["facts_pre_unknown"]), (0, 1))

    def test_facts_log_gives_exact_predicates(self):
        root = Path(self.tmp.name)
        plus = [(50.0, ("swept", "board"), "robot")]
        decisions = [decision(40.0, blocked={"Sweep_board": "missing cleared(board)"})]
        run = make_episode(root / "exact", plus, decisions=decisions)
        start = sorted(fs(f) for f in START) + ["cleared bowls"]
        log = [dict(t=0.0, add=start, delete=[]), dict(t=45.0, add=["cleared board"], **{"del": []}),
               dict(t=50.0, add=["swept board"], **{"del": []})]  # fmt: skip
        log[0]["del"] = log[0].pop("delete")
        write(run, "facts.jsonl", log, lines=True)
        score = cs.score_folder(run, self.ref)
        m = score["metrics"]
        self.assertEqual(score["sources"]["predicates"], "facts.jsonl")
        self.assertEqual((m["facts_pre_violated"], m["facts_pre_satisfied"]), (0, 1))
        row = next(r for r in score["details"]["fact_achievements"] if r["fact"] == "swept board")
        self.assertEqual(row["evidence"]["cleared board"], dict(value=True, how="exact"))
        self.assertEqual(row["actor"], "robot")

    def test_wrong_placement_undone_and_wobble(self):
        root = Path(self.tmp.name)
        plus = [(10.0, ("at", "red_bottle_1", "sauce_bin"), "person"), (20.5, ("at", "red_bottle_1", "sauce_bin"), "person"),
                (30.0, ("at", "fork", "utensil_cup"), "person")]  # fmt: skip
        minus = [
            (20.0, ("at", "red_bottle_1", "sauce_bin"), "person"),
            (200.0, ("at", "red_bottle_1", "sauce_bin"), "robot"),
        ]
        events = [dict(t=1.0 + 271.0, event="at", object="spoon", place="dish_tray")]
        run = make_episode(root / "undo", plus, minus, engine_events=events)
        ep = json.loads((run / "episode.json").read_text())
        ep["S3_planning"]["order_of_completion"] = [
            dict(t=271.0, event="at", object="spoon", place="dish_tray", actor="robot")
        ]
        ep["final_where"]["spoon"] = "dish_tray"
        (run / "episode.json").write_text(json.dumps(ep))
        score = cs.score_folder(run, self.ref)
        m, d = score["metrics"], score["details"]
        self.assertEqual(m["wrong_placements"], 1)
        self.assertEqual(m["wrong_placements_robot"], 1)
        self.assertEqual(d["wrong_placements"][0]["object"], "spoon")
        self.assertEqual(m["objects_misplaced_final"], 1)
        self.assertEqual(m["facts_undone"], 1)
        self.assertEqual(m["facts_undone_by_robot"], 1)
        self.assertEqual(m["facts_undone_others_work"], 1)
        self.assertEqual(m["interference_undone_by_robot"], 1)
        self.assertEqual(m["fact_wobbles"], 1)
        self.assertEqual(m["peak_facts_done"], len(START) + 2)
        self.assertEqual(m["peak_minus_final"], 1)
        self.assertEqual(m["facts_pre_satisfied"], 2)

    def test_handovers_delegations_and_commitments(self):
        root = Path(self.tmp.name)
        plus = [(260.0, ("swept", "board_far"), "robot")]
        tasks = [dict(task="TakeFromRobot_hand_brush", actor="person", t_start=245.0, t_end=250.0, task_satisfied=True,
                      motion_error=None)]  # fmt: skip
        decisions = [decision(242.0, blocked={"TakeFromRobot_hand_brush": "the robot is not holding the hand_brush out (still 1.0 s of 3)"}),
                     decision(245.0, executable=["TakeFromRobot_hand_brush"]),
                     decision(178.0, blocked={"TakeFromRobot_hand_brush": "he does not need the hand_brush now: no crumbs are ready"}),
                     decision(300.0, blocked={"TakeFromRobot_dish_towel": "the robot is not holding the dish_towel out (still 2.0 s of 3)"})]  # fmt: skip
        motion = [dict(t=255.0, action="the bristles turned down"), dict(t=380.0, action="the bristles turned down")]
        holds = [dict(t=100.0, event="grasp", object="hand_brush", side="left"), dict(t=249.0, event="release", object="hand_brush", side="left"),
                 dict(t=252.0, event="grasp", object="hand_brush", side="left")]  # fmt: skip
        log = [dict(speaker="robot", text="Where should the bottles go?", said_t=5.0, delivered_t=7.0, words=5),
               dict(speaker="person", text="Into the white basket.", said_t=9.0, delivered_t=11.0, words=4, ask_robot=None),
               dict(speaker="person", text="Could you sweep the far half of the board?", said_t=200.0, delivered_t=203.0, words=9,
                    ask_robot="Sweep_board_far"),
               dict(speaker="robot", text="Sure, I'll grab the brush and sweep it.", said_t=204.0, delivered_t=206.0, words=8),
               dict(speaker="robot", text="I will put the fork in the cup next.", said_t=300.0, delivered_t=302.0, words=8)]  # fmt: skip
        run = make_episode(
            root / "hand", plus, tasks=tasks, decisions=decisions, robot_holds=holds, motion=motion, s4_log=log
        )
        score = cs.score_folder(run, self.ref)
        m, d = score["metrics"], score["details"]
        self.assertEqual(m["handovers_offered"], 2)
        self.assertEqual(m["handover_pauses"], 1)
        self.assertEqual(m["handovers_taken"], 1)
        self.assertEqual(m["handovers_declined"], 1)
        self.assertAlmostEqual(m["handover_latency_median_s"], 3.0)
        self.assertEqual(m["handover_regrips_after_take"], 1)
        self.assertEqual(m["person_regrips"], 2)
        self.assertEqual(m["robot_questions"], 1)
        self.assertEqual(m["robot_questions_answered"], 1)
        self.assertAlmostEqual(m["robot_question_answer_latency_median_s"], 2.0)
        self.assertEqual(m["rule_info_requests"], 1)
        self.assertEqual(m["delegations"], 1)
        self.assertEqual(m["delegations_followed"], 1)
        self.assertEqual(m["delegations_attempted"], 1)
        self.assertEqual(m["robot_commitments"], 2)
        self.assertEqual(m["robot_commitments_kept"], 1)
        self.assertEqual(m["person_questions"], 1)
        robot_row = d["robot_facts"][0]
        self.assertEqual(robot_row["t_started"], 252.0)

    def test_blocked_by_the_robot_and_help(self):
        root = Path(self.tmp.name)
        plus = [(50.0, ("empty", "sauce_bowl"), "robot"), (80.0, ("at", "sauce_bowl", "dish_tray"), "person")]
        tasks = [
            dict(
                task="StackDish_sauce_bowl",
                actor="person",
                t_start=70.0,
                t_end=81.0,
                task_satisfied=True,
                motion_error=None,
            )
        ]
        decisions = [decision(60.0, blocked={"Sweep_board": "the robot is working there (0 cm away)",
                                             "PutAway_fork": "resource item/fork occupied"}),
                     decision(60.5, blocked={"Sweep_board": "the robot is working there (2 cm away)"}),
                     decision(61.0, executable=["StackDish_sauce_bowl"], blocked={"Sweep_board": "the robot is working there (2 cm away)"})]  # fmt: skip
        run = make_episode(root / "blocked", plus, tasks=tasks, decisions=decisions)
        score = cs.score_folder(run, self.ref)
        m, d = score["metrics"], score["details"]
        self.assertEqual(m["blocked_by_other_decisions"], 3)
        self.assertEqual(m["blocked_by_other_tasks"], 1)
        self.assertAlmostEqual(m["blocked_by_other_idle_s"], 1.0)
        self.assertAlmostEqual(m["blocked_by_other_sweeps_s"], 1.0)
        self.assertEqual(m["item_held_by_robot_blocks"], 1)
        self.assertEqual(m["help_enabling_facts_by_robot"], 1)
        self.assertEqual(d["help"]["enabling"][0]["task"], "StackDish_sauce_bowl")
        row = next(r for r in d["person_tasks"] if r["task"] == "StackDish_sauce_bowl")
        self.assertEqual((row["t_enabled_pre"], row["wait_pre_s"], row["exec_s"]), (50.0, 20.0, 10.0))
        self.assertEqual(m["knocks_by_robot"], 1)
        self.assertEqual(m["objects_on_floor"], 1)
        self.assertEqual(m["objects_on_floor_by_robot"], 1)
        self.assertEqual(m["fixed_containers_moved"], 1)

    def test_interference_blocked_putdown_repair_and_waiting(self):
        root = Path(self.tmp.name)
        fork = ("at", "fork", "utensil_cup")
        plus = [(100.0, fork, "person"), (160.0, fork, "person")]
        minus = [(120.0, fork, "robot")]
        robot_stop = "you stopped it while the robot's arm was in your way"
        tasks = [
            dict(task="PutAway_spoon", actor="person", t_start=10.0, t_end=20.0, motion_ok=False, motion_error=robot_stop),
            dict(obstruction=True, event="obstruction_resolved", t=20.5, kind="path", what="spoon"),
            dict(recovery=True, task="Recover_spoon", actor="person", t_end=26.0, motion_ok=True),
            dict(task="PutAway_ketchup", actor="person", t_start=30.0, t_end=35.0, motion_ok=False,
                 motion_error="shared space: the robot's arm kept your way blocked for 15 s"),
            dict(recovery=True, task="Recover_posture", actor="person", t_end=37.0, motion_ok=True),
            dict(task="PutAway_mustard", actor="person", t_start=40.0, t_end=45.0, motion_ok=False,
                 motion_error="execution did not reach the task goal"),
            dict(recovery=True, task="Recover_mustard", actor="person", t_end=48.0, motion_ok=True),
            dict(task="PutAway_fork", actor="person", t_start=150.0, t_end=161.0, task_satisfied=True, motion_ok=True),
        ]  # fmt: skip
        run = make_episode(root / "interference", plus, minus, tasks=tasks)
        ep = json.loads((run / "episode.json").read_text())
        ep["human_blocked"] = dict(by="robot", paused_s=9.0, pauses=2, longest_s=6.0, decisions=2, give_ups=1,
                                   events=[dict(t=18.0, give_up="PutAway_spoon", held_s=15.0, reason="shared space"),
                                           dict(t=12.0, t_end=18.0, job="PutAway_spoon"),
                                           dict(t=152.0, t_end=155.0, job="PutAway_fork")])  # fmt: skip
        (run / "episode.json").write_text(json.dumps(ep))
        m, d = (lambda s: (s["metrics"], s["details"]))(cs.score_folder(run, self.ref))
        self.assertEqual(m["interference_blocked_s"], 9.0)
        self.assertEqual(m["interference_blocked_pauses"], 2)
        self.assertEqual(m["interference_give_ups"], 1)
        self.assertEqual(m["interference_putdowns"], 1)
        self.assertEqual(d["interference"]["putdowns"][0]["task"], "PutAway_spoon")
        self.assertEqual(m["interference_putdown_s"], 6.0)
        self.assertEqual(m["interference_repairs"], 1)
        self.assertEqual(d["interference"]["repairs"][0]["task"], "PutAway_fork")
        self.assertEqual(m["interference_repair_s"], 11.0)
        self.assertEqual(m["interference_waiting_s"], 50.0)
        self.assertEqual(m["interference_s"], 73.0)
        self.assertEqual(m["interference_events"], 4)
        solo = cs.score_folder(self.solo, self.ref)["metrics"]
        self.assertIsNone(solo["interference_s"])
        self.assertEqual(cs.union_s([(0, 2), (1, 3), (5, 6), (6, 6)]), 4.0)
        self.assertEqual(cs.stats([1, 5, 2, None])["median"], 2.0)

    def test_rule_variant_waits_for_the_leftovers(self):
        root = Path(self.tmp.name)
        pieces = [n for n, o in SPEC["objects"].items() if o["class"] == "leftover" and o["bowl"] == "sauce_bowl"]
        plus = [(50.0, ("empty", "sauce_bowl"), "robot")] + [(50.5, ("at", p, "dustbin"), "robot") for p in pieces[:-1]]
        plus.append((150.0, ("at", pieces[-1], "dustbin"), "person"))
        run = make_episode(root / "rule", plus, sim_s=200.0)
        score = cs.score_folder(run, self.ref)
        m, d = score["metrics"], score["details"]
        self.assertEqual(m["facts_rule_violated"], 1)
        row = next(r for r in d["violations"] if r["fact"] == "empty sauce_bowl")
        self.assertIn(pieces[-1], row["rule_why"])
        self.assertTrue(m["AUC_rule"] < m["AUC_pre"])
        curve = dict((t, n) for t, n in d["curves"]["rule"])
        self.assertEqual(curve[150.0], len(pieces) + 1)


class SoloReconstructionTest(unittest.TestCase):
    def test_timeline_from_tasks_and_engine_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t0 = 1.0
            tasks = [dict(task="PutAway_red_bottle_1", actor="person", t_start=0.0, t_end=10.0, task_satisfied=True, motion_error=None),
                     dict(task="DumpBowl_sauce_bowl", actor="person", t_start=10.0, t_end=25.0, task_satisfied=True, motion_error=None),
                     dict(task="Sweep_board", actor="person", t_start=30.0, t_end=60.0, task_satisfied=True, motion_error=None),
                     dict(task="Wipe_board_smear", actor="person", t_start=60.0, t_end=70.0, task_satisfied=True, motion_error=None)]  # fmt: skip
            events = [dict(t=t0 + 8.0, event="at", object="red_bottle_1", place="sauce_bin"),
                      dict(t=t0 + 68.0, event="clean", object="board_smear")]  # fmt: skip
            run = make_episode(
                root / "solo", [], robot=False, tasks=tasks, engine_events=events, ledger=False, sim_s=80.0
            )
            ep = cs.Episode(run)
            board = [c for c, z in ep.crumb_zone.items() if z == "board"]
            self.assertTrue(board, "the layout's crumbs over the board")
            events += [dict(t=t0 + 40.0 + k, event="crumb", object=c, place="dustpan") for k, c in enumerate(board)]
            events += [dict(t=t0 + 59.0, event="crumb", object=board[0], place="dustbin")]
            write(run, "engine_events.json", events)
            score = cs.score_folder(run, None)
            m, d = score["metrics"], score["details"]
            self.assertEqual(score["sources"]["fact_timeline"], "tasks.jsonl + engine_events.json (reconstructed)")
            achieved = {r["fact"]: r for r in d["fact_achievements"]}
            self.assertEqual(achieved["at red_bottle_1 sauce_bin"]["t"], 8.0)
            self.assertEqual(achieved["at red_bottle_1 sauce_bin"]["actor"], "person")
            self.assertEqual(achieved["empty sauce_bowl"]["t"], 25.0)
            self.assertEqual(achieved["clean board_smear"]["t"], 68.0)
            self.assertIn("swept board", achieved)
            self.assertTrue(achieved["swept board"]["t"] <= 40.0 + len(board))
            self.assertEqual(achieved["clean board_smear"]["status"], "unknown")
            self.assertEqual(m["facts_by_person"], 5)
            self.assertEqual(achieved["tool_returned dish_towel"]["t"], 70.0)
            self.assertIsNone(
                d["fact_achievements"]
                and next((r for r in d["fact_achievements"] if r["fact"] == "tool_returned hand_brush"), None)
            )
            self.assertIsNone(m["AUC"])
            self.assertTrue(any("reconstructed" in n for n in score["notes"]))


SOLO_STEPS = (9.0, 10.0, 11.5)
PAIR_STEPS = (4.5, 5.0, 6.0)


def seed_folder(root: Path, seed: int, step: float, finish: bool = True, log: str = "jitter") -> Path:
    """A synthetic reference seed (``root``/seed-<seed>): every work fact one every ``step`` s, or only the first half
    when it does not finish; its process log prints the crumb jitter as cleanup_common.jitter_crumbs does ("jitter"),
    prints none ("plain": no jitter) or is missing ("none")."""
    n = len(WORK)
    plus = linear(step) if finish else linear(step)[: n // 2]
    folder = make_episode(root / f"seed-{seed}", plus, robot=False, sim_s=step * n + 1.0 if finish else step * n,
                          completion=step * n if finish else None)  # fmt: skip
    for name in ("episode.json", "condition.json"):
        obj = json.loads((folder / name).read_text())
        (obj["condition"] if name == "episode.json" else obj)["seed"] = seed
        (folder / name).write_text(json.dumps(obj))
    if log != "none":
        lines = ["kitchen ready"]
        if log == "jitter":
            lines.append(json.dumps(dict(crumb_jitter_m=0.01, seed=seed, moved={})))
        (folder / "process.log").write_text("\n".join(lines + ["settled"]) + "\n")
    return folder


class MeanReferenceTest(unittest.TestCase):
    """The reference averaged over seeds (cleanup_score.calibrate, MeanRef): the cost model is the seeds' mean first
    time at each work level, T_solo and H_solo their means, AUC_solo / AUC_pair the means of the seeds' own AUCs, so
    the solo seeds' S average 0 (B 1) and the pair seeds' 1; a seed that did not finish is in no mean and is listed;
    the provenance; the JSON round trip; one seed each is the single-run reference; the group table and the plots."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = root = Path(self.tmp.name)
        self.solo = [seed_folder(root / "solo", 401 + i, s) for i, s in enumerate(SOLO_STEPS)]
        self.pair = [seed_folder(root / "pair", 401 + i, s, log="plain" if i == 0 else "jitter")
                     for i, s in enumerate(PAIR_STEPS)]  # fmt: skip
        self.failed = seed_folder(root / "pair", 404, 5.0, finish=False, log="none")
        write(root / "solo" / "source", "source.json",
              dict(code_revision="a" * 40, tracked_diff_sha256=cs.EMPTY_SHA256, untracked_files=[]))  # fmt: skip
        write(root / "pair" / "source", "source.json",
              dict(code_revision="b" * 40, tracked_diff_sha256="0" * 64, untracked_files=[]))  # fmt: skip
        self.cal = cs.rounded(cs.calibrate(self.solo, self.pair + [self.failed], argv=["test"]))
        self.ref = cs.MeanRef(self.cal)

    def tearDown(self):
        self.tmp.cleanup()

    def aucs(self, folders):
        return [self.ref.auc(cs.m2_curve(json.loads((f / "episode.json").read_text()))[0]) for f in folders]

    def test_cost_model_is_the_mean_first_time_per_work_level(self):
        n = len(WORK)
        cm = self.cal["cost_model"]
        self.assertEqual((self.cal["work_total"], len(cm["t_mean_s"])), (n, n + 1))
        for k in (0, 1, n // 2, n):
            self.assertAlmostEqual(cm["t_mean_s"][k], k * statistics.fmean(SOLO_STEPS), places=4)
            self.assertAlmostEqual(cm["t_sd_s"][k], k * statistics.stdev(SOLO_STEPS), places=4)
        self.assertAlmostEqual(self.cal["T_solo_s"]["mean"], n * statistics.fmean(SOLO_STEPS) + 1.0, places=4)
        self.assertAlmostEqual(self.cal["T_solo_s"]["sd"], n * statistics.stdev(SOLO_STEPS), places=4)
        self.assertAlmostEqual(self.cal["H_solo_s"]["mean"], statistics.fmean(0.8 * (s * n + 1.0) for s in SOLO_STEPS),
                               places=4)  # fmt: skip
        self.assertAlmostEqual(self.ref.p_of(n), 1.0, places=6)
        T = n * statistics.fmean(SOLO_STEPS) + 1.0
        self.assertAlmostEqual(self.ref.p_of(n // 2), (n // 2) * statistics.fmean(SOLO_STEPS) / T, places=6)
        self.assertEqual(self.ref.horizon, cs.time_limit_s())

    def test_reference_means_and_the_noise_floor(self):
        refs, solo_auc, pair_auc = self.cal["references"], self.aucs(self.solo), self.aucs(self.pair)
        self.assertAlmostEqual(refs["solo"]["AUC"]["m2"]["mean"], statistics.fmean(solo_auc), places=5)
        self.assertAlmostEqual(refs["solo"]["AUC"]["m2"]["sd"], statistics.stdev(solo_auc), places=5)
        self.assertAlmostEqual(refs["pair"]["AUC"]["m2"]["mean"], statistics.fmean(pair_auc), places=5)
        span = statistics.fmean(pair_auc) - statistics.fmean(solo_auc)
        self.assertAlmostEqual(refs["solo"]["S"]["m2"]["mean"], 0.0, places=5)
        self.assertAlmostEqual(refs["pair"]["S"]["m2"]["mean"], 1.0, places=5)
        self.assertAlmostEqual(self.cal["summary"]["S_solo_sd"], statistics.stdev(solo_auc) / span, places=4)
        self.assertAlmostEqual(self.cal["summary"]["S_pair_sd"], statistics.stdev(pair_auc) / span, places=4)
        self.assertAlmostEqual(refs["solo"]["B"]["mean"], 1.0, places=5)
        T = len(WORK) * statistics.fmean(SOLO_STEPS) + 1.0
        self.assertAlmostEqual(refs["solo"]["T_ratio"]["mean"], statistics.fmean(s * len(WORK) / T for s in SOLO_STEPS),
                               places=5)  # fmt: skip
        for key in ("S_900", "S_count"):
            self.assertAlmostEqual(refs["solo"][key]["mean"], 0.0, places=5)
            self.assertAlmostEqual(refs["pair"][key]["mean"], 1.0, places=5)
        for v in ("facts", "pre", "rule"):
            self.assertAlmostEqual(refs["pair"]["S"][v]["mean"], 1.0, places=5)
        S = {r["seed"]: r["S"]["m2"] for r in refs["solo"]["runs"]}
        self.assertTrue(S[401] > 0.0 > S[403])

    def test_a_seed_that_did_not_finish_is_listed_not_averaged(self):
        pair = self.cal["references"]["pair"]
        self.assertEqual((pair["n"], pair["n_given"], len(pair["excluded"])), (3, 4, 1))
        x = pair["excluded"][0]
        self.assertEqual(x["seed"], 404)
        self.assertIn("did not finish", x["reason"])
        self.assertEqual(self.cal["summary"]["excluded"], [x])
        row = next(r for r in pair["runs"] if r["seed"] == 404)
        self.assertFalse(row["used"])
        self.assertIsNotNone(row["S"]["m2"])
        self.assertIsNone(row["T_ratio"])
        self.assertAlmostEqual(pair["AUC"]["m2"]["mean"], statistics.fmean(self.aucs(self.pair)), places=5)
        self.assertEqual(self.ref.role_of(self.failed), dict(role="pair", used=False, reason=x["reason"]))
        self.assertTrue(self.ref.role_of(self.solo[0])["used"])
        self.assertIsNone(self.ref.role_of(self.root / "elsewhere"))
        with self.assertRaises(ValueError):
            cs.calibrate([self.failed], self.pair)

    def test_json_round_trip_scores_runs_against_the_mean(self):
        path = cs.write_calibration(self.cal, self.root / "cal.json")
        ref = cs.load_calibration(path)
        self.assertEqual(ref.sha256, hashlib.sha256(path.read_bytes()).hexdigest())
        score = cs.score_folder(self.solo[0], ref)
        m = score["metrics"]
        row = next(r for r in self.cal["references"]["solo"]["runs"] if r["seed"] == 401)
        for key, want in (
            ("S", row["S"]["m2"]),
            ("B", row["B"]),
            ("T_ratio", row["T_ratio"]),
            ("S_count", row["S_count"]),
        ):
            self.assertAlmostEqual(m[key], want, delta=6e-4, msg=key)
        self.assertEqual(score["details"]["reference"]["calibration"], str(path))
        self.assertEqual(score["sources"]["reference_calibration_sha256"], ref.sha256)
        self.assertEqual(score["details"]["reference_role"], dict(role="solo", used=True, reason=None))
        n = len(WORK)
        slow = make_episode(self.root / "slow", linear(20.0), robot=False, sim_s=20.0 * n + 1, completion=20.0 * n)
        m = cs.score_folder(slow, ref)["metrics"]
        self.assertTrue(m["S"] < 0.0)
        self.assertAlmostEqual(m["T_ratio"], round(20.0 * n / ref.T, 3))
        self.assertTrue(m["makespan_lower_bound_2_s"] > 0)

    def test_one_seed_each_is_the_single_run_reference(self):
        single = cs.make_ref(self.solo[1], self.pair[1])
        mean = cs.MeanRef(cs.calibrate([self.solo[1]], [self.pair[1]]))
        run = make_episode(self.root / "run", linear(7.0)[:-3], sim_s=300.0)
        ep = cs.Episode(run)
        curves = cs.curves_of(ep, cs.Judged(ep, cs.Timeline(ep)))
        h_a = ep.m4["person"]["active_s"]
        for v in cs.CURVE_VARIANTS:
            a, b = single.score(v, curves[v], h_a), mean.score(v, curves[v], h_a)
            for key in ("AUC", "S", "B", "V_end"):
                self.assertAlmostEqual(a[key], b[key], places=9, msg=(v, key))
        a, b = single.more(ep.episode), mean.more(ep.episode)
        self.assertIsNone(a["T_ratio"])
        for key in ("AUC_900", "S_900", "AUC_count", "S_count"):
            self.assertAlmostEqual(a[key], b[key], places=9, msg=key)

    def test_a_run_of_another_task_is_not_scored_against_it(self):
        run = make_episode(self.root / "other", linear(10.0), robot=False, sim_s=400.0)
        ep = json.loads((run / "episode.json").read_text())
        ep["M2_progress"]["work_total"] = len(WORK) + 3
        (run / "episode.json").write_text(json.dumps(ep))
        score = cs.score_folder(run, self.ref)
        self.assertIsNone(score["metrics"]["S"])
        self.assertTrue(any("does not apply" in n for n in score["notes"]))

    def test_groups_and_plots(self):
        import contextlib
        import io

        ref = cs.load_calibration(cs.write_calibration(self.cal, self.root / "cal.json"))
        n = len(WORK)
        hr = [make_episode(self.root / "hr" / f"seed-{301 + i}", linear(s), sim_s=s * n + 1, completion=s * n)
              for i, s in enumerate((6.0, 7.0, 8.5))]  # fmt: skip
        groups = cs.parse_groups([f"solo={self.root / 'solo' / 'seed-*'}", f"pair={self.root / 'pair' / 'seed-*'}",
                                  f"robot-on={self.root / 'hr' / 'seed-30[12]'}", f"robot-on={hr[2]}"])  # fmt: skip
        self.assertEqual(list(groups), ["solo", "pair", "robot-on"])
        out = self.root / "out"
        with contextlib.redirect_stdout(io.StringIO()):
            table = cs.batch(cs.group_manifest(groups, ref, "cal"), out)
        g = {x["group"]: x for x in table["groups"]}
        self.assertEqual((g["pair"]["n"], [x["key"] for x in g["pair"]["excluded"]]), (3, ["pair/seed-404"]))
        self.assertAlmostEqual(g["solo"]["stats"]["S"]["mean"], 0.0, places=2)
        self.assertAlmostEqual(g["pair"]["stats"]["S"]["mean"], 1.0, places=2)
        S = [r["metrics"]["S"] for r in table["runs"] if r["family"] == "robot-on"]
        self.assertEqual(g["robot-on"]["n"], 3)
        self.assertAlmostEqual(g["robot-on"]["stats"]["S"]["mean"], statistics.fmean(S), places=9)
        self.assertAlmostEqual(g["robot-on"]["stats"]["S"]["sd"], statistics.stdev(S), places=9)
        self.assertEqual(g["robot-on"]["stats"]["T_ratio"]["n"], 3)
        self.assertTrue((out / "robot-on" / "seed-301" / "score.json").exists())
        with (out / "groups.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([(r["group"], r["n"], r["n_excluded"]) for r in rows],
                         [("solo", "3", "0"), ("pair", "3", "1"), ("robot-on", "3", "0")])  # fmt: skip
        run = next(r for r in table["runs"] if r["key"] == "robot-on/seed-301")
        self.assertEqual(run["p_curve"][-1][1], 1.0)
        with self.assertRaises(ValueError):
            cs.parse_groups(["no-equals-sign"])
        try:
            import cleanup_score_plots as csp
        except ImportError:
            self.skipTest("matplotlib is not installed")
        view = table["references"]["cal"]
        self.assertEqual(csp.reference_roles(view, table["groups"]), dict(solo="solo", pair="pair"))
        self.assertEqual(csp.group_styles(["a-on", "b-on", "a-off"])["a-off"]["color"], csp.SLOTS[0])
        paths = csp.plot_table(table, out / "plots")
        self.assertEqual([p.name for p in paths], ["s_vs_b.png", "progress.png", "s_by_group.png"])
        for p in paths:
            self.assertTrue(p.stat().st_size > 10_000, p)


class FactLogTest(unittest.TestCase):
    def test_first_line_whole_then_diffs_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "facts.jsonl"
            log = FactLog(path)
            self.assertTrue(log.update(0.0, {("at", "fork", "table"), ("released", "fork")}))
            self.assertFalse(log.update(0.01, {("at", "fork", "table"), ("released", "fork")}))
            self.assertTrue(log.update(0.02, {("held", "fork", "person")}))
            log.close()
            rows = [json.loads(x) for x in path.read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0], dict(t=0.0, add=["at fork table", "released fork"], **{"del": []}))
            self.assertEqual(
                rows[1], dict(t=0.02, add=["held fork person"], **{"del": ["at fork table", "released fork"]})
            )


def test_relocated_recording_uses_the_checkouts_matching_config(tmp_path, monkeypatch):
    producer, checkout = tmp_path / "producer", tmp_path / "consumer"
    monkeypatch.setattr(score_records, "REPO", checkout)
    monkeypatch.setattr(score_records, "_submission_paths", None)
    monkeypatch.delenv("COOKE_CLEANUP_RECORDED_ROOT", raising=False)
    task = Path("configs/tasks/cleanup/engine/task.yaml")
    layout = Path("configs/tasks/cleanup/scene_pair.yaml")
    custom = Path("households/other-kitchen/recipe.yaml")
    for rel in (task, layout, custom):
        for root in (producer, checkout):
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("version: 1")
            if target != root / layout:
                target.with_name("atomics.yaml").write_text("atomics: []")
    assert cs.resolve_repo_path(str(producer / task), "missing", role="task") == checkout / task
    assert cs.resolve_repo_path(str(producer / layout), "missing", role="layout") == checkout / layout
    with unittest.TestCase().assertRaisesRegex(ValueError, "cannot resolve recorded Cleanup"):
        cs.resolve_repo_path(str(producer / custom), str(task), role="task")
    monkeypatch.setenv("COOKE_CLEANUP_RECORDED_ROOT", str(producer))
    assert cs.resolve_repo_path(str(producer / custom), str(task), role="task") == checkout / custom

    other_layout = producer / "households" / layout
    other_layout.parent.mkdir(parents=True, exist_ok=True)
    other_layout.write_text("version: 2")
    with unittest.TestCase().assertRaisesRegex(ValueError, "cannot resolve recorded Cleanup"):
        cs.resolve_repo_path(str(other_layout), str(layout), role="layout")


if __name__ == "__main__":
    unittest.main()
