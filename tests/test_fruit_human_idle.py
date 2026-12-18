"""The model person of Fruit Skewer (H+R) and his idle time (from model runs):

- a job the robot ended (the blocked rule's give-up, or his own stop while the robot's arm is in his way) does not feed
  the repeated-failure guards: no 120 s mask on the only job he has while he holds a skewer;
- an idle wait that only the robot can end (it has the piece his skewer needs) carries a robot reason in his activity
  log; every other idle wait stays ``no_running_task``;
- his PickSkewer ids are listed in the configured stick order (as_listed), and the profile's sticks hold the
  SE solo reference person's (3, 4, 2, 5, 8).
"""

import importlib
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]
KEYS = ("FRUIT_PERSON_FAIL_REPEAT", "FRUIT_PERSON_FAIL_GUARD", "FRUIT_PERSON_QWEN_STICKS", "FRUIT_PERSON_STICKS_FALLBACK")
GAVE_UP = ("stopped: gave up after 15 s: the robot kept your way blocked (shared space: rh_palm / "
           "yam_right_tip_right_body clearance 0.0038 m)")  # fmt: skip
STOPPED = "stopped: you stopped it while the robot's arm was in your way"
OWN = "stopped: pinch: raise toward it: right hand pose unreachable"


def load(**env):
    for k in KEYS:
        os.environ.pop(k, None)
    os.environ.update(env)
    from cooke.tasks.fruit_skewer import qwen_person as fruit_skewer_qwen

    return importlib.reload(fruit_skewer_qwen)


def policy(mod):
    pol = mod.QwenFruitPolicy.__new__(mod.QwenFruitPolicy)
    pol.last_result, pol.fail_streak, pol.masked, pol.guard_note, pol.repeat_streak = None, None, {}, None, None
    return pol


def row(task, t, result, dur=16.0, ok=False):
    return dict(task=task, ok=ok, result=result, t_start=t, t_end=t + dur)


class Base(unittest.TestCase):
    def tearDown(self):
        load()


class RobotCausedFailuresTest(Base):
    def test_three_robot_blocks_in_a_row_do_not_mask_the_job(self):
        mod = load(FRUIT_PERSON_FAIL_REPEAT="3", FRUIT_PERSON_FAIL_GUARD="2")
        pol = policy(mod)
        for i, why in enumerate((GAVE_UP, STOPPED, GAVE_UP, GAVE_UP, STOPPED)):
            pol.note_result(row("SkewerPiece_orange_3", 118.0 + 17 * i, why))
        self.assertEqual(pol.masked, {})
        self.assertIsNone(pol.guard_note)
        self.assertEqual(pol.last_result["task"], "SkewerPiece_orange_3")
        self.assertEqual((pol.last_result["ok"], pol.last_result["result"]), (False, STOPPED))

    def test_his_own_failures_still_mask(self):
        mod = load(FRUIT_PERSON_FAIL_REPEAT="3")
        pol = policy(mod)
        for i in range(3):
            pol.note_result(row("SkewerPiece_orange_3", 100.0 + 20 * i, OWN))
        self.assertAlmostEqual(pol.masked["SkewerPiece_orange_3"], 156.0 + mod.FAIL_REPEAT_MASK_S)
        self.assertIn("failed 3 times in a row", pol.guard_note)

    def test_a_robot_block_neither_counts_nor_resets_his_own_streak(self):
        mod = load(FRUIT_PERSON_FAIL_REPEAT="3")
        pol = policy(mod)
        pol.note_result(row("TakeOffTop_4", 100.0, OWN))
        pol.note_result(row("TakeOffTop_4", 120.0, GAVE_UP))
        pol.note_result(row("TakeOffTop_4", 140.0, OWN))
        self.assertEqual(pol.masked, {})
        pol.note_result(row("TakeOffTop_4", 160.0, OWN))
        self.assertIn("TakeOffTop_4", pol.masked)

    def test_instant_guard_ignores_robot_results_too(self):
        mod = load(FRUIT_PERSON_FAIL_GUARD="2")
        pol = policy(mod)
        pol.note_result(row("SkewerPiece_kiwi_2", 100.0, STOPPED, dur=0.1))
        pol.note_result(row("SkewerPiece_kiwi_2", 101.0, STOPPED, dur=0.1))
        self.assertEqual(pol.masked, {})

    def test_a_passed_skill_is_never_robot_caused(self):
        mod = load()
        self.assertFalse(mod.robot_caused(row("ServeSkewer_2", 1.0, "skewer_2 on the plate", ok=True)))
        self.assertTrue(mod.robot_caused(row("ServeSkewer_2", 1.0, GAVE_UP)))
        self.assertTrue(mod.robot_caused(row("ServeSkewer_2", 1.0, STOPPED)))
        self.assertFalse(mod.robot_caused(row("ServeSkewer_2", 1.0, OWN)))

    def test_the_runner_still_writes_both_results(self):
        mod = load()
        from cooke.tasks.fruit_skewer.seat import partner_marks

        robot = SimpleNamespace(kind="robot", blocker_text=lambda: "the robot")
        self.assertEqual(partner_marks(robot), tuple(mod.ROBOT_CAUSED_RESULTS))


class StickOrderTest(Base):
    def test_pick_ids_follow_the_configured_order(self):
        mod = load(FRUIT_PERSON_QWEN_STICKS="3,4,2,5")
        got = mod.order_sticks(mod.filter_sticks(sorted(f"PickSkewer_{k}" for k in range(1, 9))))
        self.assertEqual(got, ["PickSkewer_3", "PickSkewer_4", "PickSkewer_2", "PickSkewer_5"])
        self.assertEqual(mod.order_sticks(["PickSkewer_2", "PickSkewer_5"]), ["PickSkewer_2", "PickSkewer_5"])
        self.assertEqual(mod.order_sticks(["PickSkewer_2", "PickSkewer_4"]), ["PickSkewer_4", "PickSkewer_2"])

    def test_other_ids_keep_their_places(self):
        mod = load(FRUIT_PERSON_QWEN_STICKS="3,4,2,5")
        tasks = ["PickSkewer_2", "PickSkewer_3", "ServeSkewer_2", "SkewerPiece_kiwi_2"]
        want = ["PickSkewer_3", "PickSkewer_2", "ServeSkewer_2", "SkewerPiece_kiwi_2"]
        self.assertEqual(mod.order_sticks(tasks), want)

    def test_fallback_sticks_come_after_and_unset_changes_nothing(self):
        mod = load(FRUIT_PERSON_QWEN_STICKS="3,4,2,5", FRUIT_PERSON_STICKS_FALLBACK="1")
        self.assertEqual(mod.order_sticks(["PickSkewer_1", "PickSkewer_6", "PickSkewer_7"]),
                         ["PickSkewer_1", "PickSkewer_6", "PickSkewer_7"])  # fmt: skip
        self.assertEqual(mod.order_sticks(["PickSkewer_1", "PickSkewer_5"]), ["PickSkewer_5", "PickSkewer_1"])
        mod = load()
        tasks = sorted(f"PickSkewer_{k}" for k in range(1, 9))
        self.assertEqual(mod.order_sticks(tasks), tasks)

    def test_the_profile_gives_the_model_person_the_reference_sticks(self):
        """His reachable sticks hold every stick of the SE solo reference person (fruit_skewer_solo_profile.yaml, 3, 4, 8,
        5) and the old list 3, 4, 2, 5 (stick 8 added, so he may choose it as the reference
        person does). The two-Qwen pair's person 0 keeps the old list (FRUIT_PAIR_QWEN_STICKS_A). Their order is not
        the reference person's plan order: with settings human.job_order rotate_by_seed the shared rule
        orders his list."""
        import yaml

        from cooke.evaluation import job_order

        def flags(name):
            return yaml.safe_load((ROOT / "configs/tasks/fruit-skewer" / name).read_text())["fruit_flags"]

        sticks = flags("collab_profile.yaml")["FRUIT_PERSON_QWEN_STICKS"].split(",")
        self.assertEqual(sorted(sticks, key=int), ["2", "3", "4", "5", "8"])
        self.assertLessEqual(set(flags("solo_profile.yaml")["FRUIT_PERSON_SKEWER_ORDER"].split(",")), set(sticks))
        self.assertEqual(flags("pair_qwen_profile.yaml")["FRUIT_PAIR_QWEN_STICKS_A"], "3,4,2,5")
        pair = " ".join((ROOT / "scripts/run/fruit_skewer/pair_qwen.py").read_text().split())
        self.assertIn("elif STICKS_A and (i == 0 or PROBE_SAME_STICKS): # person 0", pair)
        self.assertEqual(job_order.mode(), "rotate_by_seed")
        picks = [f"PickSkewer_{k}" for k in sticks]
        firsts = [job_order.JobOrder("fruit-skewer", s).order(picks)[0] for s in (7, 8, 9, 10, 11)]
        self.assertEqual(firsts, [f"PickSkewer_{k}" for k in (2, 3, 4, 5, 8)])


def feasible(k, **why):
    """engine.feasible() for the skewer in his hand: the four fruits of the order, the rest not in this scene."""
    out = {f"SkewerPiece_{f}_{k}": why.get(f, "") for f in ("strawberry", "pineapple", "kiwi", "orange")}
    out[f"SkewerPiece_apple_{k}"] = "no apple left in its bowl"
    out[f"SkewerPiece_orange_{int(k) + 1}"] = f"you do not hold skewer_{int(k) + 1}"
    out[f"ServeSkewer_{k}"] = ""
    return out


class RobotWaitReasonTest(Base):
    VIEW = {"fruits_still_needed_by_type": {"strawberry, kiwi, orange": ["orange"]}}
    GONE = "no orange left in its bowl"

    def reason(self, held="skewer_5", view=None, feas=None, pieces=None, robot_holds=()):
        mod = load()
        return mod.robot_wait_reason(held, self.VIEW if view is None else view, feas or feasible("5", orange=self.GONE),
                                     pieces or {}, list(robot_holds))  # fmt: skip

    def test_the_robot_holds_the_piece_he_needs(self):
        got = self.reason(pieces={"orange_4": dict(kind="orange", where="held_robot")}, robot_holds=["orange_4"])
        self.assertEqual(got, "waiting for the robot: it holds the orange piece your skewer needs")

    def test_the_piece_he_needs_lies_on_the_robot_board(self):
        got = self.reason(pieces={"orange_1": dict(kind="orange", where="board_robot")})
        self.assertEqual(got, "waiting for the robot: the orange piece your skewer needs is on the robot's board")

    def test_health_and_wait_tools_read_it_as_the_robot(self):
        import re

        robot = re.compile(r"shared space|robot|obstruct|block|held|clearance|in the way|partner", re.I)
        self.assertTrue(robot.search(self.reason(pieces={"orange_4": dict(kind="orange", where="held_robot")},
                                                 robot_holds=["orange_4"])))  # fmt: skip
        self.assertFalse(robot.search("no_running_task"))

    def test_a_masked_or_startable_job_is_never_relabelled(self):
        pieces = {"orange_4": dict(kind="orange", where="held_robot")}
        self.assertIsNone(self.reason(feas=feasible("5"), pieces=pieces, robot_holds=["orange_4"]))

    def test_the_robot_has_another_fruit_or_nothing(self):
        self.assertIsNone(self.reason(pieces={"kiwi_1": dict(kind="kiwi", where="held_robot")}, robot_holds=["kiwi_1"]))
        self.assertIsNone(self.reason())

    def test_one_fitting_fruit_he_can_still_get(self):
        view = {"fruits_still_needed_by_type": {"strawberry, pineapple, orange": ["pineapple", "orange"]}}
        pieces = {"orange_4": dict(kind="orange", where="held_robot")}
        self.assertIsNone(self.reason(view=view, pieces=pieces, robot_holds=["orange_4"]))
        feas = feasible("5", orange=self.GONE, pineapple="no pineapple left in its bowl")
        self.assertIsNotNone(self.reason(view=view, feas=feas, pieces=pieces, robot_holds=["orange_4"]))

    def test_no_skewer_in_hand_or_no_order_view(self):
        pieces = {"orange_4": dict(kind="orange", where="held_robot")}
        mod = load()
        feas = feasible("5", orange=self.GONE)
        self.assertIsNone(mod.robot_wait_reason(None, self.VIEW, feas, pieces, ["orange_4"]))
        self.assertIsNone(mod.robot_wait_reason("skewer_5", None, feas, pieces, ["orange_4"]))

    def test_a_complete_skewer_or_a_busy_hand(self):
        pieces = {"orange_4": dict(kind="orange", where="held_robot")}
        done = {"fruits_still_needed_by_type": {}, "complete_for_type": ["strawberry, kiwi, orange"]}
        self.assertIsNone(self.reason(view=done, pieces=pieces, robot_holds=["orange_4"]))
        busy = feasible("5", orange="your other hand is not free")
        self.assertIsNone(self.reason(feas=busy, pieces=pieces, robot_holds=["orange_4"]))


class IdleActivityLabelTest(unittest.TestCase):
    def skills(self):
        from cooke.tasks.fruit_skewer import skills as fss

        s = fss.FruitSkills.__new__(fss.FruitSkills)
        s.human = SimpleNamespace(phase_name="idle", putting_down=False)
        s.current = None
        return s

    def test_reference_person_and_plain_idle_stay_no_running_task(self):
        s = self.skills()
        act = s.activity()
        self.assertEqual((act["category"], act["wait_reason"], act["task"]), ("wait", "no_running_task", None))
        s.idle_wait_reason = None
        self.assertEqual(s.activity()["wait_reason"], "no_running_task")

    def test_a_robot_wait_is_labelled_and_stays_a_wait(self):
        s = self.skills()
        s.idle_wait_reason = "waiting for the robot: it holds the orange piece your skewer needs"
        act = s.activity()
        self.assertEqual((act["category"], act["recovery"]), ("wait", False))
        self.assertEqual(act["wait_reason"], s.idle_wait_reason)

    def test_only_the_hybrid_runner_sets_the_label(self):
        hits = []
        for folder in ("scripts", "cooke"):
            for f in (ROOT / folder).rglob("*.py"):
                if "idle_wait_reason =" in f.read_text(errors="ignore"):
                    hits.append(str(f.relative_to(ROOT)))
        self.assertEqual(hits, ["scripts/run/fruit_skewer/episode.py"])


if __name__ == "__main__":
    unittest.main()
