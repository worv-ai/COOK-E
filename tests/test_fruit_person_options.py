"""Fruit person options: a knock is logged, not a failure
(FRUIT_PERSON_KNOCK_LOGGED); the other skewers are offered when none of FRUIT_PERSON_QWEN_STICKS can be picked
(FRUIT_PERSON_STICKS_FALLBACK); an empty skewer lying flat near his side can be picked (FRUIT_PERSON_TABLE_PICK); a skewer
tipped over in the holder is not picked from it (FRUIT_PERSON_HOLDER_MAX_LEAN_DEG); a piece in another fruit's bowl is
a loose piece of its kind (FRUIT_PERSON_WRONG_BOWL); robot contact while he holds still makes him move back (FRUIT_PERSON_YIELD); a move into the robot pauses (FRUIT_PERSON_SPACE_GUARD).
No scene: stubs only."""

import types
import unittest
from unittest import mock

import numpy as np

from cooke.tasks.fruit_skewer import qwen_person as fq
from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import motion_settings
from cooke.tasks.fruit_skewer import pick_plans
from cooke.tasks.fruit_skewer import scene_queries


class KnockLoggedTests(unittest.TestCase):
    def verdict(self, logged, knocked):
        with mock.patch.object(motion_settings, "KNOCK_LOGGED", logged), \
                mock.patch.object(pick_plans, "check_pick_skewer", lambda sc, h, info: (True, "skewer_3 held")):
            return fs.check("PickSkewer_3", None, {}, None, {"knocked": knocked})

    def test_a_knock_fails_the_skill_when_unset(self):
        self.assertEqual(self.verdict(False, ["holder_shared"]), (False, "skewer_3 held; KNOCKED: holder_shared"))

    def test_a_knock_is_reported_but_not_a_failure_when_set(self):
        self.assertEqual(self.verdict(True, ["holder_shared"]), (True, "skewer_3 held; KNOCKED: holder_shared"))
        self.assertEqual(self.verdict(True, []), (True, "skewer_3 held; nothing else moved"))


class SticksFallbackTests(unittest.TestCase):
    def run_filter(self, available, fallback):
        with mock.patch.object(fq, "QWEN_STICKS", ["3", "4", "2", "5"]), mock.patch.object(fq, "STICKS_FALLBACK", fallback):
            return fq.filter_sticks(available)

    def test_only_the_listed_slots_when_unset(self):
        self.assertEqual(self.run_filter(["PickSkewer_1", "PickSkewer_6", "wait"], False), ["wait"])

    def test_the_others_when_none_of_the_listed_can_be_picked(self):
        avail = ["PickSkewer_1", "PickSkewer_6", "wait"]
        self.assertEqual(self.run_filter(avail, True), avail)

    def test_the_listed_ones_still_win_while_one_is_pickable(self):
        self.assertEqual(self.run_filter(["PickSkewer_1", "PickSkewer_3", "wait"], True), ["PickSkewer_3", "wait"])

    def test_no_list_offers_everything(self):
        with mock.patch.object(fq, "QWEN_STICKS", []):
            self.assertEqual(fq.filter_sticks(["PickSkewer_1", "wait"]), ["PickSkewer_1", "wait"])


def scene(centre=(0.62, 0.0, 0.96), level=2.0, on=(), on_robot_board=False, on_plate=False):
    """A table 0.95 m high, his board centred at (0.379, 0), one skewer at ``centre``."""
    boxes = {"board_robot": on_robot_board, fs.PLATE: on_plate}
    return types.SimpleNamespace(
        on=lambda sk: list(on), centre=lambda n: np.array(centre if n.startswith("skewer") else (0.379, 0.0, 0.94)),
        level_deg=lambda sk: level, worktop_z=lambda: 0.95, body=lambda n: 1,
        inside_xy=lambda n, container, margin=0.0: boxes.get(container, False))


class TablePickTests(unittest.TestCase):
    def reason(self, sc, holder=None, on=True):
        with mock.patch.object(motion_settings, "TABLE_PICK", on), mock.patch.object(scene_queries, "in_holder", lambda s, n: holder):
            return fs.table_skewer_reason(sc, "skewer_8")

    def test_a_flat_empty_skewer_near_his_side_is_pickable(self):
        self.assertEqual(self.reason(scene()), "")
        self.assertEqual(self.reason(scene(level=4.0), holder="holder_shared"), "")

    def test_refusals(self):
        self.assertIn("off", self.reason(scene(), on=False))
        self.assertIn("not empty", self.reason(scene(on=("kiwi_1",))))
        self.assertIn("standing in the holder", self.reason(scene(level=60.0), holder="holder_shared"))
        self.assertIn("not lying on the table", self.reason(scene(on_plate=True)))
        self.assertIn("robot's board", self.reason(scene(on_robot_board=True)))
        self.assertIn("not lying flat", self.reason(scene(level=35.0)))
        self.assertIn("not lying flat", self.reason(scene(centre=(0.62, 0.0, 1.02))))
        self.assertIn("out of reach", self.reason(scene(centre=(0.79, -0.01, 0.95))))


class ReachAssistanceTests(unittest.TestCase):
    def test_an_out_of_reach_table_skewer_asks_the_partner_to_bring_it_closer(self):
        help_ = fs.reach_assistance("skewer_8 lies on the table out of reach (closest: 3 mm short, 26 deg lean)",
                                    {"item": "8"}, [])
        self.assertEqual(help_["reason"], "approach_plan_failed")
        self.assertIn("closer to your side of the table", help_["request"])


class HolderLeanTests(unittest.TestCase):
    def reason(self, level, limit):
        with mock.patch.object(motion_settings, "HOLDER_MAX_LEAN_DEG", limit):
            return fs.holder_lean_reason(types.SimpleNamespace(level_deg=lambda sk: level), "skewer_5")

    def test_tipped_skewer_is_refused(self):
        self.assertIn("tipped over", self.reason(90.0 - 54.5, 40.0))

    def test_standing_and_slightly_leaning_ones_are_picked(self):
        self.assertEqual(self.reason(90.0 - 11.0, 40.0), "")
        self.assertEqual(self.reason(90.0 - 24.5, 40.0), "")

    def test_unset_refuses_nothing(self):
        self.assertEqual(self.reason(10.0, None), "")


class WrongBowlTests(unittest.TestCase):
    """FRUIT_PERSON_WRONG_BOWL: a piece in another fruit's bowl is a loose piece of its own kind (Argon off s8 kiwi_2)."""

    def test_a_kiwi_in_the_orange_bowl_is_a_source_only_when_set(self):
        from cooke.tasks.fruit_skewer import person_recovery as rec

        pieces = {"kiwi_2": dict(kind="kiwi", where="bowl:orange"), "kiwi_1": dict(kind="kiwi", where="bowl:kiwi")}
        with mock.patch.object(rec, "WRONG_BOWL", False):
            self.assertFalse(rec.is_source("kiwi", "bowl:orange"))
            self.assertEqual(rec.loose_counts(pieces), {})
            self.assertEqual(fq.place("bowl:orange", "kiwi"), "")
        with mock.patch.object(rec, "WRONG_BOWL", True):
            self.assertTrue(rec.is_source("kiwi", "bowl:orange"))
            self.assertFalse(rec.is_source("kiwi", "bowl:kiwi"))
            self.assertEqual(rec.loose_counts(pieces), {"kiwi": 1})
            self.assertEqual(fq.place("bowl:orange", "kiwi"), "the orange bowl")
            self.assertEqual(fq.place("bowl:kiwi", "kiwi"), "")
        self.assertTrue(rec.is_source("kiwi", "table"))
        self.assertFalse(rec.is_source("kiwi", "board_robot"))


class YieldTests(unittest.TestCase):
    """FRUIT_PERSON_YIELD: the robot pressing on him for AFTER_S while he holds still -> he moves back (bounded)."""

    def watch(self):
        from cooke.tasks.fruit_skewer import person_yield as fy

        w = fy.Watch.__new__(fy.Watch)
        w.since, w.last_check, w.sides, w.parts, w.yields = None, -1e9, set(), set(), []
        return fy, w

    def test_three_seconds_of_contact_on_a_hand_or_held_item(self):
        fy, w = self.watch()
        w._touched = lambda: ({"l"}, {"skewer_3"})
        w.update(10.0)
        self.assertFalse(w.jammed(12.9))
        self.assertTrue(w.jammed(13.0))
        self.assertEqual(w.reason(), "the robot is pressing on skewer_3")
        w._touched = lambda: (set(), set())
        w.update(13.5)
        self.assertFalse(w.jammed(20.0))

    def test_body_contact_alone_and_the_budget(self):
        fy, w = self.watch()
        w._touched = lambda: (set(), {"body"})
        w.update(0.0)
        self.assertFalse(w.jammed(10.0))
        w._touched = lambda: ({"r"}, {"right hand"})
        w.since = None
        w.update(20.0)
        w.yields = [0.0, 5.0, 10.0]
        self.assertTrue(w.jammed(61.0))
        w.yields = [30.0, 40.0, 50.0]
        self.assertFalse(w.jammed(61.0))

    def test_only_a_wait_hold_is_ended(self):
        from cooke.tasks.fruit_skewer import person_yield as fy

        failed = []
        human = types.SimpleNamespace(queue=[dict(kind="hold", activity="wait")], _fail=lambda now, r: failed.append(r))
        skills = types.SimpleNamespace(human=human, yield_watch=types.SimpleNamespace(reason=lambda: "the robot is pressing on you"))
        self.assertTrue(fy.end_wait_hold(skills, 1.0))
        self.assertEqual(failed, ["the robot is pressing on you"])
        human.queue = [dict(kind="steps")]
        self.assertFalse(fy.end_wait_hold(skills, 2.0))
        human.queue = [dict(kind="hold", activity="active_work")]
        self.assertFalse(fy.end_wait_hold(skills, 3.0))


class SpaceGuardTests(unittest.TestCase):
    """FRUIT_PERSON_SPACE_GUARD: the pause-and-ask (a move into the robot holds his clock; resolved after 0.5 s)."""

    def guard(self, frames=True, task="SkewerPiece_kiwi_3"):
        from cooke.tasks.fruit_skewer import person_space as fsp

        g = fsp.Guard.__new__(fsp.Guard)
        g.skills = types.SimpleNamespace(current=dict(task=task), human=types.SimpleNamespace(
            frames=[1] if frames else [], blocked_reason=None))
        g.reason, g.since, g.free_since, g.holds, g.my_line, g.replies = None, None, None, [], None, []
        g.proposals = lambda: [{}]
        return g

    def test_hold_then_resolve(self):
        g = self.guard()
        g.guard = types.SimpleNamespace(reasons=lambda p: ["shared space: rh / yam clearance 0.006 m"])
        self.assertTrue(g.check(10.0))
        self.assertTrue(g.check(12.0))
        obs = g.observation(12.0, 0.0)
        self.assertEqual((obs["blocked"], obs["since_s"], obs["wait_s"]), (True, 10.0, 2.0))
        g.guard = types.SimpleNamespace(reasons=lambda p: [None])
        self.assertFalse(g.check(12.2))
        self.assertIsNotNone(g.observation(12.3, 0.0))
        g.check(12.8)
        self.assertIsNone(g.observation(12.8, 0.0))
        self.assertEqual(g.holds, [dict(t=10.0, reason="shared space: rh / yam clearance 0.006 m",
                                        task="SkewerPiece_kiwi_3", t_end=12.8)])

    def test_no_check_without_moving_frames_or_in_the_yield(self):
        hit = types.SimpleNamespace(reasons=lambda p: ["shared space: x"])
        for g in (self.guard(frames=False), self.guard(task="Yield")):
            g.guard = hit
            self.assertFalse(g.check(1.0))

    def test_two_persons_take_the_pair_guard_reason(self):
        """fruit_skewer.pair_run: the pair's one guard (both people) decides; his own robot guard is not asked."""
        g = self.guard()
        g.guard = types.SimpleNamespace(reasons=lambda p: self.fail("the one-person guard was asked"))
        said = ["shared space: rh_palm / other__rh_palm clearance 0.004 m"]
        g.pair_reason = lambda: said[0]
        self.assertTrue(g.check(5.0))
        self.assertEqual(g.holds[-1]["reason"], said[0])
        said[0] = None
        self.assertFalse(g.check(5.1))
        for g in (self.guard(frames=False), self.guard(task="Yield")):
            g.pair_reason = lambda: "shared space: x"
            self.assertFalse(g.check(1.0))


class RetryWaitTests(unittest.TestCase):
    """Two people (fruit_skewer.pair_run): a task given up under blocked_rule waits until the pair runner offers it again
    (blocked_rule.RetryWhenClear removes its retry_blocked_until entry); he makes no new decision meanwhile."""

    def person(self, blocked):
        from cooke.tasks.fruit_skewer import scripted_person as ap

        person = ap.FruitSkewerPerson.__new__(ap.FruitSkewerPerson)
        person.data = types.SimpleNamespace(time=40.0)
        started, asked = [], []
        person.skills = types.SimpleNamespace(
            update=lambda hold, dt: None, running=lambda: False, start=lambda task: started.append(task)
        )
        person.policy = types.SimpleNamespace(next=lambda state: asked.append(1) or "ServeSkewer_4")
        person._observe = lambda: dict(verdict=dict(p=0.7, V=100.0))
        person.finished, person._started, person._next_obs, person._resume_at = False, True, 1e9, 0.0
        person.decisions, person.rows, person.retry_waits, person.log = [], [], [], lambda s: None
        person.retry_blocked_until = dict(blocked)
        return person, started, asked

    def test_waits_until_offered_again_then_starts(self):
        person, started, asked = self.person({"ServeSkewer_4": float("inf")})
        for k in range(6):
            person.data.time = 40.0 + 0.5 * k
            person.update({})
        self.assertEqual((started, len(asked), person.finished), ([], 1, False))
        self.assertEqual(person.retry_waits, [dict(t=40.0, task="ServeSkewer_4")])
        person.retry_blocked_until.pop("ServeSkewer_4")
        person.data.time = 43.0
        person.update({})
        self.assertEqual((started, len(asked)), (["ServeSkewer_4"], 2))

    def test_unblocked_task_starts_at_once(self):
        person, started, _ = self.person({"PickSkewer_5": float("inf")})
        person.update({})
        self.assertEqual(started, ["ServeSkewer_4"])


class HumanClockTests(unittest.TestCase):
    """A guard pause stops the person's execution clock; skills start on that clock, not sim time (a 45.7 s lag)."""

    def test_human_now_is_his_clock(self):
        skills = fs.FruitSkills.__new__(fs.FruitSkills)
        skills.data = types.SimpleNamespace(time=130.0)
        skills.human = types.SimpleNamespace(_clock_time=84.3)
        self.assertEqual(skills.human_now(), 84.3)
        skills.human = types.SimpleNamespace(_clock_time=None)
        self.assertEqual(skills.human_now(), 130.0)


if __name__ == "__main__":
    unittest.main()
