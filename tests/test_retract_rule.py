"""The retract after a block give-up (evaluation/retract_rule.py): with a robot partner, the
empty-hand retract goes on while the overall human-robot distance does not shrink, and is forced after 5 s more held.
The waiting protocol and the robot BlockClock are unchanged. No scene, no model call (stubs only)."""

import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from cooke.evaluation import retract_rule  # noqa: E402
from cooke.evaluation.blocked_rule import BlockClock  # noqa: E402

HIT = "shared space: rh_ffdistal / yam_left_gripper_collision_0 clearance 0.0120 m"


def run(relief, seconds, shrinks, key="r1", robot_only=True, t0=0.0, dt=0.01):
    out = []
    for k in range(int(round(seconds / dt)) + 1):
        out.append(relief.step(t0 + k * dt, key, HIT, robot_only, lambda: shrinks))
    return out


class RetractReliefTest(unittest.TestCase):
    def test_a_step_that_keeps_the_distance_goes_on(self):
        relief = retract_rule.RetractRelief()
        self.assertTrue(all(r is None and e is None for r, e in run(relief, 10.0, shrinks=False)))
        self.assertEqual(relief.events, [])

    def test_a_closer_retract_is_held_then_forced_after_five_seconds(self):
        relief = retract_rule.RetractRelief()
        self.assertEqual(retract_rule.FORCE_RETRACT_S, 5.0)
        out = run(relief, 6.0, shrinks=True)
        forced = [k for k, (_, e) in enumerate(out) if e is not None]
        self.assertEqual(len(forced), 1)
        self.assertAlmostEqual(forced[0] * 0.01, 5.0, places=2)
        self.assertTrue(all(r == HIT for r, _ in out[: forced[0]]))
        self.assertTrue(all(r is None for r, _ in out[forced[0] :]))
        self.assertEqual(out[forced[0]][1]["reason"], "forced retract after block give-up")
        self.assertEqual(relief.record()["forced"], 1)

    def test_another_person_keeps_the_strict_rule(self):
        relief = retract_rule.RetractRelief()
        self.assertTrue(all(r == HIT and e is None for r, e in run(relief, 8.0, shrinks=False, robot_only=False)))

    def test_a_new_retract_starts_over(self):
        relief = retract_rule.RetractRelief()
        run(relief, 4.0, shrinks=True)
        out = run(relief, 4.0, shrinks=True, key="r2", t0=4.01)
        self.assertTrue(all(e is None for _, e in out))

    def test_the_hold_cap_forces_a_retract_that_continues_a_long_hold(self):
        relief = retract_rule.RetractRelief(hold_cap_s=retract_rule.ROBOT_HOLD_CAP_S)
        out = [relief.step(k * 0.01, "r1", HIT, True, lambda: True, hold_s=15.21 + k * 0.01) for k in range(601)]
        forced = [k for k, (_, e) in enumerate(out) if e is not None]
        self.assertEqual(len(forced), 1)
        self.assertAlmostEqual(15.21 + forced[0] * 0.01, retract_rule.ROBOT_HOLD_CAP_S, delta=0.011)
        event = out[forced[0]][1]
        self.assertEqual((event["reason"], event["hold_cap_s"]), (retract_rule.FORCED_REASON, 19.0))
        self.assertEqual(relief.record()["rule"]["hold_cap_s"], 19.0)
        relief = retract_rule.RetractRelief(hold_cap_s=retract_rule.ROBOT_HOLD_CAP_S)
        out = [relief.step(k * 0.01, "r1", HIT, True, lambda: True, hold_s=k * 0.01) for k in range(601)]
        forced = [k for k, (_, e) in enumerate(out) if e is not None]
        self.assertAlmostEqual(forced[0] * 0.01, retract_rule.FORCE_RETRACT_S, places=2)
        self.assertNotIn("hold_cap_s", out[forced[0]][1])

    def test_time_between_holds_is_not_held_time(self):
        relief = retract_rule.RetractRelief(held_time_only=True)
        run(relief, 2.0, shrinks=True, key="r1")
        out = run(relief, 4.0, shrinks=True, key="r2", t0=80.0)
        self.assertTrue(all(e is None for _, e in out))
        out = run(relief, 1.5, shrinks=True, key="r2", t0=100.0)
        forced = [k for k, (_, e) in enumerate(out) if e is not None]
        self.assertEqual(len(forced), 1)
        self.assertAlmostEqual(100.0 + forced[0] * 0.01, 101.0 - 0.01, delta=0.03)
        self.assertLess(out[forced[0]][1]["held_s"], 5.1)
        self.assertTrue(relief.record()["rule"]["held_time_only"])

    def test_the_default_clock_is_unchanged(self):
        relief = retract_rule.RetractRelief()
        run(relief, 2.0, shrinks=True, key="r1")
        out = run(relief, 1.0, shrinks=True, key="r2", t0=80.0)
        self.assertIsNotNone(out[0][1])
        self.assertNotIn("held_time_only", relief.record()["rule"])

    def test_without_a_cap_the_hold_is_not_read(self):
        relief = retract_rule.RetractRelief()
        out = [relief.step(k * 0.01, "r1", HIT, True, lambda: True, hold_s=30.0 + k * 0.01) for k in range(601)]
        forced = [k for k, (_, e) in enumerate(out) if e is not None]
        self.assertAlmostEqual(forced[0] * 0.01, retract_rule.FORCE_RETRACT_S, places=2)
        self.assertNotIn("hold_cap_s", relief.record()["rule"])


class InRetractTest(unittest.TestCase):
    def test_cases(self):
        cur = dict(task="PlaceCanape_1", info={})
        given_up = SimpleNamespace(attached={}, failed="gave up after 15 s held", reach_failure=dict(kind="given_up"))
        self.assertEqual(retract_rule.in_retract(given_up, cur), "give_up")
        holding = SimpleNamespace(attached={"ham_1": ("r",)}, failed="x", reach_failure=dict(kind="given_up"))
        self.assertIsNone(retract_rule.in_retract(holding, cur))
        moving = SimpleNamespace(attached={}, failed=None, reach_failure=None)
        done = SimpleNamespace(task_evaluation=lambda task, info, scope="live": SimpleNamespace(satisfied=True))
        not_done = SimpleNamespace(task_evaluation=lambda task, info, scope="live": SimpleNamespace(satisfied=False))
        self.assertEqual(retract_rule.in_retract(moving, cur, done), "task_satisfied")
        self.assertIsNone(retract_rule.in_retract(moving, cur, not_done))
        self.assertIsNone(retract_rule.in_retract(moving, cur, None))


class PairRunGateTest(unittest.TestCase):
    """pair_run (one-/two-human references and Canape H+R): the relief exists only for the collaboration's model person,
    on his seat (person_seat.PersonSeat.retract; canape/collab_person.py builds it and its hooks)."""

    def test_only_with_the_collaboration_partner(self):
        text = (ROOT / "scripts/run/two_human/pair_run.py").read_text()
        self.assertNotIn("RetractRelief", text)
        self.assertEqual(text.count("\nseats = []\n"), 1)
        i = text.index("seats[i].retract_step(")
        self.assertIn("if seats:", text[i - 400 : i])
        self.assertLess(text.index("if not space_guard.deepens(proposals[i], actor=i):"), i)
        build = text.index("seats.append(collab_person.make_seat(")
        self.assertLess(text.rindex("\nif collab is not None:\n", 0, build), build)
        self.assertLess(text.index("collab = None\nif COLLAB:"), text.index("\nseats = []\n"))

    def test_the_seat_s_relief_is_the_same_rule(self):
        """One seat with the robot: RetractRelief() as before, the gates and the 0.25 s memo in Canapé's hooks."""
        from canape_person_stub import person

        p = person(time=10.0)
        relief = p.seat.retract
        self.assertEqual((relief.partner_kind, relief.force_after_s), ("robot", retract_rule.FORCE_RETRACT_S))
        skills = p.executor
        skills.current = dict(task="PlaceFeta_canape_4", execution_id="e1", info={})
        skills.human.failed, skills.human.reach_failure = "gave up", dict(kind="given_up")
        guard = "shared space: person_right_hand / yam_left_link6 clearance 0.0040 m"
        self.assertIsNone(p.seat.retract_step(10.0, None, []))
        self.assertEqual(p.seat.retract_step(10.0, "his own collision wait", []), "his own collision wait")
        self.assertEqual(relief.last, None)
        self.assertEqual(p.seat.retract_step(10.0, guard, []), guard)
        t = 10.0
        while t < 10.0 + retract_rule.FORCE_RETRACT_S + 0.05:
            t = round(t + 0.01, 2)
            p.data.time = t
            held = p.seat.retract_step(t, guard, [])
        self.assertIsNone(held)
        forced = [c for c in p.seat.hooks.runner.calls if c[0] == "event"]
        self.assertEqual(len(forced), 1)
        self.assertEqual((forced[0][1]["forced_retract"], forced[0][1]["after"], forced[0][1]["reason"]),
                         ("PlaceFeta_canape_4", "give_up", retract_rule.FORCED_REASON))  # fmt: skip
        skills.pnp_replay = object()
        skills.current = dict(task="PlaceFeta_canape_5", execution_id="e2", info={})
        p.data.time = t + 1.0
        self.assertEqual(p.seat.retract_step(t + 1.0, guard, []), guard)

    def test_a_retract_after_a_give_up_counts_its_own_held_time(self):
        """The prior blocked transfer does not use up the five held seconds on the new retract."""
        from canape_person_stub import person

        p = person(time=98.12)
        guard = "shared space: person_right_hand / yam_left_link6 clearance 0.0040 m"
        skills, clock, t0 = p.executor, p.seat.block_clock, p.seat.t0
        self.assertIsNone(p.seat.retract.hold_cap_s)
        self.assertTrue(p.seat.retract.held_time_only)
        skills.current = dict(task="RealignLayer_canape_7", execution_id="e0", info={})
        start = 98.12

        def tick(t, job):
            p.data.time = t
            reason = p.seat.retract_step(t, guard, [])
            clock.update(t - t0, bool(reason), job, reason)
            return reason

        for k in range(1501):
            self.assertEqual(tick(round(start + k * 0.01, 2), ("RealignLayer_canape_7", start)), guard)
        skills.human.failed, skills.human.reach_failure = "gave up", dict(kind="given_up")
        out = [(t, tick(t, None)) for t in (round(113.33 + k * 0.01, 2) for k in range(1001))]
        forced_t = next(t for t, r in out if r is None)
        self.assertGreaterEqual(forced_t, 113.33 + retract_rule.FORCE_RETRACT_S)
        self.assertLessEqual(forced_t, 113.33 + 0.25 + retract_rule.FORCE_RETRACT_S + 0.01)
        self.assertGreater(clock.longest_s, 20.0)
        self.assertTrue(all(r is None for t, r in out if t >= forced_t))
        forced = [c[1] for c in p.seat.hooks.runner.calls if c[0] == "event"]
        self.assertEqual([(e["forced_retract"], e["after"]) for e in forced], [("RealignLayer_canape_7", "give_up")])
        self.assertAlmostEqual(forced[0]["held_s"], retract_rule.FORCE_RETRACT_S, delta=0.011)
        self.assertNotIn("hold_cap_s", forced[0])

    def test_the_qwen_h_h_seat_has_no_hold_cap(self):
        from canape_person_stub import person

        from cooke.human import person_seat as ps

        p = person(time=10.0, partner=ps.PersonPartner("person_1", hands=lambda: {}))
        self.assertEqual(p.seat.retract.partner_kind, "person")
        self.assertIsNone(p.seat.retract.hold_cap_s)
        self.assertNotIn("hold_cap_s", p.seat.retract.record()["rule"])

GUARD = "shared space: person_right_hand / yam_left_link6 clearance 0.0040 m"


def seat_hold(p, seconds=10.0, t0=10.0, between=None):
    """The seat's retract step on a robot hold whose path comes closer, every 10 ms: the hold applied each tick.
    ``between(k)``: called before tick k (to change the scene mid-hold)."""
    out = []
    for k in range(int(round(seconds / 0.01)) + 1):
        if between is not None:
            between(k)
        t = round(t0 + k * 0.01, 2)
        p.data.time = t
        out.append(p.seat.retract_step(t, GUARD, []))
    return out


class HeldPutDownTest(unittest.TestCase):
    """Canape H+R (the seat's hooks, canape/collab_person.py): a held put-down to the person's own side takes the retract's
    rule, one clock per held piece; a put-down onto a shared place stays strictly held."""

    def test_helper(self):
        from scripts.run.canape.collab_person import held_put_down

        held = SimpleNamespace(attached={"cracker_h_1": ("l",)})
        source = dict(task="PutDownHeld", info=dict(item="cracker_h_1", on="source"))
        self.assertTrue(held_put_down(held, source))
        for on in ("plate_3", "canape_7", "table", None):
            self.assertFalse(held_put_down(held, dict(task="PutDownHeld", info=dict(item="cracker_h_1", on=on))), on)
        self.assertFalse(held_put_down(held, dict(task="PlaceCracker_canape_7", info=dict(on="source"))))
        self.assertFalse(held_put_down(SimpleNamespace(attached={}), source))
        self.assertFalse(held_put_down(held, None))
        aside = lambda xy: dict(task="PutAside", info=dict(item="cheese_r_2", on="table", placement_xy=xy))  # noqa: E731
        self.assertTrue(held_put_down(held, aside([0.36, -0.33])))
        for xy in ([0.65, 0.22], [0.84, 0.21], [0.60, 0.0], [0.36, 0.9], None):
            self.assertFalse(held_put_down(held, aside(xy)), xy)

    def person(self, cur):
        from canape_person_stub import person

        p = person(time=10.0, attached=("cracker_h_6",))
        p.executor.current = cur
        return p

    def test_a_source_put_down_blocked_by_the_robot_is_forced_after_five_seconds(self):
        p = self.person(dict(task="PutDownHeld", execution_id="e1", info=dict(item="cracker_h_6", on="source")))
        out = seat_hold(p)
        first = next(k for k, r in enumerate(out) if r is None)
        self.assertAlmostEqual(first * 0.01, retract_rule.FORCE_RETRACT_S, delta=0.02)
        self.assertTrue(all(r is None for r in out[first:]))
        forced = [c[1] for c in p.seat.hooks.runner.calls if c[0] == "event"]
        self.assertEqual([(e["forced_retract"], e["after"]) for e in forced], [("PutDownHeld", "held_put_down")])

    def test_a_person_side_put_aside_blocked_by_the_robot_is_forced_after_five_seconds(self):
        p = self.person(dict(task="PutAside", execution_id="e1",
                             info=dict(item="cracker_h_6", on="table", placement_xy=[0.36, -0.33])))  # fmt: skip
        out = seat_hold(p)
        first = next(k for k, r in enumerate(out) if r is None)
        self.assertAlmostEqual(first * 0.01, retract_rule.FORCE_RETRACT_S, delta=0.02)

    def test_a_plate_or_canape_put_down_blocked_by_the_robot_is_never_forced(self):
        for cur in (dict(task="PutDownHeld", execution_id="e1", info=dict(item="cracker_h_6", on="plate_3")),
                    dict(task="PutAside", execution_id="e1",
                         info=dict(item="cracker_h_6", on="table", placement_xy=[0.65, 0.22])),
                    dict(task="PlaceCracker_canape_7", execution_id="e1",
                         info=dict(item="cracker_h_6", destination="plate_3"))):  # fmt: skip
            self.assertTrue(all(r == GUARD for r in seat_hold(self.person(cur))), cur)

    def test_redirects_keep_one_clock_and_a_put_down_piece_starts_a_new_one(self):
        p = self.person(dict(task="PutDownHeld", execution_id="e1", info=dict(item="cracker_h_6", on="source")))
        first = seat_hold(p, seconds=3.0)
        self.assertTrue(all(r == GUARD for r in first))
        p.executor.current = dict(task="PutDownHeld", execution_id="e2", info=dict(item="cracker_h_6", on="source"))
        second = seat_hold(p, seconds=3.0, t0=14.0)
        forced_at = next(k for k, r in enumerate(second) if r is None)
        self.assertAlmostEqual(forced_at * 0.01, retract_rule.FORCE_RETRACT_S - 3.0, delta=0.03)
        self.assertEqual(p.seat.retract.key, ("held", ("cracker_h_6",)))
        p.executor.human.attached = {}
        p.seat.hooks.held_clock_reset(p.seat)
        self.assertIsNone(p.seat.retract.key)

    def test_a_put_down_after_a_give_up_counts_its_own_held_time(self):
        """The prior blocked transfer does not use up the five held seconds on the new retract."""
        p = self.person(dict(task="PlaceCracker_canape_7", execution_id="e0",
                             info=dict(item="cracker_h_6", destination="plate_3")))  # fmt: skip
        clock, t0 = p.seat.block_clock, p.seat.t0
        start = 98.12

        def tick(t, job):
            p.data.time = t
            reason = p.seat.retract_step(t, GUARD, [])
            clock.update(t - t0, bool(reason), job, reason)
            return reason

        for k in range(1501):
            self.assertEqual(tick(round(start + k * 0.01, 2), ("PlaceCracker_canape_7", start)), GUARD)
        p.executor.current = dict(task="PutDownHeld", execution_id="e1", info=dict(item="cracker_h_6", on="source"))
        out = [(t, tick(t, None)) for t in (round(113.33 + k * 0.01, 2) for k in range(1001))]
        forced_t = next(t for t, r in out if r is None)
        self.assertAlmostEqual(forced_t, 113.33 + retract_rule.FORCE_RETRACT_S, delta=0.011)
        self.assertGreater(clock.longest_s, 20.0)
        self.assertTrue(all(r is None for t, r in out if t >= forced_t))
        forced = [c[1] for c in p.seat.hooks.runner.calls if c[0] == "event"]
        self.assertEqual([(e["forced_retract"], e["after"]) for e in forced], [("PutDownHeld", "held_put_down")])
        self.assertNotIn("hold_cap_s", forced[0])

    def test_the_qwen_h_h_rule_is_unchanged(self):
        p = self.person(dict(task="PutDownHeld", execution_id="e1", info=dict(item="cracker_h_6", on="source")))
        p.seat.partner = SimpleNamespace(kind="person")
        self.assertIsNone(p.seat.hooks.retract_case(p.seat))


class AfterTaskWithdrawTest(unittest.TestCase):
    """Canape H+R: an empty-hand motion with no task (the withdrawal after a task ended) takes the retract's rule;
    a recorded run (s1) held it 76.8 s with no give-up."""

    def test_cases_and_clocks(self):
        from scripts.run.canape.collab_person import after_task_withdraw, relief_clock

        moving = SimpleNamespace(attached={}, frames=[1, 2], play_t0=150.22)
        self.assertTrue(after_task_withdraw(moving, None))
        self.assertFalse(after_task_withdraw(moving, dict(task="RealignLayer_canape_8")))
        self.assertFalse(after_task_withdraw(SimpleNamespace(attached={"ham_r_2": ("l",)}, frames=[1]), None))
        self.assertFalse(after_task_withdraw(SimpleNamespace(attached={}, frames=[]), None))
        self.assertEqual(relief_clock("after_task", moving, None), ("withdraw", 150.22))
        held = SimpleNamespace(attached={"cracker_h_6": ("l",)})
        self.assertEqual(relief_clock("held_put_down", held, "x"), ("held", ("cracker_h_6",)))
        self.assertEqual(relief_clock("give_up", held, "exec-1"), "exec-1")

    def test_a_held_withdrawal_with_no_task_is_forced_after_five_seconds(self):
        from canape_person_stub import person

        p = person(time=150.22)
        p.executor.current = None
        p.executor.human.frames, p.executor.human.play_t0 = [1], 150.22
        out = seat_hold(p, t0=150.22)
        first = next(k for k, r in enumerate(out) if r is None)
        self.assertAlmostEqual(first * 0.01, retract_rule.FORCE_RETRACT_S, delta=0.02)
        forced = [c[1] for c in p.seat.hooks.runner.calls if c[0] == "event"]
        self.assertEqual([(e["forced_retract"], e["after"]) for e in forced], [("withdraw", "after_task")])

    def test_standing_still_with_no_task_keeps_the_hold(self):
        from canape_person_stub import person

        p = person(time=10.0)
        p.executor.current = None
        self.assertTrue(all(r == GUARD for r in seat_hold(p)))


class PersonSideBandTest(unittest.TestCase):
    """The table band a held PutAside may be forced to (canape_skills CLEAR_X, |y| <= CLEAR_Y) lies on the person's half:
    every serving plate and every robot dish starts beyond it (recipe-v3 scene), so the force never ends in the shared
    plates area or the robot's side."""

    def test_the_band_is_short_of_the_plates_and_the_robot_side(self):
        import mujoco

        from cooke.tasks.canape.skills import CLEAR_X

        m = mujoco.MjModel.from_xml_path(str(ROOT / "configs/tasks/canape/scene/scene.xml"))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        near = {}
        for g in range(m.ngeom):
            root = m.body(m.body_rootid[m.geom_bodyid[g]]).name or ""
            if root.startswith("prop_plate_") or "_r_" in root:
                R, (c, h) = d.geom_xmat[g].reshape(3, 3), (m.geom_aabb[g][:3], m.geom_aabb[g][3:])
                lo = (d.geom_xpos[g] + R @ c)[0] - float(np.abs(R[0]) @ h)
                near[root] = min(near.get(root, np.inf), lo)
        self.assertGreaterEqual(len([k for k in near if k.startswith("prop_plate_")]), 3)
        self.assertGreater(min(near.values()), CLEAR_X[1], min(near, key=near.get))


class GapShrinksTest(unittest.TestCase):
    """SharedSpaceGuard.robot_gap_shrinks on a stub guard: the minimum over every close pair, not pair by pair."""

    def shrinks(self, gaps):
        from cooke.human import shared_plate_guard as spg

        guard = SimpleNamespace(
            model=None, margin=0.015, other_geoms=np.array([10, 11]), _actor_geoms=lambda actor: np.array([1, 2]),
            _pose=lambda proposals: proposals[0]["k"], _bounds=lambda pose, ids: None,
            _nearby=lambda a, b, ba, bb: np.ones((2, 2), dtype=bool),
        )  # fmt: skip
        dist = lambda m, pose, g1, g2, cap, _: min(cap, gaps[pose][(g1, g2)])  # noqa: E731
        with mock.patch("mujoco.mj_geomDistance", dist):
            return spg.SharedSpaceGuard.robot_gap_shrinks(guard, [dict(k=k) for k in range(len(gaps))])

    def test_one_pair_closer_but_the_minimum_kept_goes_on(self):
        far = {(1, 10): 0.012, (1, 11): 0.009, (2, 10): 0.014, (2, 11): 0.02}
        near = {**far, (1, 10): 0.010}
        self.assertFalse(self.shrinks([far, near]))

    def test_a_smaller_minimum_holds(self):
        far = {(1, 10): 0.012, (1, 11): 0.009, (2, 10): 0.014, (2, 11): 0.02}
        self.assertTrue(self.shrinks([far, {**far, (2, 11): 0.005}]))


class SandwichRetractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.run import hybrid_run

        cls.hr = hybrid_run

    def episode(self, *, given_up=True, satisfied=False, attached=None, shrinks=True):
        events = []
        clock = BlockClock()
        job = ("ToastBread_brown", 9.7)
        clock.job, clock.job_given_up = job, given_up
        from tests.sandwich_seat_stub import stub_episode

        skills = SimpleNamespace(human=SimpleNamespace(attached=attached or {}), pnp_replay=None,
                                 current=dict(task=job[0], t_start=job[1], execution_id="e1", info={}))  # fmt: skip
        ep, _ = stub_episode(
            self.hr, skills, block_clock=clock, retract=retract_rule.RetractRelief(),
            engine=SimpleNamespace(task_evaluation=lambda task, info, scope="live": SimpleNamespace(
                satisfied=satisfied)),
            space_guard=SimpleNamespace(blockers=[set()], robot_gap_shrinks=lambda path: shrinks),
            timeline=SimpleNamespace(write=lambda s: None, flush=lambda: None),
        )  # fmt: skip
        ep.recorder = SimpleNamespace(event=lambda kind, time_s, **kw: events.append((kind, kw)))
        return ep, events

    def steps(self, ep, seconds):
        """The retract relief of his seat (PersonSeat.retract_step with hybrid_run's hooks), tick by tick."""
        out = []
        for k in range(int(round(seconds / 0.01)) + 1):
            ep.data.time = k * 0.01
            out.append(ep.seat.retract_step(k * 0.01, HIT, [{}]))
        return out

    def test_given_up_retract_is_forced_after_five_seconds(self):
        ep, events = self.episode()
        out = self.steps(ep, 6.0)
        self.assertEqual(out[0], HIT)
        self.assertIsNone(out[-1])
        self.assertEqual([k for k, _ in events], ["forced_retract"])
        self.assertEqual(events[0][1]["reason"], "forced retract after block give-up")
        self.assertEqual(events[0][1]["after"], "give_up")

    def test_a_retract_that_comes_no_closer_goes_on_at_once(self):
        ep, events = self.episode(shrinks=False)
        self.assertIsNone(self.steps(ep, 0.0)[0])

    def test_running_job_or_held_item_keeps_the_hold(self):
        ep, _ = self.episode(given_up=False, satisfied=False, shrinks=False)
        self.assertTrue(all(r == HIT for r in self.steps(ep, 8.0)))
        ep, _ = self.episode(attached={"bread_3": ("r", None, None)}, shrinks=False)
        self.assertTrue(all(r == HIT for r in self.steps(ep, 8.0)))

    def test_a_satisfied_task_retract_counts_too(self):
        ep, events = self.episode(given_up=False, satisfied=True, shrinks=False)
        self.assertIsNone(self.steps(ep, 0.0)[0])

    def test_gates(self):
        seats = inspect.getsource(self.hr.Episode.make_seats)
        self.assertIn("if not self.args.human_recipe_engine and not self.args.human_only:", seats)
        run_src = inspect.getsource(self.hr.Episode.run)
        i = run_src.index("p.seat.retract_step(now, space_reason, proposals[i])")
        self.assertLess(run_src.index("self.space_guard.deepens(proposals[i], actor=i)"), i)
        self.assertLess(i, run_src.index("self.person_tick(p, now, space_reasons[i], reasons[i], targets.get(i))"))
        self.assertIn("p.seat.block_step(now, space_reason)", inspect.getsource(self.hr.Episode.person_tick))


class FruitRetractTest(unittest.TestCase):
    def guard(self, *, given_up=True, attached=None):
        from cooke.tasks.fruit_skewer import person_space

        g = object.__new__(person_space.Guard)
        cur = dict(task="SkewerPiece_orange_3", info={}, track={})
        g.skills = SimpleNamespace(current=cur, human=SimpleNamespace(attached=attached or {"skewer_3": ("l",)}),
                                   scene=None)  # fmt: skip
        g.retract_relief, g.given_up_cur, g.forced = retract_rule.RetractRelief(), cur if given_up else None, []
        g.guard = SimpleNamespace(robot_gap_shrinks=lambda path: True)
        return g

    def test_given_up_skill_with_the_skewer_in_hand_is_forced(self):
        g = self.guard()
        out = [g.retract_step(k * 0.01, HIT, [{}]) for k in range(601)]
        self.assertEqual(out[0], HIT)
        self.assertIsNone(out[-1])
        self.assertEqual(g.forced[0]["after"], "give_up")

    def test_a_held_piece_keeps_the_hold(self):
        g = self.guard(attached={"skewer_3": ("l",), "orange_1": ("r",)})
        self.assertTrue(all(g.retract_step(k * 0.01, HIT, [{}]) == HIT for k in range(801)))

    def test_off_by_default(self):
        from cooke.tasks.fruit_skewer import person_space

        self.assertIn("self.retract_relief = None", inspect.getsource(person_space.Guard.__init__))
        from scripts.run.fruit_skewer import episode as fh

        source = inspect.getsource(fh.run)
        i = source.index("space.retract_relief = RetractRelief(held_time_only=True)")
        self.assertIn("if pol is not None:", source[max(0, i - 1400) : i])


if __name__ == "__main__":
    unittest.main()
