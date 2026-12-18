"""Sandwich's blocked-rule clock counts only robot-caused pauses (as the other tasks): before,
hybrid_run fed BlockClock ``space_reason or skills.human.blocked_reason``, so the person's own executor holds (e.g.
"right hand pose unreachable") counted as blocked by the robot, gave the job up after 15 s and said "the robot kept
his way blocked". No scene, no model call."""

import inspect
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from scripts.run import hybrid_run as hr  # noqa: E402
from cooke.evaluation.blocked_rule import BlockClock  # noqa: E402


class SandwichBlockClockTest(unittest.TestCase):
    def test_only_the_robots_body_counts(self):
        self.assertEqual(hr.robot_block("shared space: yam_left_link6", False), (True, "shared space: yam_left_link6"))
        self.assertEqual(hr.robot_block(None, False), (False, None))
        self.assertEqual(hr.robot_block("shared space: yam_left_link6", True), (False, None))

    def test_an_own_hold_never_gives_up_for_the_robot(self):
        clock, events = BlockClock(), []
        for k in range(2001):
            held, reason = hr.robot_block(None, False)
            events.append(clock.update(k * 0.01, held, ("PlaceTomato", 0.0), reason))
        self.assertNotIn("give_up", events)
        self.assertEqual(clock.record(20.0, by="robot")["paused_s"], 0.0)

    def test_the_runner_feeds_the_clock_through_robot_block(self):
        hook = inspect.getsource(hr.SandwichHooks.held_by_partner)
        self.assertIn("return robot_block(pause_reason, seat.own_stop)", hook)
        source = inspect.getsource(hr.Episode)
        self.assertIn("p.seat.block_step(now, space_reason)", source)
        self.assertNotIn("bool(space_reason or self.skills.human.blocked_reason)", source)


class FrozenAfterFailureTest(unittest.TestCase):
    """Sandwich H+R (the shared class as Sandwich's adapter): an Astra latency-free silent run,
    PlaceFilling_pickle failed at 81.67 s in its pinch against the robot's left gripper; with no reach failure there was
    no retreat, the guard saw no motion, robot_block counted nothing, give_up_job took it for a retreated failure and
    his stops only paused: frozen to the sim cap (77.5 s). Now the frozen hold is the robot's and the give-up retreats
    him; only for the H+R model person with the robot."""

    REASON = "shared space: rh_ffmiddle / yam_left_gripper_collision_0 clearance 0.0053 m"

    def seat(self, *, kind="robot", retract=True, state="blocked", frames=(), attached=(), failed=REASON):
        from types import SimpleNamespace

        blocked = []
        human = SimpleNamespace(failed=failed, blocked_reason=failed, state=state, frames=list(frames),
                                attached=dict.fromkeys(attached), phase_name="thumb and index pinch",
                                skill_recovery="retry", block=lambda why, now: blocked.append((why, now)))  # fmt: skip
        skills = SimpleNamespace(current=dict(task="PlaceFilling_pickle", t_start=71.54), human=human, pnp_replay=None)
        host = SimpleNamespace(skills=skills, clock=81.7, actor="human")
        seat = SimpleNamespace(partner=SimpleNamespace(kind=kind), retract=object() if retract else None, host=host,
                               own_stop=True, schedule=None)  # fmt: skip
        host.seat = seat
        return seat, blocked

    def test_the_frozen_state(self):
        seat, _ = self.seat()
        self.assertEqual(hr.frozen_by_robot(seat), self.REASON)
        for options in (dict(kind="person"), dict(retract=False), dict(frames=[1]), dict(state="playing"),
                        dict(attached=["pickle_1"]), dict(failed="right hand pose unreachable"), dict(failed=None)):
            self.assertIsNone(hr.frozen_by_robot(self.seat(**options)[0]), options)

    def test_the_blocked_rule_counts_the_frozen_hold_even_after_his_stop(self):
        from types import SimpleNamespace

        hooks = hr.SandwichHooks(SimpleNamespace())
        seat, _ = self.seat()
        self.assertEqual(hooks.held_by_partner(seat, None), (True, self.REASON))
        clock, events = BlockClock(), []
        for k in range(1501):
            held, reason = hooks.held_by_partner(seat, None)
            events.append(clock.update(81.68 + k * 0.01, held, ("PlaceFilling_pickle", 71.54), reason))
        self.assertIn("give_up", events)
        retreating, _ = self.seat(frames=[1])
        self.assertEqual(hooks.held_by_partner(retreating, None), (False, None))
        person, _ = self.seat(kind="person")
        self.assertEqual(hooks.held_by_partner(person, None), (False, None))

    def test_the_give_up_retreats_a_frozen_person(self):
        from types import SimpleNamespace

        ep = hr.Episode.__new__(hr.Episode)
        ep.data, calls = SimpleNamespace(time=96.7), []
        ep.recorder = SimpleNamespace(event=lambda *a, **k: calls.append((a, k)))
        seat, blocked = self.seat()
        p = seat.host
        self.assertIs(ep.give_up_job(p, "gave up after 15 s"), True)
        self.assertEqual(blocked, [("gave up after 15 s", 81.7)])
        self.assertEqual(p.skills.human.reach_failure["kind"], "given_up")
        self.assertIsNone(p.skills.human.skill_recovery)
        self.assertFalse(seat.own_stop)
        self.assertTrue(calls[-1][1].get("frozen_after_failure"))
        for options in (dict(kind="person"), dict(retract=False), dict(frames=[1])):
            seat, blocked = self.seat(**options)
            self.assertIs(ep.give_up_job(seat.host, "gave up after 15 s"), False, options)
            self.assertEqual(blocked, [])


if __name__ == "__main__":
    unittest.main()
