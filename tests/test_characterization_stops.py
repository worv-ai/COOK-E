"""Characterization tests of the episode stop rules: robot frozen, time limit, human decision cap and
the success hold, per runner where the rule lives in a method that can be called without a scene.

Each test PINS THE CURRENT BEHAVIOUR so that a behaviour-preserving change cannot alter it by accident. A
test here does not say the behaviour is right; the finding IDs say where the tasks differ and which differences
are still open. No model call, no physics.

Not covered (the rule is inline in a runner's main loop; testing it needs a code change or a full episode): Fruit's
whole stop loop (fruit_skewer/episode.py ~645-705), the time limit of Sandwich (hybrid_run.Episode.run), Canapé
(two_human/pair_run.py) and Cleanup's success hold (cleanup_collab.Collab.loop, cleanup_run's loop). The stand-in
runs record their stop fields.
"""

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run"), str(ROOT / "scripts/run/cleanup")]


def model_run(calls=12, stopped=None):
    return SimpleNamespace(calls=calls, stopped=stopped, gave_up=False, finished=stopped is not None)


class SandwichStopTest(unittest.TestCase):
    def test_characterization_sandwich_served_needs_the_goal_held_for_success_hold_s(self):
        """PINS CURRENT BEHAVIOUR, does not endorse it (settings_audit 13a-d; fruit-10 compares Fruit's own hold).

        hybrid_run.Episode.served_held: "served" once the State Engine's final goal has stayed met for
        args.success_hold_s (the evaluation: 2 s); a break in the goal restarts the hold."""
        from scripts.run import hybrid_run as hr

        met = [True]
        ep = hr.Episode.__new__(hr.Episode)
        ep.engine = SimpleNamespace(goal=lambda profile, final: SimpleNamespace(satisfied=met[0]))
        ep.profile, ep.served_since = {}, None
        ep.args = SimpleNamespace(success_hold_s=2.0)
        self.assertFalse(ep.served_held(10.0))
        self.assertFalse(ep.served_held(11.99))
        self.assertTrue(ep.served_held(12.0))
        met[0] = False
        self.assertFalse(ep.served_held(12.5))
        self.assertIsNone(ep.served_since)
        met[0] = True
        self.assertFalse(ep.served_held(13.0))
        self.assertTrue(ep.served_held(15.0))
        ep.args, ep.served_since = SimpleNamespace(), None
        self.assertTrue(ep.served_held(20.0))


class CleanupStopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cleanup_collab as runner

        cls.runner = runner

    def collab(self, run, on_robot_end="freeze", finished=False, decisions=0):
        c = self.runner.Collab.__new__(self.runner.Collab)
        c.args = SimpleNamespace(robot_model="gemini-openrouter", on_robot_end=on_robot_end, robot_calls=400,
                                 sim_cap=821.98, wall_cap=39600.0, inject_error_at=None,
                                 human_decisions=400)  # fmt: skip
        c.robot = SimpleNamespace(run=run, max_calls=400, finished=finished, executor=SimpleNamespace(busy=False))
        c.robot_end, c.robot_hold, c.end_queue, c.robot_start_pose = None, {}, None, {}
        c.signals, c.wall0, c.robot_image_trouble, c.selector = None, time.time(), False, "engine"
        c.decisions_counted = decisions
        c.skills = SimpleNamespace(current=None)
        return c

    def test_cleanup_only_the_time_limit_or_both_stopped_end_the_episode(self):
        """cleanup_collab.Collab.stop_check: "sim_cap" at t >= --sim-cap (the
        evaluation's 821.98 s); 400 human decisions stop his decisions only. As Sandwich ("both stopped") and Fruit
        ("both finished"), the episode ends before the limit only once the robot's run has ended too and he is idle."""
        c = self.collab(model_run())
        self.assertIsNone(c.stop_check(821.97))
        self.assertEqual(c.stop_check(821.98), "sim_cap")
        self.assertIsNone(self.collab(model_run(), decisions=399).stop_check(5.0))
        self.assertIsNone(self.collab(model_run(), decisions=400).stop_check(5.0))
        c = self.collab(model_run(calls=400), decisions=400)
        self.assertEqual(c.stop_check(5.0), "both_stopped")
        c = self.collab(model_run(calls=400), decisions=400)
        c.skills = SimpleNamespace(current=dict(task="PutAway_fork"))
        self.assertIsNone(c.stop_check(5.0))

    def test_cleanup_capped_person_makes_no_more_decisions(self):
        c = self.collab(model_run(), decisions=400)
        c.seat, c.success_since, c.engine = SimpleNamespace(next_ask=0.0), None, None
        c.agent = SimpleNamespace(decide=lambda **kw: self.fail("asked after the cap"))
        c.person_decide(10.0)

    def test_characterization_cleanup_robot_limit_freezes_the_robot_and_the_episode_goes_on(self):
        """PINS CURRENT BEHAVIOUR, does not endorse it (test_robot_stop_rule's shared rule; core.md stop rows).

        With --on-robot-end freeze (the evaluation) a robot limit freezes the robot and stop_check returns None (the
        person carries on); with --on-robot-end stop a finished robot run ends the episode with its reason."""
        c = self.collab(model_run(calls=400))
        self.assertIsNone(c.stop_check(5.0))
        self.assertTrue(c.robot_frozen())
        self.assertEqual(c.robot_end, (5.0, "robot_call_cap"))
        c = self.collab(model_run(calls=400), on_robot_end="stop", finished=True)
        self.assertEqual(c.stop_check(5.0), "robot_call_cap")
        self.assertFalse(c.robot_frozen())


class CanapeStopTest(unittest.TestCase):
    def partner(self, run, turns, busy):
        from scripts.run.canape import collab_partner as cp

        with mock.patch.dict(os.environ, {"CANAPE_COLLAB_SETTING": "shared", "CANAPE_COLLAB_ROBOT_END": "still",
                                          "CANAPE_COLLAB_ROBOT_CALLS": "400",
                                          "CANAPE_COLLAB_HUMAN_DECISIONS": "400"}):  # fmt: skip
            settings = cp.requested_settings()
        p = cp.CollabPartner.__new__(cp.CollabPartner)
        p.settings = settings
        meter = cp._meter_class()
        p.meter = meter(settings["episode_max_usd"], settings["call_reservation_usd"])
        p.human_meter = meter(settings["human_max_usd"], settings["human_reservation_usd"])
        p.robot_retired, p.qwen = None, SimpleNamespace(turns=[None] * turns)
        p.robot = SimpleNamespace(run=run, fatal_error=None, executor=SimpleNamespace(busy=busy))
        p.sim_t, p.last_progress_t, p.human_ready = 100.0, 95.0, True
        return p

    def test_canape_decision_cap_ends_the_episode_only_with_the_robot_ended(self):
        """FIXED ON PURPOSE (a Canapé pair run, pinned here as "human_decision_cap" while
        the robot was idle): as Sandwich, Fruit and Cleanup, 400 human decisions stop his decisions only; the episode
        ends at the time limit, or "both_stopped" once the robot's run has ended (retired at a limit, or never started)
        and he is not in a task (pair_run sets human_busy every tick)."""
        self.assertIsNone(self.partner(model_run(), 399, busy=False).stop_reason())
        self.assertIsNone(self.partner(model_run(), 400, busy=False).stop_reason())
        self.assertIsNone(self.partner(model_run(), 400, busy=True).stop_reason())
        self.assertEqual(self.partner(model_run(calls=400), 400, busy=True).stop_reason(), "both_stopped")
        self.assertEqual(self.partner(None, 400, busy=True).stop_reason(), "both_stopped")
        p = self.partner(model_run(calls=400), 400, busy=False)
        p.human_busy = True
        self.assertIsNone(p.stop_reason())


if __name__ == "__main__":
    unittest.main()
