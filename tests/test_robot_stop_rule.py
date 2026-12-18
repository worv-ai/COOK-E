"""One robot stop rule on every task: at the call limit, the spending limit or a model failure the
robot makes no more model calls and stays still where it is, while the human carries on (model_robot.robot_limit).
Fruit and Sandwich are covered in test_eval_settings; this file covers Kitchen Cleanup, Canape and S'mores."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

from cooke.robot.model_robot import robot_limit

REPO = Path(__file__).resolve().parents[1]
CASES = (("call_cap", dict(calls=400)), ("spend_cap", dict(stopped="spend_cap")),
         ("provider_error", dict(stopped="provider_error")))  # fmt: skip


def model_run(calls=12, stopped=None):
    return SimpleNamespace(calls=calls, stopped=stopped, gave_up=False, finished=stopped is not None)


class SharedRuleTest(unittest.TestCase):
    def test_the_three_limits(self):
        for why, kw in CASES:
            self.assertEqual(robot_limit(model_run(**kw), 400), why)
        self.assertIsNone(robot_limit(model_run(), 400))
        self.assertIsNone(robot_limit(model_run(stopped="harness_error"), 400))


class CleanupFreezeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(REPO / "scripts/run/cleanup"))
        sys.path.insert(0, str(REPO / "scripts/run"))
        import cleanup_collab as runner

        cls.runner = runner

    def collab(self, run, on_robot_end="freeze", busy=True):
        c = self.runner.Collab.__new__(self.runner.Collab)
        c.args = SimpleNamespace(robot_model="gemini-openrouter", on_robot_end=on_robot_end, robot_calls=400,
                                 robot_prompt="configs/prompts/robot/comm_on.yaml")  # fmt: skip
        c.robot = SimpleNamespace(run=run, max_calls=400, finished=not busy and run.finished,
                                  executor=SimpleNamespace(busy=busy))  # fmt: skip
        c.robot_end, c.robot_hold, c.end_queue, c.robot_start_pose = None, {}, None, {}
        return c

    def test_each_limit_freezes_at_once_mid_motion(self):
        for why, kw in CASES:
            c = self.collab(model_run(**kw))
            reason = c.robot_ended(5.0)
            self.assertEqual(reason, self.runner.ROBOT_END.get(why, f"robot_{why}"), why)
            self.assertTrue(c.robot_frozen(), why)

    def test_no_limit_no_freeze(self):
        c = self.collab(model_run())
        self.assertIsNone(c.robot_ended(5.0))
        self.assertFalse(c.robot_frozen())

    def test_continue_keeps_the_old_wait_for_the_motion(self):
        c = self.collab(model_run(calls=400), on_robot_end="continue")
        self.assertIsNone(c.robot_ended(5.0))
        self.assertFalse(c.robot_frozen())

    def test_frozen_robot_skips_the_put_down(self):
        c = self.collab(model_run(stopped="spend_cap"))
        c.robot_ended(5.0)
        c.robot_end_step(5.0)
        self.assertIsNone(c.end_queue)

    def test_tick_holds_the_last_targets(self):
        """The loop's robot steps (Collab.robot_control_step, robot_release_step): a frozen robot gets its last targets
        back without a model call or a release on pull; a running robot is updated and its targets kept. Replaces the
        source-text check of the same name (cleanup-44)."""
        calls = []

        def update(targets):
            calls.append(c.in_call)
            targets.update(left_joint1=0.5)

        c = self.collab(model_run())
        c.robot.update, c.in_call, c.robot_hold = update, 0, {"left_joint1": 0.1, "right_joint1": 0.2}
        c.human_ready = True
        c.release_on_pull = lambda t: calls.append(("release", t))
        targets = c.robot_control_step()
        self.assertEqual(targets, {"left_joint1": 0.5})
        self.assertEqual(calls, [1])
        self.assertEqual(c.in_call, 0)
        self.assertEqual(c.robot_hold, {"left_joint1": 0.5, "right_joint1": 0.2})
        c.robot_release_step(3.0)
        self.assertEqual(calls[-1], 1)
        c.args.robot_prompt = None
        c.robot_release_step(3.0)
        self.assertEqual(calls[-1], ("release", 3.0))
        c.args.robot_prompt = "configs/prompts/robot/comm_on.yaml"

        def broken(targets):
            raise RuntimeError("render failed")

        c.robot.update = broken
        with self.assertRaises(RuntimeError):
            c.robot_control_step()
        self.assertEqual(c.in_call, 0)

        c = self.collab(model_run(stopped="spend_cap"))
        c.robot.update, c.in_call, c.robot_hold = update, 0, {"left_joint1": 0.1}
        c.release_on_pull = lambda t: calls.append(("release", t))
        c.robot_ended(5.0)
        self.assertTrue(c.robot_frozen())
        calls.clear()
        targets = c.robot_control_step()
        self.assertEqual(targets, {"left_joint1": 0.1})
        self.assertIsNot(targets, c.robot_hold)
        c.robot_release_step(6.0)
        self.assertEqual(calls, [])
        self.assertEqual(c.in_call, 0)

    def test_evaluation_command_freezes_the_robot(self):
        """The H-R evaluation's Cleanup command (cleanup/benchmark.command on each mode's evaluation file) runs the
        runner with --on-robot-end freeze. Replaces the source-text check test_evaluation_uses_freeze
        (cleanup-44): the same rule, checked on the command the launcher builds."""
        import argparse
        import tempfile

        from scripts.run.cleanup import benchmark as cleanup_benchmark
        from cooke.runtime.run_spec import load_experiment, write_evaluation

        with tempfile.TemporaryDirectory() as folder:
            for mode in ("latency-free-comm-on", "latency-free-comm-off", "latency-aware-comm-on", "latency-aware-comm-off"):
                path = write_evaluation("cleanup", mode, "argon", folder)
                args = argparse.Namespace(
                    experiment=path, layout=None, pnp_fallback=False, setting=None, condition="collab",
                    out=Path("/out"), seed=401, language=None, robot_model=None, human_policy=None,
                    validate=False, cleanup_config=None, talker=None,
                    timing=load_experiment(path)["timing"], human_endpoint="openrouter", recipe=None,
                    robot_max_cost_usd=None,
                )  # fmt: skip
                argv, _, _ = cleanup_benchmark.command(args)
                self.assertTrue(argv[1].endswith("scripts/run/cleanup/cleanup_collab.py"), mode)
                self.assertEqual(argv[argv.index("--on-robot-end") + 1], "freeze", mode)


class CanapeStillTest(unittest.TestCase):
    def partner(self, run):
        import os
        from unittest import mock

        from scripts.run.canape import collab_partner as cp

        with mock.patch.dict(os.environ, {"CANAPE_COLLAB_SETTING": "shared", "CANAPE_COLLAB_ROBOT_END": "still",
                                          "CANAPE_COLLAB_ROBOT_CALLS": "400"}):  # fmt: skip
            settings = cp.requested_settings()
        p = cp.CollabPartner.__new__(cp.CollabPartner)
        p.settings = settings
        meter = cp._meter_class()
        p.meter = meter(settings["episode_max_usd"], settings["call_reservation_usd"])
        p.human_meter = meter(settings["human_max_usd"], settings["human_reservation_usd"])
        p.robot_retired, p.qwen = None, SimpleNamespace(turns=[])
        calls = []
        p.robot = SimpleNamespace(run=run, fatal_error=None, executor=SimpleNamespace(busy=True),
                                  update=lambda targets: calls.append(targets))  # fmt: skip
        p.sim_t, p.last_progress_t, p.human_ready = 100.0, 95.0, True
        return p, calls

    def test_each_limit_retires_and_the_person_continues(self):
        for why, kw in CASES:
            p, calls = self.partner(model_run(**kw))
            self.assertIsNone(p.stop_reason(), why)
            self.assertEqual(p.robot_retired["reason"], why)
            self.assertTrue(p.robot_retired["frozen"])
            p.robot_tick(recorder=None)
            self.assertEqual(calls, [], why)

    def test_no_projected_cost_stop_in_the_evaluation(self):
        p, _ = self.partner(model_run())
        p.meter.add(dict(cost_usd=40.0, input=0, output=0))
        self.assertIsNone(p.stop_reason())
        self.assertIsNone(p.robot_retired)

    def test_live_robot_still_updates(self):
        p, calls = self.partner(model_run())
        p.model, p.data = None, None
        p.robot_tick(recorder=SimpleNamespace(control=lambda *a: None))
        self.assertEqual(len(calls), 1)


class SmoresFreezeTest(unittest.TestCase):
    """S'mores (scripts/run/smores/run.py): each limit freezes the robot at once; the person carries on."""

    def episode(self, run):
        import numpy as np

        from scripts.run.smores import run as runner

        e = runner.Episode.__new__(runner.Episode)
        calls = []
        arms = SimpleNamespace(tracker=SimpleNamespace(body_arm=np.array([-1])))
        e.robot = SimpleNamespace(run=run, max_calls=400, fatal_error=None, executor=arms, request_enabled=True,
                                  update=lambda targets: calls.append(targets))  # fmt: skip
        e.schedule = SimpleNamespace(allows=lambda actor, now: True, mark=lambda actor, now: None)
        e.robot_frozen_at, e.robot_stop, e.robot_controls, e.actuators = None, None, {}, {}
        e.spec = dict(robot_calls=400)
        e.recorder = SimpleNamespace(event=lambda *args, **kwargs: None)
        e.c = SimpleNamespace(model=None, data=None)
        return e, calls

    def test_each_limit_freezes_and_the_robot_is_not_asked_again(self):
        for why, kw in CASES:
            run = SimpleNamespace(calls=kw.get("calls", 3), stopped=kw.get("stopped"))
            e, calls = self.episode(run)
            e.robot_step(1.0)
            self.assertEqual(e.robot_stop, why)
            self.assertEqual(e.robot_frozen_at, 1.0)
            asked = len(calls)
            e.robot_step(2.0)
            self.assertEqual(len(calls), asked, why)

    def test_no_limit_keeps_going(self):
        e, calls = self.episode(SimpleNamespace(calls=3, stopped=None))
        e.robot_step(1.0)
        e.robot_step(2.0)
        self.assertIsNone(e.robot_frozen_at)
        self.assertEqual(len(calls), 2)

    def test_the_stop_notice(self):
        from cooke.evaluation.blocked_rule import ROBOT_STOPPED_NOTE, robot_stopped

        self.assertEqual(robot_stopped(dict(moving=False), True)["note"], ROBOT_STOPPED_NOTE)
        source = (REPO / "scripts/run/smores/run.py").read_text()
        self.assertIn("robot_stopped(dict(hands=hands, moving=bool(executor.busy)), self.robot_frozen_at is not None)",
                      source)  # fmt: skip


if __name__ == "__main__":
    unittest.main()
