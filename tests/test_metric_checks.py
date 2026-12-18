"""The idle-robot H+R baseline (HRC_IDLE_ROBOT): the idle ladder robot and its episode record.

The metric-check study switches (HRC_CHECK_* and their Fruit aliases) and their tests are not part of this
repository.
"""
import os
import unittest
from unittest import mock

from cooke.evaluation import metric_checks as mc


class MetricChecksTests(unittest.TestCase):
    def test_unset_means_off(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(mc.idle_robot())
            self.assertEqual(mc.standin_plan(), "")
            self.assertEqual(mc.ladder_moves(), [])

    def test_ladder_plan_parsing(self):
        self.assertEqual(mc.ladder_moves("a>b, c>d"), [("a", "b"), ("c", "d")])
        self.assertEqual(mc.ladder_moves("idle"), [])
        self.assertEqual(mc.ladder_moves(""), [])


class IdleRobotTests(unittest.TestCase):
    def test_idle_robot_means_the_idle_ladder(self):
        with mock.patch.dict(os.environ, {"HRC_IDLE_ROBOT": "1"}, clear=True):
            self.assertTrue(mc.idle_robot())
            self.assertEqual(mc.standin_plan(), "idle")
            self.assertEqual(mc.ladder_moves(), [])
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(mc.idle_robot())

    def test_idle_stand_in_gives_up_at_once(self):
        from cooke.robot import model_robot_eef as me

        original = getattr(me, "_LADDER_BASE", me.StandIn)
        try:
            with mock.patch.dict(os.environ, {"HRC_IDLE_ROBOT": "1"}, clear=True):
                from cooke.robot.model_robot_providers import ScriptedProvider

                provider = ScriptedProvider()
                args, _ = provider.decide("", "", [], {})
                self.assertEqual(args["tool"], "give_up")
                self.assertEqual(provider.metadata["model"], "scripted-standin-ladder")
        finally:
            me.StandIn = original

    def test_idle_ladder_records_what_the_runners_write(self):
        """standin_ladder of an idle run (hybrid_run, pair_run, S'mores: ladder_record; Fruit, Cleanup: ladder_report)."""
        from cooke.robot import model_robot_eef as me

        original = getattr(me, "_LADDER_BASE", me.StandIn)
        try:
            mc.LADDERS.clear()
            mc.LADDER.clear()
            with mock.patch.dict(os.environ, {"HRC_IDLE_ROBOT": "1"}, clear=True):
                from cooke.robot.model_robot_providers import ScriptedProvider

                provider = ScriptedProvider()
                provider.privileged = dict(items={"plate": [0, 0, 0]}, values={"left": dict(x=0.1, y=0.2, z=1.0)})
                args, _ = provider.decide("", "", [], {})
                self.assertEqual(args["give_up"]["reason"], "scripted ladder: idle")
                self.assertEqual(mc.ladder_record(), dict(plan="idle", done=[], home=True, went_home=[]))
                self.assertEqual(mc.ladder_report(),
                                 dict(plan="idle", done=[], home=False, missing=[], home_results=[]))  # fmt: skip
            with mock.patch.dict(os.environ, {}, clear=True):
                mc.LADDERS.clear()
                self.assertIsNone(mc.ladder_record())
        finally:
            me.StandIn = original
            me._LADDER_BASE = original
            mc.LADDERS.clear()
            mc.LADDER.clear()


if __name__ == "__main__":
    unittest.main()
