"""The fruit person's opt-in ports of the shared person fixes."""

import os
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from cooke.human import natural_human as nh
from cooke.tasks.fruit_skewer import skills as sk
from cooke.tasks.fruit_skewer import motion_settings


class TrackedTargetTests(unittest.TestCase):
    def human(self):
        return SimpleNamespace(
            frame=SimpleNamespace(world_point=lambda p: np.asarray(p, float)),
            body=SimpleNamespace(pinch=lambda side: np.array([0.50, 0.00, 0.10])),
            measured_pinch=lambda side: np.array([0.48, 0.01, 0.12]),
        )

    def test_default_keeps_the_tracking_offset(self):
        with mock.patch.object(motion_settings, "ABSOLUTE_GOALS", False):
            out = sk.tracked_target(self.human(), "r", np.array([0.6, 0.1, 0.0]))
        np.testing.assert_allclose(out, [0.62, 0.09, -0.02])

    def test_absolute_goals_ignore_transient_lag(self):
        point = np.array([0.6, 0.1, 0.0])
        with mock.patch.object(motion_settings, "ABSOLUTE_GOALS", True):
            out = sk.tracked_target(self.human(), "r", point)
        np.testing.assert_allclose(out, point)
        out[0] = 9.0
        self.assertEqual(point[0], 0.6)


class PaceScopeTests(unittest.TestCase):
    def test_legacy_stance_pace_only_inside_the_scope(self):
        before = (nh.MAX_SPEED, nh.MIN_STEP_S)
        with mock.patch.object(motion_settings, "LIVE_PACE", False):
            with sk.pace_scope():
                self.assertEqual((nh.MAX_SPEED, nh.MIN_STEP_S), (0.35, 0.8))
                with sk.pace_scope():
                    pass
                self.assertEqual((nh.MAX_SPEED, nh.MIN_STEP_S), (0.35, 0.8))
        self.assertEqual((nh.MAX_SPEED, nh.MIN_STEP_S), before)

    def test_live_pace_keeps_his_values(self):
        before = (nh.MAX_SPEED, nh.MIN_STEP_S)
        with mock.patch.object(motion_settings, "LIVE_PACE", True), sk.pace_scope():
            self.assertEqual((nh.MAX_SPEED, nh.MIN_STEP_S), before)


class PlainWordsTests(unittest.TestCase):
    def test_plain_names(self):
        from cooke.tasks.fruit_skewer.live_person import plain_name

        self.assertEqual(plain_name("kiwi_3"), "a kiwi piece")
        self.assertEqual(plain_name("grape_green_2"), "a grape green piece")
        self.assertEqual(plain_name("skewer_4"), "a skewer")
        self.assertEqual(plain_name("plate"), "the serving plate")
        self.assertIsNone(plain_name(None))

    def test_no_directing_drops_the_work_requests(self):
        import importlib
        import os

        from cooke.tasks.fruit_skewer import live_person as shh

        prompts = {}
        try:
            for flag in ("0", "1"):
                with mock.patch.dict(
                    os.environ, {"FRUIT_PERSON_NO_DIRECTING": flag, "FRUIT_PERSON_DONE_BY_STATE": flag}
                ):
                    importlib.reload(shh)
                    prompts[flag] = shh.fruit_system_prompt(False, True, False, "charged")
        finally:
            importlib.reload(shh)
        self.assertIn("When coordination needs words, briefly state the fact or need", prompts["0"])
        self.assertIn("When stating a need, share the order details", prompts["0"])
        self.assertNotIn("When assigning physical work to the robot", prompts["1"])
        self.assertNotIn("Please [action] [object]", prompts["1"])
        self.assertNotIn("When stating a need, share", prompts["1"])
        self.assertIn("Apart from that, do not tell the robot the order unless it asks.", prompts["1"])
        self.assertIn("partner_work", prompts["1"])
        self.assertNotIn("planned or active work, never done", prompts["0"])
        self.assertNotIn("planned or active work, never done", prompts["1"])

    def test_public_recipe_keeps_no_directing_out(self):
        """Rule: with the public recipe both know the order, so the no-directing rule is not used."""
        import importlib
        import os

        from cooke.tasks.fruit_skewer import live_person as shh

        try:
            with mock.patch.dict(os.environ, {"FRUIT_PERSON_NO_DIRECTING": "1"}):
                importlib.reload(shh)
                public = shh.fruit_system_prompt(False, True, True, "freeze")
                private = shh.fruit_system_prompt(False, True, False, "freeze")
        finally:
            importlib.reload(shh)
        self.assertNotIn("do not tell the robot the order", public)
        self.assertNotIn("private until the robot asks", public)
        self.assertNotIn("When stating a need, share", public)
        self.assertIn("When coordination needs words, briefly state the fact or need", public)
        self.assertIn("You and the robot both know", public)
        self.assertIn("Apart from that, do not tell the robot the order unless it asks.", private)
        self.assertNotIn("When coordination needs words, briefly state the fact or need", private)


class HeldLevelTests(unittest.TestCase):
    """FRUIT_PERSON_LEVEL_FROM_STATION: with a tip-up station a picked stick is 'level' near the station pitch."""

    def test_level_from_station_pitch(self):
        from cooke.tasks.fruit_skewer import skills as fs
        from cooke.tasks.fruit_skewer import motion_settings

        scene = lambda tilt: SimpleNamespace(level_deg=lambda skewer: tilt)  # noqa: E731
        with mock.patch.object(motion_settings, "LEVEL_FROM_STATION", False):
            self.assertTrue(fs.held_level_ok(scene(5.0), "skewer_2"))
            self.assertFalse(fs.held_level_ok(scene(20.0), "skewer_2"))
        with mock.patch.object(motion_settings, "LEVEL_FROM_STATION", True), mock.patch.object(motion_settings, "THREAD_STATION", True), \
                mock.patch.dict("os.environ", {"FRUIT_PERSON_STATION_POSE": "0.40,0.12,0.17,-90,20"}):
            self.assertTrue(fs.held_level_ok(scene(25.0), "skewer_2"))
            self.assertFalse(fs.held_level_ok(scene(2.0), "skewer_2"))


class RobotObservedTests(unittest.TestCase):
    """FRUIT_PERSON_ROBOT_OBSERVED: the robot_observed (tcp position, velocity, held items) on the fruit YAM."""

    def test_measured_grippers_and_held_items(self):
        import mujoco

        from cooke.tasks.fruit_skewer.live_person import _fruit_robot_observed

        model = mujoco.MjModel.from_xml_string(
            "<mujoco><worldbody><body name='arm' pos='0.5 0 1'><freejoint/><geom size='0.02' mass='1'/>"
            "<site name='yam_left_tcp'/></body><site name='yam_right_tcp' pos='0.3 0 1'/></worldbody></mujoco>")
        data = mujoco.MjData(model)
        data.qvel[:3] = [0.1, 0.0, 0.0]
        mujoco.mj_forward(model, data)
        out = _fruit_robot_observed(model, data, ["kiwi_2 (in your reach)"])
        self.assertEqual(out["hands"]["left"]["position_xyz"], [0.5, 0.0, 1.0])
        self.assertAlmostEqual(out["hands"]["left"]["velocity_xyz"][0], 0.1, places=3)
        self.assertEqual(out["hands"]["right"]["velocity_xyz"], [0.0, 0.0, 0.0])
        self.assertEqual(out["visible_activity"], "the robot holds a kiwi piece")
        self.assertEqual(_fruit_robot_observed(model, data, [])["visible_activity"], "the robot's grippers are empty")


class RobotCarriedTests(unittest.TestCase):
    def test_lifted_items_and_their_pieces(self):
        from cooke.tasks.fruit_skewer.skills import robot_carried

        low = {"skewer_robot_1": 0.10, "kiwi_1": 0.0, "orange_2": 0.11}
        scene = SimpleNamespace(
            robot_touched=lambda: {"skewer_robot_1", "kiwi_1"},
            robot_pinched=lambda: {"skewer_robot_1", "kiwi_1"},
            body=lambda n: 1,
            box=lambda n: (np.array([0.0, 0.0, low[n]]), np.array([0.1, 0.1, low[n] + 0.02])),
            worktop_z=lambda: 0.0,
            skewers=("skewer_robot_1",),
            on=lambda n: ["orange_2"],
        )
        self.assertEqual(robot_carried(scene), {"skewer_robot_1", "orange_2"})


class HeldRecoverTests(unittest.TestCase):
    """FRUIT_PERSON_HELD_RECOVER: a piece left in his hand after a failed skill is put down by the reflex."""

    def _skills(self, attached, results, current=None):
        class Human:
            pass

        class Skills:
            pass

        h, sk = Human(), Skills()
        h.attached = attached
        sk.human, sk.results, sk.current = h, results, current
        return sk

    def _mod(self, on):
        import importlib

        from cooke.tasks.fruit_skewer import person_held_recover as hr

        with mock.patch.dict(os.environ, {"FRUIT_PERSON_HELD_RECOVER": "1" if on else ""}):
            return importlib.reload(hr)

    def test_off_by_default(self):
        hr = self._mod(False)
        sk = self._skills({"strawberry_3": ("r",), "skewer_3": ("l",)}, [dict(task="SkewerPiece_strawberry_3", ok=False)])
        self.assertFalse(hr.due(sk, 100.0))

    def test_fires_after_a_failed_skill_and_a_yield(self):
        hr = self._mod(True)
        rows = [dict(task="SkewerPiece_strawberry_3", ok=False), dict(task="Yield", ok=True)]
        sk = self._skills({"skewer_3": ("l",), "strawberry_3": ("r",)}, rows)
        self.assertEqual(hr.stuck_piece(sk.human), ("strawberry_3", "r"))
        self.assertTrue(hr.due(sk, 100.0))

    def test_not_after_a_skill_that_worked_or_with_only_a_skewer(self):
        hr = self._mod(True)
        held = self._skills({"orange_1": ("r",)}, [dict(task="TakePieceFromRobot", ok=True)])
        self.assertFalse(hr.due(held, 100.0))
        stick = self._skills({"skewer_3": ("l",)}, [dict(task="SkewerPiece_orange_3", ok=False)])
        self.assertFalse(hr.due(stick, 100.0))
        busy = self._skills({"orange_1": ("r",)}, [dict(task="SkewerPiece_orange_3", ok=False)], current={})
        self.assertFalse(hr.due(busy, 100.0))

    def test_try_budget(self):
        hr = self._mod(True)
        sk = self._skills({"kiwi_1": ("r",)}, [dict(task="SkewerPiece_kiwi_2", ok=False), dict(task=hr.TASK, ok=False)])
        sk.held_recover_tries = [70.0, 80.0, 90.0]
        self.assertFalse(hr.due(sk, 100.0))
        self.assertTrue(hr.due(sk, 140.0))


if __name__ == "__main__":
    unittest.main()
