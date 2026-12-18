"""Helpers kept in one place (they were copied in several runners): each keeps the value or the behaviour
every former copy had. Values are the literals the copies held."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[1]


class SyncWorkerTest(unittest.TestCase):
    def test_keeps_the_result_and_every_exception_in_the_future(self):
        from cooke.robot.model_robot import SyncWorker

        class Stop(BaseException):
            pass

        def stop():
            raise Stop()

        worker = SyncWorker()
        self.assertEqual(worker.submit(lambda a, b=0: a + b, 2, b=3).result(), 5)
        self.assertIsInstance(worker.submit(lambda: 1 / 0).exception(), ZeroDivisionError)
        self.assertIsInstance(worker.submit(stop).exception(), Stop)

    def test_cleanup_runner_name_is_the_shared_class(self):
        sys.path.insert(0, str(REPO / "scripts/run/cleanup"))
        sys.path.insert(0, str(REPO / "scripts/run"))
        import cleanup_collab as runner

        from cooke.robot import model_robot

        self.assertIs(runner.SyncWorker, model_robot.SyncWorker)


class ConstantsTest(unittest.TestCase):
    def test_control_tick(self):
        from cooke.robot import kitchen_dual_arm
        from cooke.runtime import shared_physics

        for value in (shared_physics.CONTROL_DT, kitchen_dual_arm.CONTROL_DT):
            self.assertEqual((type(value), value), (float, 0.01))

    def test_cleanup_tick_and_runner_constants(self):
        sys.path.insert(0, str(REPO / "scripts/run/cleanup"))
        sys.path.insert(0, str(REPO / "scripts/run"))
        import cleanup_collab as runner
        import cleanup_common

        self.assertEqual((type(cleanup_common.TICK), cleanup_common.TICK), (float, 0.01))
        self.assertEqual((runner.DECIDE_S, runner.KNOCK_M), (0.25, 0.03))
        self.assertEqual(runner.COLLAB_CAMERA, ((0.62, 0.0, 0.0), 2.0, 90.0, -45.0))
        self.assertEqual(runner.SUCCESS_HOLD_S, 1.0)

    def test_texts(self):
        from cooke.robot import model_robot_providers as mrp
        from cooke.runtime import talk_channel

        self.assertEqual(mrp.IMAGE_OMITTED, "[earlier camera image omitted to save context]")
        self.assertEqual(
            "\n" + talk_channel.ROBOT_NO_DIALOGUE,
            "\nCommunication is disabled. You and the person both receive the full recipe. Use the supplied action "
            "schema and visual observations to coordinate.",
        )


class RobotSetupTest(unittest.TestCase):
    def test_graspable_bodies_are_free_top_level_bodies_with_the_prefix(self):
        import mujoco

        from cooke.robot.model_robot import robot_graspable_bodies

        model = mujoco.MjModel.from_xml_string(
            "<mujoco><worldbody>"
            '<body name="prop_a"><freejoint/><geom size="0.01"/></body>'
            '<body name="prop_fixed"><geom size="0.01"/></body>'
            '<body name="other"><freejoint/><geom size="0.01"/></body>'
            '<body name="prop_two"><joint type="hinge"/><joint type="slide"/><geom size="0.01"/></body>'
            '<body name="holder"><geom size="0.01"/>'
            '<body name="prop_child"><joint type="hinge"/><geom size="0.01"/></body></body>'
            '<body name="prop_b"><freejoint/><geom size="0.01"/></body>'
            "</worldbody></mujoco>"
        )
        self.assertEqual(robot_graspable_bodies(model, "prop_"), ("prop_a", "prop_b"))

    def test_layout_camera_pose(self):
        import mujoco
        import numpy as np

        from cooke.robot.model_robot_eef import layout_camera_pose

        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body name="hri_kitchen" pos="1 0 0"><geom size="0.01"/></body></worldbody></mujoco>'
        )
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        with tempfile.TemporaryDirectory() as folder:
            layout = Path(folder) / "layout.yaml"
            layout.write_text("cameras:\n  camera_3: {pos: [1, 0, 1], target: [0, 0, 1]}\n  wide: {pos: [0, 0, 1], "
                              "target: [0, 1, 1], fov: 80}\n")
            eye, forward, up, fov = layout_camera_pose(model, data, layout, "camera_3")
            np.testing.assert_allclose(eye, [2.0, 0.0, 1.0])
            np.testing.assert_allclose(forward, [-1.0, 0.0, 0.0])
            np.testing.assert_allclose(up, [0.0, 0.0, 1.0], atol=1e-12)
            self.assertEqual(fov, 60.0)
            self.assertEqual(layout_camera_pose(model, data, layout, "wide")[3], 80.0)


class LauncherHelpersTest(unittest.TestCase):
    def test_cleanup_standin_switch(self):
        from scripts.run.cleanup import benchmark

        for env, expect in (({"HRC_REHEARSAL": "1"}, ("scripted", True)),
                            ({"HRC_IDLE_ROBOT": "1"}, ("scripted", None)),
                            ({"HRC_REHEARSAL": "1", "HRC_IDLE_ROBOT": "1"}, ("scripted", True)),
                            ({}, ("gemini-openrouter", None))):  # fmt: skip
            args = SimpleNamespace(robot_model="gemini-openrouter", human_rehearsal=None)
            with mock.patch.dict(os.environ, env, clear=True):
                benchmark._standin_switch(args)
            self.assertEqual((args.robot_model, args.human_rehearsal), expect, env)

    def test_fruit_profile_flags_replace_inherited_fruit_settings(self):
        from scripts.run.fruit_skewer import campaign as fruit_campaign

        with mock.patch.dict(os.environ, {"FRUIT_A": "1", "FRUIT_B": "2", "OTHER": "x"}, clear=True):
            fruit_campaign._use_profile_flags({"FRUIT_B": "3", "FRUIT_SCENARIO": "s.yaml"})
            self.assertEqual(dict(os.environ), {"OTHER": "x", "FRUIT_B": "3", "FRUIT_SCENARIO": "s.yaml"})


if __name__ == "__main__":
    unittest.main()
