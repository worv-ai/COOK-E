"""Panda camera mounts of the episode cameras on the test-scene Panda (RoboCasa mounts)."""

import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PANDA = ROOT.parent / "mujoco_menagerie/franka_emika_panda/panda.xml"
HAVE = importlib.util.find_spec("mujoco") is not None and importlib.util.find_spec("pyarrow") is not None


@unittest.skipUnless(HAVE and PANDA.exists(), "MuJoCo, pyarrow and Panda assets required")
class LeRobotExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tempfile import TemporaryDirectory
        import xml.etree.ElementTree as ET

        import mujoco

        from cooke.robot.kitchen_panda import add_kitchen_panda

        root = ET.fromstring("""<mujoco><compiler angle="radian" autolimits="true"/>
          <option timestep=".002" integrator="implicitfast"/><asset/><default/><actuator/>
          <worldbody><light pos="0 0 3"/><body name="hri_kitchen" quat="0 0 0 1"/></worldbody></mujoco>""")
        with TemporaryDirectory() as temp:
            layout = Path(temp) / "test.yaml"
            layout.write_text(json.dumps({"hri": {"robot_base_pose": [0, 0, 0, 0]}}))
            cls.home = add_kitchen_panda(root, layout, PANDA)
        cls.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))

    def test_panda_camera_defaults_are_robocasa_mounts(self):
        import mujoco

        from cooke.runtime.episode_cameras import PandaCameras, mounted_camera_poses

        robocasa = {
            "robot0_agentview_left": ((-0.5, 0.35, 1.05), (0.55623853, 0.29935253, -0.37678665, -0.6775092), 60.0),
            "robot0_agentview_right": (
                (-0.5, -0.35, 1.05),
                (0.6775091886520386, 0.3767866790294647, -0.2993525564670563, -0.55623859167099),
                60.0,
            ),
            "robot0_eye_in_hand": ((0.05, 0.0, 0.0), (0.0, 0.707107, 0.707107, 0.0), 75.0),
        }
        cameras = PandaCameras().definitions()
        for name, (pos, quat, fovy) in robocasa.items():
            body, got_pos, got_quat, got_fov = cameras[name]
            self.assertEqual(body, "panda_base" if "agentview" in name else "panda_hand")
            np.testing.assert_allclose(got_pos, pos)
            self.assertAlmostEqual(abs(float(np.dot(got_quat, quat))), 1.0, places=5)
            self.assertEqual(got_fov, fovy)
        settings = PandaCameras(agentview_offset=(-0.4, 0.3, 1.0), agentview_yaw=15, wrist_tilt=20, wrist_fov=90)
        self.assertEqual(PandaCameras.from_dict(settings.to_dict()), settings)
        with self.assertRaises(ValueError):
            PandaCameras(agentview_fov=0)
        data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, data)
        poses = mounted_camera_poses(self.model, data, cameras)
        base = data.xmat[self.model.body("panda_base").id].reshape(3, 3)
        left, right = (base.T @ poses[n][1] for n in ("robot0_agentview_left", "robot0_agentview_right"))
        self.assertLess(left[2], -0.5)
        self.assertLess(left[1], 0)
        self.assertGreater(right[1], 0)
        hand = data.xmat[self.model.body("panda_hand").id].reshape(3, 3)
        np.testing.assert_allclose(hand.T @ poses["robot0_eye_in_hand"][1], [0, 0, 1], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
