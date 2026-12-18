"""Profile selection preserves physical interface and image/command calibration."""

import json
import tempfile
import unittest

import numpy as np

from test_model_robot import Rig, FakeCameras, Replies, control_for, HAVE_ARMS
from cooke.robot import model_robot as mr
from cooke.robot.robot_contract import camera_state


@unittest.skipUnless(HAVE_ARMS, "arm assets missing")
class ContractTest(unittest.TestCase):

    def test_camera_center_ray_is_in_the_command_frame(self):
        rig = Rig("yam")
        with tempfile.TemporaryDirectory() as folder:
            control = control_for(rig, provider=Replies([]), folder=folder, robot="yam", cameras=FakeCameras())
            control.render = mr.RobotCameras(rig.controller, rig.model, "yam", control.frame, True)
            control.cameras = control.render.names
            record = camera_state(control, 3.0)
            poses = control.render.poses(rig.model, rig.data)
            self.assertEqual(len(record["cameras"]), 4)
            for name, value in record["cameras"].items():
                eye, forward, _, _ = poses[name]
                p = control.frame.point(eye + np.asarray(forward) * 0.5)
                camera = np.linalg.inv(value["T_command_camera"]) @ np.r_[p, 1]
                pixel = np.asarray(value["K"]) @ camera[:3]
                np.testing.assert_allclose(pixel[:2] / pixel[2], [320, 240], atol=0.002)
            json.dumps(record)
