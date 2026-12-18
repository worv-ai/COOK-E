"""The serve's robot clearance reads the robot where it stands now (fresh Astra seeds 7-8): its boxes were
kept from the person's first serve, when the robot's arm was over the plate, and every later serve was refused."""

import unittest
from types import SimpleNamespace

import mujoco
import numpy as np

from cooke.tasks.fruit_skewer import skills as fs

XML = """<mujoco><worldbody>
  <body name="yam_left_link3" pos="0 0 0.3"><joint name="slide" type="slide" axis="1 0 0"/>
    <geom type="box" size="0.02 0.02 0.02"/></body>
</worldbody></mujoco>"""


class RobotClearanceTests(unittest.TestCase):
    def test_clearance_follows_the_robot(self):
        m = mujoco.MjModel.from_xml_string(XML)
        d = mujoco.MjData(m)
        scene = SimpleNamespace(model=m, data=d)
        a, b = np.array([0.0, 0.0]), np.array([0.0, 0.1])
        mujoco.mj_forward(m, d)
        self.assertAlmostEqual(fs.robot_xy_clearance(scene, a, b), 0.0)
        d.qpos[0], d.time = 0.5, 10.0
        mujoco.mj_forward(m, d)
        self.assertAlmostEqual(fs.robot_xy_clearance(scene, a, b), 0.48, places=6)


if __name__ == "__main__":
    unittest.main()
