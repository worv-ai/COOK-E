"""S'mores human joint targets in a short excursion outside a joint's range are clipped onto it, not an
episode-ending error (recorded runs: r_shoulder_roll from 0.00033 up to 0.083 rad over; torso_waist_yaw
from 1.05031 up to 0.068 rad over). Each excursion is recorded once when it ends."""
import unittest

import mujoco

from cooke.tasks.smores.motion import JOINT_RANGE_ERROR_RAD, HumanJointTrajectory

XML = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="base">
      <joint name="torso_waist_yaw" type="hinge" axis="0 0 1" range="-1.05 1.05" limited="true"/>
      <geom type="sphere" size="0.05"/>
      <body name="arm">
        <joint name="r_shoulder_roll" type="hinge" axis="1 0 0" range="-3.0 0.0" limited="true"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


class JointRangeClip(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.pose = HumanJointTrajectory(self.model, mujoco.MjData(self.model))

    def commanded(self, name):
        adr = int(self.model.jnt_qposadr[self.model.joint(name).id])
        return next(value for address, _, value, _ in self.pose.commands if address == adr)

    def test_logged_excursion_is_clipped_and_recorded_once(self):
        for t, value in ((98.7470, 0.00033233656193161834), (98.7475, 0.0827), (98.7480, 0.00010), (98.7485, -0.2)):
            self.pose.prepare({"r_shoulder_roll": value}, t)
            self.assertLessEqual(self.commanded("r_shoulder_roll"), 0.0)
        self.assertEqual(len(self.pose.excursions), 1)
        row = self.pose.excursions[0]
        self.assertEqual(row["joint"], "r_shoulder_roll")
        self.assertAlmostEqual(row["max_over_rad"], 0.0827)
        self.assertAlmostEqual(row["start_s"], 98.747)
        self.assertAlmostEqual(row["duration_s"], 0.0005)

    def test_recorded_torso_yaw_value_is_clipped(self):
        self.pose.prepare({"torso_waist_yaw": 1.0503102257191932}, 0.0)
        self.assertEqual(self.commanded("torso_waist_yaw"), 1.05)

    def test_inside_and_below_old_bound_unchanged(self):
        self.pose.prepare({"torso_waist_yaw": 0.3, "r_shoulder_roll": 0.00005}, 0.0)
        self.assertEqual(self.commanded("torso_waist_yaw"), 0.3)
        self.assertEqual(self.commanded("r_shoulder_roll"), 0.0)
        self.assertFalse(getattr(self.pose, "excursions", []))

    def test_far_outside_still_an_error(self):
        with self.assertRaisesRegex(ValueError, "human joint range exceeded"):
            self.pose.prepare({"torso_waist_yaw": 1.05 + 1.5 * JOINT_RANGE_ERROR_RAD}, 0.0)


if __name__ == "__main__":
    unittest.main()
