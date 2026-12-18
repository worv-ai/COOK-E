import unittest
import mujoco
import numpy as np
from cooke.human.gr1_pick_place.robot_model import SupportRelativePose


class SupportGoalTest(unittest.TestCase):
    def test_moving_support_preserves_relative_goal(self):
        m = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><joint type="slide" axis="0 0 1"/><geom name="support" type="box" size=".1 .1 .01"/></body></worldbody></mujoco>'
        )
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        goal = SupportRelativePose(m, d, "support", [0, 0, 0.05, 1, 0, 0, 0])
        before = d.qpos.copy()
        np.testing.assert_allclose(goal.pose(d), [0, 0, 0.05, 1, 0, 0, 0])
        np.testing.assert_equal(d.qpos, before)
        d.qpos[0] = -0.067
        mujoco.mj_forward(m, d)
        np.testing.assert_allclose(goal.pose(d), [0, 0, -0.017, 1, 0, 0, 0], atol=1e-12)
        np.testing.assert_allclose(d.qpos, [-0.067])

    def test_missing_support_rejected(self):
        m = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
        d = mujoco.MjData(m)
        with self.assertRaises(KeyError):
            SupportRelativePose(m, d, "missing", [0, 0, 0, 1, 0, 0, 0])

    def test_food_stack_reference_tracks_translation_and_rotation(self):
        m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body name="bread"><freejoint/><geom name="bread_surface" type="box" size=".1 .1 .01"/></body>
          <body name="cheese" pos="0 0 .03"><freejoint/><geom name="cheese_surface" type="box" size=".08 .08 .01"/></body>
          <body name="unrelated" pos="1 0 0"><geom name="other_surface" size=".1"/></body>
        </worldbody></mujoco>""")
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        goal = SupportRelativePose(
            m, d, None, [0.05, 0, 0.05, 1, 0, 0, 0], body_name="bread", support_bodies=["bread", "cheese"]
        )
        self.assertEqual(goal.geoms, {m.geom("bread_surface").id, m.geom("cheese_surface").id})
        d.qpos[:7] = [0.1, 0.2, 0, np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
        mujoco.mj_forward(m, d)
        before = d.qpos.copy()
        np.testing.assert_allclose(goal.pose(d)[:3], [0.1, 0.25, 0.05], atol=1e-12)
        np.testing.assert_allclose(np.abs(goal.pose(d)[3:]), [np.sqrt(0.5), 0, 0, np.sqrt(0.5)], atol=1e-12)
        np.testing.assert_array_equal(d.qpos, before)

    def test_only_requested_surface_counts(self):
        from types import SimpleNamespace
        from cooke.evaluation.placement import support_status

        m = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body name="base" pos="10 0 0"><geom size=".01"/></body><body name="fixture"><geom name="selected" type="box" size=".2 .2 .05" pos="0 0 -.05"/><geom name="other" type="box" size=".2 .2 .05" pos="1 0 -.05"/></body><body name="food" pos="0 0 .025"><freejoint/><geom type="box" size=".025 .025 .025" mass=".05"/></body></worldbody></mujoco>'
        )
        d = mujoco.MjData(m)
        for _ in range(200):
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        info = SimpleNamespace(body_id=m.body("food").id)
        self.assertTrue(support_status(m, d, info, required_support_geom=m.geom("selected").id)["supported"])
        self.assertFalse(support_status(m, d, info, required_support_geom=m.geom("other").id)["supported"])
