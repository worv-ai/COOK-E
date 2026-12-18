"""Regression for thin food on a sloped support: contact normals, not centre z."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import mujoco
from cooke.evaluation.placement import supported_bodies
from cooke.evaluation.stability import PoseWindow


class SupportDirectionTest(unittest.TestCase):
    def scene(self, reverse=False, depth=-0.0003, speed=0, load=0.1, require_settled=True):
        model = SimpleNamespace(
            body_rootid=np.arange(3),
            geom_bodyid=np.arange(3),
            body_subtreemass=np.array([0.0, 0.001, 0.001]),
            opt=SimpleNamespace(gravity=[0, 0, -9.81]),
            body=lambda i: SimpleNamespace(name=str(i)),
            geom=lambda i: SimpleNamespace(name=str(i)),
        )
        centres = {1: np.array([0, 0, 0.024378]), 2: np.array([0, 0, 0.024263])}
        a, b, n = (1, 2, 1) if reverse else (2, 1, -1)
        contacts = [
            SimpleNamespace(geom1=0, geom2=1, dist=-0.0001, frame=np.array([0, 0, 1])),
            SimpleNamespace(geom1=a, geom2=b, dist=depth, frame=np.array([0, 0, n])),
        ]
        data = SimpleNamespace(xipos=np.zeros((3, 3)), contact=contacts, ncon=2)

        def velocity(m, d, kind, body, out, local):
            out[:] = 0
            if body == 2:
                out[3] = speed

        from cooke.evaluation.physical_state import SupportContact

        measured = [
            SupportContact(c.geom1, c.geom2, c.geom1, c.geom2, c.dist, float(c.frame[2]), float(c.frame[2]) * load)
            for c in contacts
        ]
        history = PoseWindow()
        data.xpos, data.xquat = np.zeros((3, 3)), np.tile([1.0, 0.0, 0.0, 0.0], (3, 1))
        for t in np.linspace(0, 0.5, 11):
            data.time = float(t)
            data.xpos[2, 0] = speed * t
            for body in range(3):
                history.stable(data, body)
        with (
            patch("mujoco.mj_objectVelocity", side_effect=velocity),
            patch("cooke.evaluation.placement.read_contacts", return_value=measured),
        ):
            return supported_bodies(model, data, 0, centres, require_settled=require_settled, history=history)

    def test_sloped_support_both_geom_orders(self):
        self.assertEqual(self.scene(), {1, 2})
        self.assertEqual(self.scene(reverse=True), {1, 2})

    def test_deep_penetration_still_rejected(self):
        self.assertNotIn(2, self.scene(depth=-0.004))

    def test_moving_food_still_rejected(self):
        self.assertEqual(self.scene(speed=0.1), {1})

    def test_loaded_contact_keeps_contents_below_static_weight_but_zero_load_does_not(self):
        self.assertEqual(self.scene(load=0.001), set())
        self.assertEqual(self.scene(load=0.001, require_settled=False), {1, 2})
        self.assertEqual(self.scene(load=0, require_settled=False), set())
        self.assertNotIn(2, self.scene(depth=-0.004, require_settled=False))


class SupportVelocityFrameTest(unittest.TestCase):
    def test_massless_wrapper_uses_body_origin_velocity(self):
        model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body name="food" pos=".65 .03 .0049"><freejoint/>
            <body><geom type="sphere" size=".005" mass=".006"/></body>
          </body>
        </worldbody></mujoco>
        """)
        data = mujoco.MjData(model)
        food = model.body("food").id
        self.assertEqual(model.body_mass[food], 0)
        model.body_ipos[food] = [0.65, 0.03, 0.005]
        data.qvel[4] = 0.1
        mujoco.mj_forward(model, data)
        centres = {food: data.xpos[food].copy()}
        old_velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, food, old_velocity, 0)
        self.assertGreater(np.linalg.norm(old_velocity[3:]), 0.05)
        history = PoseWindow()
        for t in np.linspace(0, 0.5, 11):
            data.time = float(t)
            for body in (0, food):
                history.stable(data, body)
        self.assertIn(food, supported_bodies(model, data, 0, centres, history=history))
        data.time += 0.01
        data.qpos[0] += 0.01
        mujoco.mj_forward(model, data)
        self.assertNotIn(food, supported_bodies(model, data, 0, centres, history=history))


if __name__ == "__main__":
    unittest.main()
