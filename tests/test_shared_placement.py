"""Both callers must agree on physical support and preserve simulation state."""

import unittest
from types import SimpleNamespace
import numpy as np
import mujoco
from cooke.evaluation.placement import placement_status, supported_bodies
from cooke.evaluation.stability import StabilityWindow, PoseWindow


class SharedPlacementTest(unittest.TestCase):
    def test_rotation_stability_uses_object_size(self):
        for radius, expected in ((0.015, True), (0.15, False)):
            with self.subTest(radius=radius):
                m = mujoco.MjModel.from_xml_string(
                    f'<mujoco><worldbody><body name="food"><freejoint/>'
                    f'<geom type="sphere" size="{radius}"/></body></worldbody></mujoco>'
                )
                d = mujoco.MjData(m)
                history = PoseWindow(model=m)
                body = m.body("food").id
                for t in np.linspace(0, 0.5, 21):
                    angle = np.deg2rad(3) * t / 0.5
                    d.qpos[3:7] = [np.cos(angle / 2), np.sin(angle / 2), 0, 0]
                    d.time = float(t)
                    mujoco.mj_forward(m, d)
                    stable = history.stable(d, body)
                self.assertEqual(stable, expected)

    def test_pose_window_rejects_excursions_and_allows_resting_jitter(self):
        for excursion, expected in ((0.0001, True), (0.01, False)):
            history = PoseWindow()
            data = SimpleNamespace(time=0.0, xpos=np.zeros((1, 3)), xquat=np.array([[1.0, 0.0, 0.0, 0.0]]))
            for t in np.linspace(0, 0.5, 21):
                data.time = float(t)
                data.xpos[0, 0] = excursion * np.sin(2 * np.pi * t / 0.5)
                stable = history.stable(data, 0)
            self.assertEqual(stable, expected)
            data.time = 0.0
            self.assertFalse(history.stable(data, 0))

    def setUp(self):
        self.m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body name="counter"><geom name="support" type="box" size=".2 .2 .05" pos="0 0 -.05"/></body>
          <geom name="wrong" type="box" size=".2 .2 .05" pos="1 0 -.05"/>
          <body name="food" pos="0 0 .025"><freejoint/>
            <geom type="box" size=".025 .025 .025" mass=".05"/></body>
        </worldbody></mujoco>""")
        self.d = mujoco.MjData(self.m)
        self.history = PoseWindow()
        for _ in range(500):
            mujoco.mj_step(self.m, self.d)
            for body in range(self.m.nbody):
                self.history.stable(self.d, body)
        mujoco.mj_forward(self.m, self.d)
        self.body = self.m.body("food").id
        self.info = SimpleNamespace(body_id=self.body)

    def status(self, geom="support", released=True):
        return placement_status(
            self.m,
            self.d,
            self.info,
            released=released,
            required_support_geoms={self.m.geom(geom).id},
            history=self.history,
        )

    def test_same_support_result_and_read_only(self):
        q = self.d.qpos.copy()
        v = self.d.qvel.copy()
        flags = self.m.opt.disableflags
        self.assertTrue(self.status()["satisfied"])
        self.assertIn(
            self.body,
            supported_bodies(
                self.m, self.d, self.m.body("counter").id, {self.body: self.d.xpos[self.body]}, history=self.history
            ),
        )
        self.assertFalse(self.status("wrong")["satisfied"])
        self.assertFalse(self.status(released=False)["satisfied"])
        self.assertNotIn(
            self.body,
            supported_bodies(
                self.m,
                self.d,
                self.m.body("counter").id,
                {self.body: self.d.xpos[self.body]},
                held={self.body},
                history=self.history,
            ),
        )
        np.testing.assert_array_equal(q, self.d.qpos)
        np.testing.assert_array_equal(v, self.d.qvel)
        self.assertEqual(flags, self.m.opt.disableflags)


    def test_floating_above_support_is_not_placement(self):
        self.d.qpos[2] += 0.1
        mujoco.mj_forward(self.m, self.d)
        self.assertFalse(self.status()["satisfied"])
        self.assertNotIn(
            self.body,
            supported_bodies(
                self.m, self.d, self.m.body("counter").id, {self.body: self.d.xpos[self.body]}, history=self.history
            ),
        )

    def test_supported_moving_food_remains_a_content_but_not_a_placement(self):
        self.d.time += 0.01
        self.d.qpos[0] += 0.004
        self.d.qvel[0] = 0.01
        mujoco.mj_forward(self.m, self.d)
        kwargs = dict(base=self.m.body("counter").id, centres={self.body: self.d.xpos[self.body]}, history=self.history)
        self.assertIn(self.body, supported_bodies(self.m, self.d, **kwargs, require_settled=False))
        self.assertNotIn(self.body, supported_bodies(self.m, self.d, **kwargs))
        self.assertFalse(self.status()["satisfied"])
        self.assertNotIn(self.body, supported_bodies(self.m, self.d, **kwargs, held={self.body}, require_settled=False))
        self.d.qpos[2] += 0.1
        mujoco.mj_forward(self.m, self.d)
        self.assertNotIn(self.body, supported_bodies(self.m, self.d, **kwargs, require_settled=False))

    def test_stability_resets_after_disturbance_and_time_reset(self):
        w = StabilityWindow(0.5)
        self.assertFalse(w.update(0, True))
        self.assertTrue(w.update(0.6, True))
        self.assertFalse(w.update(0.7, False))
        self.assertFalse(w.update(0.8, True))
        self.assertTrue(w.update(1.4, True))
        self.assertFalse(w.update(0, True))


if __name__ == "__main__":
    unittest.main()
