"""Appliance occupancy and heating share a bounded 3D fixture volume."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from cooke.kitchen.effects.toast import ToastEffect, toaster_contains
from cooke.human import human_skills as sk
from cooke.human import skill_geometry
from cooke.tasks.state_base import StateBase


class ToastVolumeTest(unittest.TestCase):
    def test_insertion_accuracy_reaches_position_and_orientation_together(self):
        from scipy.spatial.transform import Rotation
        from cooke.human.scripted_human import PickPlaceBody

        body = PickPlaceBody(np.array([0.0, 0.0, 0.95]), 0.0, None, [])
        from cooke.human.natural_human import cap_posture

        cap_posture(body.ik, capped_for=lambda side: False)
        point = body.pinch("r") + np.array([0.02, -0.01, 0.01])
        rotation = body.hand_rotation("r").copy()
        body.grasp_frame = lambda side, goal: (rotation, body.ik.hands[side].at(0.0)[0])
        for _ in range(20):
            body.solve(
                {"r": point}, rotations=("r",), accuracy={"r": dict(position_m=0.002, rotation_rad=np.radians(1))}
            )
        self.assertLess(np.linalg.norm(body.pinch("r") - point), 0.002)
        self.assertLess(Rotation.from_matrix(body.hand_rotation("r") @ rotation.T).magnitude(), np.radians(1))

    def test_slot_axis_uses_the_world_horizontal_long_edge(self):
        import mujoco

        for root_quat, carriage_quat, size, expected in (
            ("1 0 0 0", "1 0 0 0", "0.065 0.013 0.002", [1, 0]),
            ("0.70710678 0 0 0.70710678", "-0.5 -0.5 0.5 0.5", "0.013 0.002 0.065", [0, 1]),
        ):
            with self.subTest(size=size):
                model = mujoco.MjModel.from_xml_string(f"""
                    <mujoco><worldbody><body name="t" quat="{root_quat}">
                    <body name="carriage" quat="{carriage_quat}">
                    <joint type="slide" axis="0 1 0"/>
                    <geom name="carriage_plate" type="box" size="{size}"/>
                    </body></body></worldbody></mujoco>
                """)
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                scene = NS(model=model, data=data, toaster="t", body=lambda _: model.body("t").id)
                (slot,) = sk.toaster_slots(scene)
                self.assertAlmostEqual(abs(float(slot["axis"] @ expected)), 1.0)
                self.assertAlmostEqual(slot["floor"], 0.002)

    def setUp(self):
        self.points = np.array([[-0.1, 0, 0.05], [-0.1, 0, 0.4], [-0.1, 0, -0.4], [0.1, 0, 0.05]])
        self.data = NS(
            xpos=np.array([[0.0, 0, 0], [5.0, 5, 0]]),
            xmat=np.tile(np.eye(3).ravel(), (2, 1)),
            geom_xpos=self.points.copy(),
        )
        self.groups = [
            NS(tag="a", box=(np.array([-0.2, -0.1, -1.0]), np.array([0.0, 0.1, 1.0]))),
            NS(tag="b", box=(np.array([0.0, -0.1, -1.0]), np.array([0.2, 0.1, 1.0]))),
        ]
        self.fixture = NS(
            root=0,
            name="t",
            any_toasting=True,
            groups=self.groups,
            box=(np.array([-0.2, -0.1, 0.0]), np.array([0.2, 0.1, 0.1])),
            toasting_boxes=lambda: [self.groups[0].box],
        )

    def test_skills_locations_and_heat_exclude_bread_above_and_below(self):
        scene = NS(
            fixtures=NS(fixtures=[self.fixture]),
            toaster="t",
            data=self.data,
            centre=lambda name: self.points[int(name)],
        )
        slots = [dict(centre=np.array([x, 0, 0.0])) for x in (-0.1, 0.1)]
        with patch.object(skill_geometry, "toaster_slots", return_value=slots):
            self.assertEqual([sk.in_toaster(scene, str(i)) for i in range(4)], [True, False, False, True])
        effect = object.__new__(ToastEffect)
        effect.data, effect.toasters = self.data, [self.fixture]
        self.assertEqual(
            [effect._toasting_in({"geoms": [i]}) is not None for i in range(4)], [True, False, False, False]
        )
        engine = object.__new__(StateBase)
        engine.data, engine.items = self.data, [dict(kind="bread") for _ in range(4)]
        engine.model = NS(body_gravcomp=np.zeros(1))
        engine.item_bodies, engine.worktop = np.zeros(4, dtype=int), -2.0
        engine.serving_plate = dict(body=1, radius=0.1, lo=np.array([-0.1, -0.1, 0]), hi=np.array([0.1, 0.1, 0.02]))
        engine.containers = {"toaster": [dict(body=0, label="t/" + g.tag) for g in self.groups]}
        engine._toaster_rules = [("t", self.fixture)]
        self.assertEqual(engine._locations(self.points, [None] * 4), ["toaster:t/a", "table", "table", "toaster:t/b"])

    def test_containment_follows_fixture_translation_rotation_and_active_half(self):
        self.data.xpos[0] = [2, 3, 1]
        rotation = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
        self.data.xmat[0] = rotation.ravel()
        world = self.points @ rotation.T + self.data.xpos[0]
        np.testing.assert_array_equal(
            toaster_contains(self.fixture, self.data, world, half="a"), [True, False, False, False]
        )
        np.testing.assert_array_equal(
            toaster_contains(self.fixture, self.data, world, half="b"), [False, False, False, True]
        )

    def test_upright_bread_outside_observed_rack_is_not_a_rack_pick(self):
        scene = NS(
            engine=NS(state={"where": {"slice": "bread_shelf"}}),
            box=lambda name: (np.zeros(3), np.array([0.1, 0.02, 0.1])),
        )
        self.assertTrue(sk.in_rack(scene, "slice"))
        for location in ("table", "serving_plate", "toaster:t/a", "held:person:l", "fallen"):
            scene.engine.state["where"]["slice"] = location
            self.assertFalse(sk.in_rack(scene, "slice"), location)
        scene.engine.state["where"].clear()
        self.assertFalse(sk.in_rack(scene, "slice"))


if __name__ == "__main__":
    unittest.main()
