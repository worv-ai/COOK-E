"""A dish beside the plate is no obstruction (human_recovery.SkillRecovery.clear_of_footprint).

The robot pushed the cheddar dish to the plate's side; its box overlapped the round plate's box corner, so
TakeToastOut was refused with "needs a different manipulation skill" 79 times. Only a dish whose real footprint lies
clear of the item and the destination is dropped; one on the plate is still refused, and food is still cleared."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from cooke.human.human_recovery import SkillRecovery

XML = """
<mujoco><worldbody>
  <body name="plate"><geom type="cylinder" size="0.10 0.01"/></body>
  <body name="bread" pos="0 0.5 0.1"><freejoint/><geom type="box" size="0.05 0.005 0.05"/></body>
  <body name="corner_dish" pos="0.125 0.125 0.03"><freejoint/><geom type="cylinder" size="0.04 0.02"/></body>
  <body name="dish_on_plate" pos="0.06 0 0.03"><freejoint/><geom type="cylinder" size="0.04 0.02"/></body>
</worldbody></mujoco>
"""


def scene_of(names):
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def body(n):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) if n in names else -1

    def geoms(n):
        return [g for g in range(model.ngeom) if model.geom_bodyid[g] == body(n)]

    def box(n):
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        pts = np.vstack([(model.geom_aabb[g][:3] + corners * model.geom_aabb[g][3:]) @ data.geom_xmat[g].reshape(3, 3).T
                         + data.geom_xpos[g] for g in geoms(n)])  # fmt: skip
        return pts.min(0), pts.max(0)

    s = NS(model=model, data=data, body=body, geoms=geoms, box=box, in_play=lambda n: body(n) >= 0,
           items={"bread": dict(kind="bread"), "plate": dict(kind=None)}, reserved_items=set(), board="plate",
           plate="plate", finger_touch=lambda n: False, engine=NS(state={"holders": {}, "sandwich": {}}))  # fmt: skip
    s.top = lambda n: float(s.box(n)[1][2])
    s.centre = lambda n: sum(s.box(n)) / 2
    return s


def recovery(dish):
    scene = scene_of({"plate", "bread", dish})
    h = NS(attached={}, queue=[], natural=NS(side_for=lambda *a: "r"), objects_h=lambda: {},
           frame=NS(world_point=lambda p: p), body=NS(pinch=lambda side: np.array([0.0, 0.8, 0.1])))  # fmt: skip
    r = SkillRecovery(scene, h, "TakeToastOut", {"item": "bread", "on": "plate", "all_bystanders": {dish: None}},
                      lambda: [])  # fmt: skip
    return r, h


class DishFootprintTest(unittest.TestCase):
    def test_dish_at_the_plates_box_corner_is_not_in_the_way(self):
        r, h = recovery("corner_dish")
        self.assertEqual(r.above("plate", destination=True), ["corner_dish"])
        self.assertTrue(r.clear_of_footprint("corner_dish"))
        with patch.object(SkillRecovery, "available", lambda self, item: None):
            r.inspect(h)
        self.assertEqual(h.allowed, {"bread"})
        self.assertEqual(r.events, [])

    def test_dish_on_the_plate_is_still_refused(self):
        r, h = recovery("dish_on_plate")
        self.assertEqual(r.above("plate", destination=True), ["dish_on_plate"])
        self.assertFalse(r.clear_of_footprint("dish_on_plate"))
        with patch.object(SkillRecovery, "available", lambda self, item: None):
            with self.assertRaisesRegex(ValueError, "different manipulation skill"):
                r.inspect(h)

    def test_food_and_boards_keep_the_clearing(self):
        """A kind the clearing moves aside (bread, cheese, filling, sauce, whole, a movable board) is never dropped,
        wherever it lies: its clearing is the normal path."""
        r, _ = recovery("corner_dish")
        for spec in (dict(kind="sauce"), dict(kind="cheese"), dict(kind="support", movable=True)):
            r.scene.items["corner_dish"] = spec
            self.assertFalse(r.clear_of_footprint("corner_dish"))

    def test_no_geometry_keeps_the_refusal(self):
        r, _ = recovery("corner_dish")
        r.scene = NS(items={})
        self.assertFalse(r.clear_of_footprint("corner_dish"))


if __name__ == "__main__":
    unittest.main()
