"""Restoring disabled contacts must not activate interpenetrating geometry."""

import unittest

import mujoco
import numpy as np

from cooke.human.scripted_human import ScriptedPickPlaceHuman
from cooke.human.human_skills import HumanMotionController


class ContactRestoreTest(unittest.TestCase):
    def actor(self, cls):
        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body name="hand" mocap="true"><geom name="hand" type="box" size=".1 .01 .01"/></body>
          <body name="food" pos="0 .015 0"><freejoint/><geom name="food" type="box" size=".1 .01 .01" mass=".1"/></body>
        </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        human = object.__new__(cls)
        human.model, human.data = model, data
        human.hand_geoms = dict(l=np.array([model.geom("hand").id]), r=np.array([], dtype=int))
        human.item_geoms = dict(food=np.array([model.geom("food").id]))
        human.attached, human.pending_restore, human.saved_bits = {}, {}, {}
        human.contacts_off = set()
        human.body = None
        human._disable_contacts("l", "food")
        return human

    def test_expired_deadline_keeps_overlaps_disabled_then_restores_separated_shapes(self):
        for cls in (ScriptedPickPlaceHuman, HumanMotionController):
            with self.subTest(cls=cls):
                human = self.actor(cls)
                human.pending_restore[("l", "food")] = 1.0
                human._restore_contacts(2.0)
                self.assertIn(("l", "food"), human.contacts_off)
                self.assertIn(("l", "food"), human.pending_restore)
                human.data.mocap_pos[0, 1] = -0.015
                mujoco.mj_forward(human.model, human.data)
                self.assertLess(human._clearance("l", "food"), 0)
                human._restore_contacts(2.1)
                self.assertNotIn(("l", "food"), human.contacts_off)
                self.assertEqual(human.saved_bits, {})
                np.testing.assert_array_equal(human.model.geom_contype, [1, 1])
