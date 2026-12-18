"""Human assistance must never activate for robot manipulation or fake a pierce."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import mujoco
import numpy as np

from cooke.tasks.fruit_skewer.person_assistance import (
    HumanAxialSupport, axial_support_force,
)
from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import motion_settings


class HumanAssistanceTests(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="stick"><freejoint/><geom type="sphere" size=".01" mass=".01"/></body>
          <body name="piece" pos=".05 0 0"><freejoint/>
            <geom type="sphere" size=".01" mass=".012"/></body>
          </worldbody></mujoco>''')
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.pierced = True
        self.touched = set()
        self.human = SimpleNamespace(attached={'stick': object()}, robot_touched=lambda: self.touched)
        self.scene = SimpleNamespace(model=self.model, data=self.data, skewers=['stick'], items=['stick','piece'],
            body=lambda name: self.model.body(name).id,
            stick=lambda name: (np.zeros(3),np.array([1.,0.,0.]),.1,-.1),
            on=lambda name: ['piece'] if self.pierced else [],
            pierced_by=lambda name: 'stick' if self.pierced else None,
            plug_pose=lambda name: (self.data.xpos[self.model.body(name).id].copy(),np.array([1.,0.,0.])),
            half_len=lambda name:.01)
        self.support = HumanAxialSupport()

    def test_force_is_bounded_and_resists_drift(self):
        self.assertGreater(axial_support_force(.01, -.1, .012, 0), 0)
        self.assertEqual(axial_support_force(100, -100, .012, -9.81), .15)
        self.assertEqual(axial_support_force(-100, 100, .012, 9.81), -.15)

    def test_no_position_or_pierce_mutation_and_no_force_accumulation(self):
        self.support.update(self.scene,self.human)
        adr=int(self.model.joint(1).qposadr[0]);self.data.qpos[adr]-=.01
        mujoco.mj_forward(self.model,self.data)
        qpos=self.data.qpos.copy(); masks=self.model.geom_contype.copy()
        self.support.update(self.scene,self.human); first=self.data.xfrc_applied.copy()
        self.assertGreater(first[self.model.body('piece').id,0],0)
        self.support.update(self.scene,self.human)
        np.testing.assert_allclose(self.data.xfrc_applied,first)
        np.testing.assert_array_equal(self.data.qpos,qpos)
        np.testing.assert_array_equal(self.model.geom_contype,masks)
        self.assertTrue(self.pierced)
        np.testing.assert_array_equal(first[:,1:],0)

    def test_robot_contact_release_regrasp_unpierce_disable_support(self):
        for reason in ('robot_stick','robot_piece','release','regrasp','unpierce'):
            with self.subTest(reason=reason):
                self.setUp();self.support.update(self.scene,self.human)
                if reason=='robot_stick':self.touched.add('stick')
                elif reason=='robot_piece':self.touched.add('piece')
                elif reason=='release':self.human.attached.clear()
                elif reason=='regrasp':self.human.attached['piece']=object()
                else:self.pierced=False
                self.support.update(self.scene,self.human)
                self.assertFalse(self.support.anchors)
                np.testing.assert_array_equal(self.data.xfrc_applied,0)

    def test_partial_insertion_gets_no_support(self):
        self.data.qpos[int(self.model.joint(1).qposadr[0])]=.095
        mujoco.mj_forward(self.model,self.data)
        self.support.update(self.scene,self.human)
        self.assertFalse(self.support.anchors)

    def test_contact_with_robot_link_disables_support_even_without_gripper_report(self):
        model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="stick"><freejoint/><geom size=".01" mass=".01"/></body>
          <body name="piece" pos=".05 0 0"><freejoint/><geom size=".01" mass=".012"/></body>
          <body name="robot_rig"><body name="robot_link" pos=".055 0 0">
            <geom size=".01"/></body></body></worldbody></mujoco>''')
        self.model=model;self.data=mujoco.MjData(model)
        self.scene.model=model;self.scene.data=self.data
        mujoco.mj_forward(model,self.data)
        self.assertGreater(self.data.ncon,0)
        self.assertFalse(self.touched)
        self.support.update(self.scene,self.human)
        self.assertIn('piece',self.support.robot_contacts(self.scene))
        self.assertFalse(self.support.anchors)
        np.testing.assert_array_equal(self.data.xfrc_applied,0)

    def test_existing_external_force_preserved(self):
        self.data.xfrc_applied[self.model.body('piece').id,1]=.07
        self.support.update(self.scene,self.human);self.human.attached.clear()
        self.support.update(self.scene,self.human)
        self.assertEqual(self.data.xfrc_applied[self.model.body('piece').id,1],.07)

    def test_support_counteracts_gravity_along_tilted_axis_in_physics(self):
        axis=np.array([np.cos(np.deg2rad(10)),0.,np.sin(np.deg2rad(10))])
        self.scene.stick=lambda name:(np.zeros(3),axis,.1,-.1)
        stick=self.model.body('stick').id
        self.data.xfrc_applied[stick,:3]=-self.model.body_mass[stick]*self.model.opt.gravity
        start=float(self.scene.plug_pose('piece')[0] @ axis)
        for _ in range(250):
            self.support.update(self.scene,self.human)
            mujoco.mj_step(self.model,self.data)
        supported=float(self.scene.plug_pose('piece')[0] @ axis)
        self.assertLess(abs(supported-start),.002)
        self.assertGreater(self.support.stats['force_samples'],200)
        self.assertLess(self.data.xpos[self.model.body('piece').id,2],-.5)

    def test_pose_assistance_relaxes_preference_not_reach_error(self):
        with patch.object(motion_settings,'ASSIST_POSE',False):
            self.assertFalse(fs.natural_pose(.003,25.,(-8.,24.5)))
        with patch.object(motion_settings,'ASSIST_POSE',True):
            self.assertTrue(fs.natural_pose(.003,25.,(-8.,24.5)))
            self.assertFalse(fs.natural_pose(.005,25.,(-8.,24.5)))
            self.assertFalse(fs.natural_pose(.003,27.,(-8.,24.5)))


if __name__=='__main__':unittest.main()
