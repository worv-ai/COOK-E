"""Post-pierce finger assistance must preserve ownership and reject unsafe motion."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import grasp_search
from cooke.tasks.fruit_skewer import pick_plans


class AssistedFingerTests(unittest.TestCase):
    def fixture(self):
        body=SimpleNamespace(closure={'r':.6},engaged={'r':np.zeros(3)},names=['finger'])
        body.save=lambda:deepcopy((body.closure,body.engaged))
        def restore(saved):body.closure,body.engaged=deepcopy(saved)
        body.restore=restore;body.pinch=lambda side:np.array([body.closure[side],0.,0.])
        body.joints=lambda:np.array([body.closure['r']])
        body.ik=SimpleNamespace(m=None,d=None,set_fingers=lambda side,pose:None)
        pinch=SimpleNamespace(at=lambda closure:(np.array([closure*.01,0.,0.]),None,None))
        human=SimpleNamespace(body=body,attached={'banana_3':object(),'skewer_3':object()},
            natural=SimpleNamespace(index_pinches={'r':pinch},
                bowl_grasps={'r':(np.eye(3),.6)},finger_pose=lambda side:body.closure[side]))
        human.natural._set_pending=lambda stances,step,frames:None
        human.natural.stance=lambda:np.zeros(3)
        human.finger_assistance_contacts=SimpleNamespace(robot_contacts=lambda scene:set())
        scene=SimpleNamespace(pierced_by=lambda p:'skewer_3',robot_touched=lambda:set(),
            on=lambda s:['banana_4','banana_3'],
            stick=lambda s:(np.zeros(3),np.array([1.,0.,0.]),.2,-.1),
            plug_pose=lambda p:(np.array([.17,0.,0.]),np.array([1.,0.,0.])))
        return scene,human

    def run_helper(self,scene,human,transition=5.,gap=None):
        class Query:
            def __init__(self,*args):pass
            def gap(self,p,at,r,c,**kwargs):return gap(c) if gap else (.005 if c>.7 else -.001)
            def trajectory_gap(self,*args,**kwargs):return {'gap_mm':transition}
        info={}
        with patch('cooke.tasks.fruit_skewer.grasp_clearance.PinchClearance',Query), \
             patch.object(grasp_search,'actual_wrist',return_value=np.eye(3)), \
             patch.object(grasp_search,'measured_pinch',return_value=np.zeros(3)), \
             patch.object(pick_plans,'slot_centre',return_value=.1), \
             patch.object(fs.mujoco,'mj_kinematics'):
            frames=fs.assisted_thread_fingers(scene,human,'r','banana_3','skewer_3',info)
        return frames,info

    def test_clearer_fingers_use_smooth_frames_without_releasing(self):
        scene,h=self.fixture();attached=dict(h.attached)
        frames,info=self.run_helper(scene,h)
        self.assertEqual(len(frames),40)
        self.assertAlmostEqual(h.body.closure['r'],.75)
        self.assertEqual(h.attached,attached)
        self.assertTrue(all(a[0]<=b[0] for a,b in zip(frames,frames[1:])))
        np.testing.assert_allclose(h.body.engaged['r'],h.body.pinch('r'))
        self.assertEqual(info['assisted_finger_closure']['before'],.6)

    def test_unsafe_transition_restores_closure_and_target(self):
        scene,h=self.fixture();saved=h.body.save()
        frames,info=self.run_helper(scene,h,transition=-.2)
        self.assertEqual(frames,[])
        self.assertEqual(h.body.closure,saved[0])
        np.testing.assert_array_equal(h.body.engaged['r'],saved[1]['r'])
        self.assertNotIn('assisted_finger_closure',info)

    def test_does_not_reshape_when_current_closure_is_already_best(self):
        scene,h=self.fixture()
        frames,info=self.run_helper(scene,h,gap=lambda c:.005 if c==.6 else -.001)
        self.assertEqual(frames,[])
        self.assertEqual(h.body.closure['r'],.6)

    def test_requires_physical_pierce_and_exclusive_human_ownership(self):
        for mode in ('unpierced','robot','robot_link','released'):
            scene,h=self.fixture()
            if mode=='unpierced':scene.pierced_by=lambda p:None
            elif mode=='robot':scene.robot_touched=lambda:{'banana_4'}
            elif mode=='robot_link':h.finger_assistance_contacts.robot_contacts=lambda scene:{'banana_4'}
            else:h.attached.pop('skewer_3')
            self.assertEqual(self.run_helper(scene,h)[0],[])


if __name__=='__main__':unittest.main()
