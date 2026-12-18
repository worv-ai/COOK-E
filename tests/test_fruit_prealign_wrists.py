"""Keep the wrist targets unchanged between safe preparation and first contact."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import grasp_search


class PrealignWristTests(unittest.TestCase):
    def human(self):
        positions={'r':np.array([.1,.2,.3]),'l':np.array([.4,.5,.6])}
        return SimpleNamespace(body=SimpleNamespace(pinch=lambda side:positions[side]),
            frame=SimpleNamespace(point=lambda p:p,world_point=lambda p:p,rotation=lambda r:r),
            natural=SimpleNamespace(bowl_grasps={'r':(np.eye(3),.7),'l':(np.eye(3),.8)}),
            attached={'kiwi_2':('r',),'skewer_3':('l',)},
            phase_name='settle wrists before approaching the tip')

    def test_prepare_holds_both_positions_and_closures_with_fruit_arm_leading(self):
        h=self.human();state={};info={}
        reached={'r':Rotation.from_euler('x',.1).as_matrix(),'l':Rotation.from_euler('y',.2).as_matrix()}
        with patch.object(grasp_search,'actual_wrist',side_effect=lambda h,s:reached[s]):
            targets=fs.insertion_wrist_preparation(h,'r',state,info)
        self.assertEqual(list(targets),['r','l'])
        for side,closure in [('r',.7),('l',.8)]:
            np.testing.assert_allclose(list(targets[side].values()),h.body.pinch(side))
            np.testing.assert_allclose(h.natural.bowl_grasps[side][0],reached[side])
            self.assertEqual(h.natural.bowl_grasps[side][1],closure)
        self.assertEqual(h.attached,{'kiwi_2':('r',),'skewer_3':('l',)})
        self.assertTrue(info['prealigned_wrists'])
        self.assertTrue(fs.guarded_fruit_phase(h))

    def test_first_contact_keeps_prepared_frames_and_retry_can_recapture(self):
        h=self.human();state={};info={};rotation=Rotation.from_euler('z',.2).as_matrix()
        with patch.object(grasp_search,'actual_wrist',return_value=rotation):
            fs.capture_insertion_wrists(h,'r',state,info)
        with patch.object(grasp_search,'actual_wrist',side_effect=AssertionError('must not recapture at contact')):
            fs.capture_insertion_wrists(h,'r',state,info)
        state.pop('pierce_wrist_frames')
        with patch.object(grasp_search,'actual_wrist',return_value=np.eye(3)):
            fs.capture_insertion_wrists(h,'r',state,info)
        np.testing.assert_array_equal(h.natural.bowl_grasps['r'][0],np.eye(3))


if __name__=='__main__':
    unittest.main()
