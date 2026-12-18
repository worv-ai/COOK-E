"""In-grasp alignment help is bounded, lateral, human-only and never pierces."""
from types import SimpleNamespace
import unittest
import numpy as np
from cooke.tasks.fruit_skewer.person_assistance import HumanTipGuide


class TipGuideTests(unittest.TestCase):
    def fixture(self):
        guide=HumanTipGuide();guide.contact_query.robot_contacts=lambda scene:set()
        human=SimpleNamespace(phase_name='push it onto the tip',robot_touched=lambda:set(),
            attached={'stick':('l',np.zeros(3),np.eye(3)),
                      'fruit':('r',np.zeros(3),np.eye(3))},
            _hand_pose=lambda side:(np.zeros(3),np.eye(3)))
        scene=SimpleNamespace(skewers=['stick'],pieces=['fruit'],on=lambda s:[],
            pierced_by=lambda p:None,
            stick=lambda s:(np.zeros(3),np.array([1.,0.,0.]),.1,-.1),
            half_len=lambda p:.01,
            plug_pose=lambda p:(np.array([.116,.006,0.])+human.attached[p][1],np.array([1.,0.,0.])))
        return guide,scene,human

    def test_lateral_steps_align_without_axial_insertion(self):
        guide,scene,h=self.fixture()
        for _ in range(20):guide.update(scene,h,.01)
        p=h.attached['fruit'][1]
        self.assertAlmostEqual(p[0],0.)
        self.assertAlmostEqual(p[2],0.)
        self.assertLess(abs(.006+p[1]),.00021)
        self.assertLessEqual(guide.stats['max_step_mm'],.50000001)
        self.assertIsNone(scene.pierced_by('fruit'))

    def test_total_shift_capped_even_for_persistent_error(self):
        guide,scene,h=self.fixture()
        scene.plug_pose=lambda p:(np.array([.116,.014,0.]),np.array([1.,0.,0.]))
        for _ in range(1000):guide.update(scene,h,.1)
        self.assertLessEqual(np.linalg.norm(h.attached['fruit'][1]),.01)
        self.assertLessEqual(guide.stats['max_step_mm'],.50000001)

    def test_never_assists_robot_far_target_paused_or_already_pierced(self):
        for mode in ('robot','robot_link','far','paused','pierced','wrong_phase','wrong_hand'):
            guide,scene,h=self.fixture()
            if mode=='robot':h.robot_touched=lambda:{'stick'}
            elif mode=='robot_link':guide.contact_query.robot_contacts=lambda scene:{'fruit'}
            elif mode=='far':scene.plug_pose=lambda p:(np.array([.2,.006,0.]),np.array([1.,0.,0.]))
            elif mode=='paused':h._execution_paused=True
            elif mode=='pierced':scene.pierced_by=lambda p:'stick'
            elif mode=='wrong_phase':h.phase_name='push it down the stick'
            else:h.attached['fruit']=('l',np.zeros(3),np.eye(3))
            guide.update(scene,h,.01)
            np.testing.assert_array_equal(h.attached['fruit'][1],0)
            self.assertEqual(guide.stats['correction_samples'],0)

    def test_adjusted_grasp_does_not_snap_back_after_piercing(self):
        guide,scene,h=self.fixture();guide.update(scene,h,.01)
        shifted=h.attached['fruit'][1].copy();scene.pierced_by=lambda p:'stick'
        guide.update(scene,h,.01)
        np.testing.assert_array_equal(h.attached['fruit'][1],shifted)
        h.attached.pop('fruit');guide.update(scene,h,.01)
        self.assertNotIn('fruit',guide.origins)


if __name__=='__main__':unittest.main()
