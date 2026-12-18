"""A valid combined roll/shift must still satisfy both endpoints and peer limits."""
from types import SimpleNamespace
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from cooke.tasks.fruit_skewer import skills as fs


class RollPositionTests(unittest.TestCase):
    def run_probe(self, reject_peer=False, fine_only=False):
        original=np.zeros(3)
        h=SimpleNamespace(body=SimpleNamespace(engaged={'l':original},T=np.eye(4),pinch=lambda side:np.zeros(3)),
                          frame=SimpleNamespace(world_point=lambda p:p,point=lambda p:p,world_rotation=lambda r:r))
        scene=SimpleNamespace(on=lambda n:[])
        query=SimpleNamespace(carried_body_gap=lambda *a,**k:.005)
        def probe(h,side,target,rotation,closure,arm_out,**kwargs):
            angle=np.degrees(np.arctan2(rotation[2,1],rotation[1,1]))
            error=abs(angle-17.5)*2.05 if fine_only else 0.
            arm_out.update(wrist_rotation=Rotation.from_euler('z',error,degrees=True).as_matrix() @ rotation,
                           joints={},peer_miss=.005 if reject_peer else .001)
            combined=rotation[2,1]>.2 and h.body.engaged['l'][0]<-.02
            return .002, 20. if combined else 26.
        trials=[dict(roll_deg=angle,endpoints=[dict(miss_mm=6.,wrist_error_deg=8.,lean_deg=26.)])
                for angle in (15.,-15.,30.)]
        result,diagnostics=fs.probe_rolled_thread_offsets(h,scene,'r',('skewer_3','l'),
            [np.array([.1,0.,0.]),np.array([.2,0.,0.])],np.eye(3),np.array([0.,.01,0.]),
            np.array([1.,0.,0.]),.7,(-8.,24.5),query,probe,trials)
        self.assertIs(h.body.engaged['l'],original)
        return result,diagnostics

    def test_joint_search_finds_pose_that_neither_change_alone_can_reach(self):
        result,diagnostics=self.run_probe()
        self.assertIsNotNone(result)
        self.assertEqual(result[0],15.)
        self.assertLess(result[3][1][0],-.02)
        self.assertFalse(diagnostics[0]['position_trials'][0]['valid'])
        self.assertTrue(diagnostics[0]['valid'])

    def test_small_angle_refinement_meets_original_wrist_limit(self):
        result,diagnostics=self.run_probe(fine_only=True)
        self.assertIsNotNone(result)
        self.assertEqual(result[0],16.25)
        self.assertFalse(any(row['valid'] for row in diagnostics if not row.get('refinement')))
        self.assertTrue(diagnostics[-1]['refinement'])
        self.assertTrue(all(e['wrist_error_deg'] < 5. and e['peer_miss_mm'] < 4.
                            for e in diagnostics[-1]['position_trials'][0]['endpoints']))
        self.assertLessEqual(sum(row.get('refinement',False) for row in diagnostics),6)

    def test_peer_error_still_refuses_and_search_is_bounded(self):
        result,diagnostics=self.run_probe(reject_peer=True)
        self.assertIsNone(result)
        self.assertEqual(len(diagnostics),2)
        self.assertTrue(all(not d['valid'] for d in diagnostics))


if __name__=='__main__':
    unittest.main()
