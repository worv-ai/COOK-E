"""Extra motion spacing must respect the tip without faking stack compaction."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import motion_settings


class SlotCapacityTests(unittest.TestCase):
    def scene(self, previous=.04):
        return SimpleNamespace(stick=lambda n: (np.zeros(3),np.array([1.,0.,0.]),.103,-.139),
            handle=lambda n: (None,None,.022,None,None), on=lambda n: ['kiwi_3'],
            pieces={'kiwi_1': 'kiwi', 'kiwi_2': 'kiwi', 'kiwi_3': 'kiwi', 'kiwi_4': 'kiwi'},
            half_len=lambda n: .01495,
            plug_pose=lambda n: (np.array([previous,0.,0.]),np.array([1.,0.,0.])))

    def test_fourth_target_fits_when_extra_sweep_space_does_not(self):
        scene=self.scene()
        with patch.object(motion_settings,'NATURAL_SELF_CLEARANCE',True), patch.object(motion_settings,'TIP_CAPACITY_GAP',False):
            old=fs.slot_centre(scene,'skewer_3','kiwi_2')
        with patch.object(motion_settings,'NATURAL_SELF_CLEARANCE',True), patch.object(motion_settings,'TIP_CAPACITY_GAP',True):
            new=fs.slot_centre(scene,'skewer_3','kiwi_2')
        self.assertGreater(old+.01495,.103)
        self.assertLessEqual(new+.01495,.101)
        self.assertGreaterEqual(new-.01495-(.04+.01495),fs.STACK_GAP_M)
        np.testing.assert_array_equal(scene.plug_pose('kiwi_3')[0],[.04,0.,0.])

    def test_four_full_length_pieces_fit_without_sliding_existing_pieces(self):
        scene=self.scene()
        positions={}
        scene.on=lambda n: list(positions)
        scene.plug_pose=lambda n: (np.array([positions[n],0.,0.]),np.array([1.,0.,0.]))
        with patch.object(motion_settings,'NATURAL_SELF_CLEARANCE',True), patch.object(motion_settings,'TIP_CAPACITY_GAP',True):
            for piece in scene.pieces:
                positions[piece]=fs.slot_centre(scene,'skewer_3',piece)
        self.assertLessEqual(max(positions.values())+.01495,.101+1e-12)
        centres=list(positions.values())
        self.assertTrue(all(b-a-2*.01495 >= fs.STACK_GAP_M for a,b in zip(centres,centres[1:])))

    def test_roomy_slot_and_impossible_minimum_are_not_silently_compressed(self):
        with patch.object(motion_settings,'NATURAL_SELF_CLEARANCE',True), patch.object(motion_settings,'TIP_CAPACITY_GAP',True):
            roomy=fs.slot_centre(self.scene(0.),'skewer_3','kiwi_2')
            impossible=fs.slot_centre(self.scene(.07),'skewer_3','kiwi_2')
        self.assertAlmostEqual(roomy,2*.01495+(.103-.002+.065-8*.01495)/3)
        self.assertAlmostEqual(impossible,.07+2*.01495+.013)
        self.assertGreater(impossible+.01495,.103)


if __name__=='__main__':
    unittest.main()
