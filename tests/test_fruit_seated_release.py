"""Early release needs physical piercing, slot arrival and alignment together."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import pick_plans


class SeatedReleaseTests(unittest.TestCase):
    def observation(self, remaining=.002, lateral=.001, pierced='skewer_3', tip=.2):
        scene = SimpleNamespace(
            stick=lambda name: (np.zeros(3), np.array([1., 0., 0.]), tip, -.1),
            plug_pose=lambda piece: (np.array([.05 + remaining, lateral, 0.]), np.array([1., 0., 0.])),
            half_len=lambda piece: .01, pierced_by=lambda piece: pierced)
        with patch.object(pick_plans, 'slot_centre', return_value=.05):
            return fs.seating_observation(scene, 'skewer_3', 'kiwi_3', np.zeros(3))

    def test_reached_slot_and_existing_line_tolerance_allow_release(self):
        result = self.observation()
        self.assertTrue(result['ready'])
        self.assertAlmostEqual(result['remaining_mm'], 2.)
        self.assertAlmostEqual(result['lateral_mm'], 1.)
        self.assertGreater(result['tip_margin_mm'], 0.)

    def test_not_pierced_or_wrong_skewer_never_finishes_loading(self):
        for pierced in (None, 'skewer_1'):
            self.assertFalse(self.observation(pierced=pierced)['ready'])

    def test_axial_alignment_and_full_tip_insertion_are_independent(self):
        for kwargs in ({'remaining': .005}, {'remaining': -.005},
                       {'lateral': .0013}, {'tip': .055}):
            with self.subTest(kwargs=kwargs):
                self.assertFalse(self.observation(**kwargs)['ready'])


if __name__ == '__main__':
    unittest.main()
