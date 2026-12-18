"""Measured geometry must distinguish axial sliding from lateral insertion error."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from scripts.run.fruit_skewer.piece_coverage import thread_observation, fs


class ThreadObservationTests(unittest.TestCase):
    def test_observation_reports_gap_and_independent_loaded_piece_sliding(self):
        points = {'kiwi_2': np.array([.216, .003, 0.]), 'kiwi_4': np.array([.05, 0., 0.])}
        scene = SimpleNamespace(pieces=points, skewers={'skewer_3'},
                                stick=lambda n: (np.zeros(3), np.array([1., 0., 0.]), .2, -.1),
                                plug_pose=lambda n: (points[n], np.array([1., 0., 0.])),
                                half_len=lambda n: .01, on=lambda n: ['kiwi_4'])
        info = dict(item='kiwi_2', skewer='skewer_3')
        with patch.object(fs, 'held_skewer', return_value=('skewer_3', 'l')), \
                patch.object(fs, 'measured_pinch', return_value=np.array([-.02, 0., 0.])):
            before = thread_observation(scene, None, info)
            points['kiwi_4'] = np.array([.04, 0., 0.])
            after = thread_observation(scene, None, info)
        self.assertAlmostEqual(before['lateral_mm'], 3.)
        self.assertAlmostEqual(before['axial_gap_mm'], 6.)
        self.assertAlmostEqual(before['loaded'][0]['axial_from_grip_mm'], 70.)
        self.assertAlmostEqual(after['loaded'][0]['axial_from_grip_mm'], 60.)
        np.testing.assert_array_equal(points['kiwi_2'], [.216, .003, 0.])

    def test_non_threading_action_has_no_geometry(self):
        scene = SimpleNamespace(pieces={'kiwi_1'}, skewers={'skewer_3'})
        self.assertIsNone(thread_observation(scene, None, {'item': 'skewer_3'}))


if __name__ == '__main__':
    unittest.main()
