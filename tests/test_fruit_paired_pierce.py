"""The first-contact move must preserve the fruit arm's alignment demand and lead."""
from types import SimpleNamespace
import unittest

import numpy as np

from cooke.tasks.fruit_skewer.skills import paired_tip_targets


class PairedPierceTests(unittest.TestCase):
    def human(self):
        return SimpleNamespace(
            body=SimpleNamespace(engaged={'r': np.array([.3, .2, .1]), 'l': None},
                                 pinch=lambda side: np.zeros(3)),
            frame=SimpleNamespace(point=lambda p: np.asarray(p) - [1., 0., 0.],
                                  world_point=lambda p: np.asarray(p) + [1., 0., 0.]))

    def test_last_alignment_target_survives_imperfect_reached_pose(self):
        h = self.human()
        previous = {'r': np.array([1.31, .2, .1])}
        result = paired_tip_targets(h, 'r', np.array([1.2, .3, .4]), previous)
        self.assertEqual(list(result), ['r', 'l'])
        np.testing.assert_allclose(list(result['r'].values()), [.31, .2, .1])
        np.testing.assert_allclose(list(result['l'].values()), [.2, .3, .4])
        np.testing.assert_array_equal(previous['r'], [1.31, .2, .1])

    def test_without_alignment_memory_keep_engaged_target(self):
        result = paired_tip_targets(self.human(), 'r', np.ones(3))
        np.testing.assert_allclose(list(result['r'].values()), [.3, .2, .1])

    def test_already_pierced_skips_both_hands(self):
        self.assertIsNone(paired_tip_targets(self.human(), 'r', None))

    def test_left_fruit_arm_stays_first_too(self):
        result = paired_tip_targets(self.human(), 'l', np.ones(3))
        self.assertEqual(list(result), ['l', 'r'])
        np.testing.assert_allclose(list(result['l'].values()), [0., 0., 0.])


if __name__ == '__main__':
    unittest.main()
