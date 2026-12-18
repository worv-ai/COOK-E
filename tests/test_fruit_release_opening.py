"""Release opening changes finger travel, not ownership timing or the other hand."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from cooke.human.natural_human import NaturalMotion


class ReleaseOpeningTests(unittest.TestCase):
    def motion(self, delta=None, bowl=True):
        m = NaturalMotion.__new__(NaturalMotion)
        body = SimpleNamespace(T=np.eye(4), held={'l': 'skewer_3', 'r': 'kiwi_3'},
                               closure={'l': .4, 'r': .7}, gripper={'l': 0., 'r': 0.},
                               engaged={'l': np.zeros(3), 'r': np.ones(3)},
                               save=lambda: {}, pinch=lambda side: np.zeros(3), solve=Mock())
        body.joints = lambda: np.array([body.closure['l'], body.closure['r']])
        m.body = body
        m.d = SimpleNamespace(slowdown=1., body_id={}, attached={'skewer_3': ('l',), 'kiwi_3': ('r',)},
                              frame_interval=lambda *a: .02)
        m.sh = SimpleNamespace(IK_DT=.02)
        m.kind = {'l': 'top', 'r': 'top'}
        m.item = {'l': 'skewer_3', 'r': 'kiwi_3'}
        m.bowl_grasps = {'r': (np.eye(3), .7)} if bowl else {}
        m._set_pending = Mock()
        if delta is not None:
            m.release_deltas = {'r': delta}
        return m

    def test_smaller_opening_preserves_release_at_first_frame_and_holding_hand(self):
        m = self.motion(.04)
        frames, events, _ = m.move({'r': {'gripper': 1.}}, {})
        self.assertEqual(events, [(0, 'release', 'r', 'kiwi_3')])
        self.assertEqual(m.body.held, {'l': 'skewer_3', 'r': None})
        self.assertTrue(all(abs(f[0] - .4) < 1e-12 for f in frames))
        self.assertAlmostEqual(frames[-1][1], .66)
        self.assertTrue(all(a[1] >= b[1] for a, b in zip(frames, frames[1:])))
        self.assertEqual(m.release_deltas, {})

    def test_default_and_next_move_keep_existing_opening(self):
        m = self.motion()
        frames, _, _ = m.move({'r': {'gripper': 1.}}, {})
        self.assertAlmostEqual(frames[-1][1], .62)
        m = self.motion(.04)
        m.move({'r': {'gripper': 1.}}, {})
        m.body.held['r'] = 'kiwi_4'
        m.body.closure['r'] = .7
        frames, _, _ = m.move({'r': {'gripper': 1.}}, {})
        self.assertAlmostEqual(frames[-1][1], .62)

    def test_bounds_and_non_bowl_grip(self):
        for delta, expected in ((-.1, .68), (.5, .62)):
            m = self.motion(delta)
            frames, _, _ = m.move({'r': {'gripper': 1.}}, {})
            self.assertAlmostEqual(frames[-1][1], expected)
        m = self.motion(.04, bowl=False)
        frames, _, _ = m.move({'r': {'gripper': 1.}}, {})
        self.assertAlmostEqual(frames[-1][1], 0.)


if __name__ == '__main__':
    unittest.main()
