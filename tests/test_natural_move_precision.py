"""A reachable 4.3 mm residual must not end a precision transfer early."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cooke.human import natural_human as nh


class NaturalMovePrecisionTests(unittest.TestCase):
    def run_move(self, tolerance=None, converges=True):
        position = np.zeros(3)
        calls = []
        ik = SimpleNamespace()
        if tolerance is not None:
            ik.move_settle_error_m = tolerance

        def solve(goals):
            calls.append(1)
            position[:] = goals['r'] - [(.002 if len(calls) > 2 and converges else .0043), 0., 0.]

        body = SimpleNamespace(held={'l': None, 'r': None}, engaged={'l': None, 'r': None},
                               T=np.eye(4), ik=ik, table=None, save=lambda: None,
                               pinch=lambda s: position.copy() if s == 'r' else np.zeros(3),
                               solve=solve, joints=lambda: {}, lean_deg=lambda: 0.)
        motion = nh.NaturalMotion.__new__(nh.NaturalMotion)
        motion.body = body
        motion.d = SimpleNamespace(body_id={}, hold_stance=True, slowdown=1., straight_reach=True)
        motion.sh = SimpleNamespace(IK_DT=.02)
        motion.item = {'l': None, 'r': None}
        motion.kind = {}
        motion.stance = lambda: np.zeros(3)
        motion.stance_ok = lambda stance: True
        motion._set_pending = lambda *args: None
        with patch.object(nh, 'reach_duration', return_value=.04):
            frames, _, _ = motion.move({'r': {'x': .001}}, {})
        self.assertIsNotNone(frames)
        return len(calls), float(.001 - position[0])

    def test_default_keeps_existing_five_mm_stop(self):
        count, miss = self.run_move()
        self.assertEqual(count, 2)
        self.assertAlmostEqual(miss, .0043)

    def test_precision_continues_until_below_three_mm(self):
        count, miss = self.run_move(.003)
        self.assertEqual(count, 3)
        self.assertLess(miss, .003)

    def test_precision_still_has_bounded_settling(self):
        count, miss = self.run_move(.003, converges=False)
        self.assertEqual(count, 2 + nh.he.SETTLE_STEPS)
        self.assertAlmostEqual(miss, .0043)

    def test_override_cannot_loosen_default(self):
        self.assertEqual(self.run_move(.02)[0], 2)


if __name__ == '__main__':
    unittest.main()
