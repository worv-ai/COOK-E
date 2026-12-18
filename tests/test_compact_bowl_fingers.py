"""Compact unused digits must preserve the actual thumb/index grip."""
import unittest
import numpy as np
from cooke.human.bowl_pinch import IndexPinch


class CompactFingerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from cooke.human.scripted_human import gr1_dex_model
        cls.hand = IndexPinch(gr1_dex_model(), "r")

    def test_compact_unused_digits_preserve_pinch_and_joint_limits(self):
        compact = IndexPinch(self.hand.m, "r", compact=True)
        for closure in (0., .5, 1.):
            baseline, curled = self.hand.joints(closure), compact.joints(closure)
            for i, name in enumerate(compact.names):
                bounds = compact.m.jnt_range[compact.m.joint(compact.prefix + name).id]
                self.assertGreaterEqual(curled[i], bounds[0])
                self.assertLessEqual(curled[i], bounds[1])
                if name[:2] in ("MF", "RF", "LF") and name[-1] in "123":
                    self.assertGreaterEqual(curled[i], baseline[i])
                else:
                    self.assertEqual(curled[i], baseline[i])
            for original, changed in zip(self.hand.at(closure), compact.at(closure)):
                np.testing.assert_allclose(changed, original, atol=1e-12)

