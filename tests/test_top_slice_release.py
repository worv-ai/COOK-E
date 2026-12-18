"""The top slice is let go closer to its filling stack than other slices; nothing else changes."""

import inspect
import unittest
from types import SimpleNamespace

import numpy as np

from cooke.tasks.sandwich import skills as sk


def refine_until(gap, low_z):
    """The `refine the placement centre` stop test of a slice laid on a support at z = 0."""
    low, high = np.array([-0.06, -0.05, low_z]), np.array([0.06, 0.05, low_z + 0.012])
    scene = SimpleNamespace(box=lambda _: (low, high), centre=lambda _: (low + high) / 2)
    phases = sk._lay_slice(scene, "bread", lambda: np.zeros(2), lambda: 0.0, gap=gap)
    refine = next(p for p in phases if p.get("name") == "refine the placement centre")
    return refine["until"](None)


class TopSliceReleaseTest(unittest.TestCase):
    def test_gaps(self):
        self.assertEqual(sk.SLICE_RELEASE_GAP_M, 0.03)
        self.assertLess(sk.TOP_SLICE_RELEASE_GAP_M, sk.SLICE_RELEASE_GAP_M)
        self.assertGreater(sk.TOP_SLICE_RELEASE_GAP_M, 0.0)
        default = inspect.signature(sk._lay_slice).parameters["gap"].default
        self.assertEqual(default, sk.SLICE_RELEASE_GAP_M)

    def test_release_height_follows_gap(self):
        top = sk.TOP_SLICE_RELEASE_GAP_M
        self.assertTrue(refine_until(top, top))
        self.assertTrue(refine_until(0.03, 0.03))
        self.assertFalse(refine_until(top, 0.03 + 0.011))

    def test_top_callers_pass_the_top_gap(self):
        source = inspect.getsource(sk)
        self.assertEqual(source.count("gap=TOP_SLICE_RELEASE_GAP_M"), 3)
        self.assertIn('gap=TOP_SLICE_RELEASE_GAP_M if role == "top" else SLICE_RELEASE_GAP_M', source)


if __name__ == "__main__":
    unittest.main()
