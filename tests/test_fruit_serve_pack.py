"""FRUIT_SERVE_PACK_FAR: with the spacing check the serve tries the spots farthest from the person first,
so the plate fills from its far side toward him. Unset: the most isolated spot first, as before. No scene."""

import math
import os
import types
import unittest
from unittest import mock

import numpy as np

from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import motion_settings
from cooke.tasks.fruit_skewer import transfer_plans


def scene(base_xy=(0.2, -0.1)):
    model = types.SimpleNamespace(body=lambda name: types.SimpleNamespace(id=0))
    data = types.SimpleNamespace(xpos=np.array([[*base_xy, 0.9]]))
    return types.SimpleNamespace(model=model, data=data, skewers=["skewer_2", "skewer_3", "skewer_4", "skewer_5"])


class ServePackTests(unittest.TestCase):
    def setUp(self):
        across = np.array([math.cos(math.radians(-10.0)), math.sin(math.radians(-10.0))])
        self.args = ("skewer_5", np.array([0.635, -0.12]), across, True)
        env = mock.patch.dict(os.environ, {"FRUIT_SERVE_LANE_SPACING_M": "0.035"})
        env.start()
        self.addCleanup(env.stop)

    def test_pack_far_tries_the_farthest_spot_first(self):
        s = scene()
        with mock.patch.object(motion_settings, "SERVE_PACK_FAR", True):
            spots = transfer_plans.serve_candidates(s, *self.args)
        dist = [float(np.linalg.norm(xy - s.data.xpos[0][:2])) for _, xy in spots]
        self.assertEqual(dist, sorted(dist, reverse=True))
        self.assertEqual(len(spots), 12)

    def test_pack_dense_spots_lie_on_one_line_every_step(self):
        s = scene()
        with mock.patch.object(motion_settings, "SERVE_PACK_FAR", True), mock.patch.object(motion_settings, "SERVE_PACK_DENSE", True):
            spots = transfer_plans.serve_candidates(s, *self.args)
        plate, across = self.args[1], self.args[2]
        offsets = sorted(float((xy - fs.SERVE_STEP_SHIFT_M - plate) @ across) for _, xy in spots)
        gaps = np.diff(offsets)
        self.assertTrue(np.all(np.abs(gaps - gaps[0]) < 1e-9) and gaps[0] <= fs.SERVE_PACK_STEP_M + 1e-9)
        self.assertAlmostEqual(offsets[-1], 1.5 * 0.035)
        self.assertAlmostEqual(offsets[0], -1.5 * 0.035 - 0.05 * float(across[0]), places=6)
        for _, xy in spots:
            self.assertAlmostEqual(float(np.cross(across, xy - fs.SERVE_STEP_SHIFT_M - plate)), 0.0)
        dist = [float(np.linalg.norm(xy - s.data.xpos[0][:2])) for _, xy in spots]
        self.assertEqual(dist, sorted(dist, reverse=True))

    def test_unset_keeps_the_most_isolated_spot_first(self):
        clearance = {0.0525: 0.09}
        with mock.patch.object(motion_settings, "SERVE_PACK_FAR", False), \
                mock.patch.object(transfer_plans, "lane_clearance", lambda sc, sk, xy: max(
                    (v for d, v in clearance.items() if abs((xy - self.args[1]) @ self.args[2] - d) < 0.01), default=0.0)):
            spots = transfer_plans.serve_candidates(scene(), *self.args)
        self.assertAlmostEqual(spots[0][0], 0.0525)


if __name__ == "__main__":
    unittest.main()
