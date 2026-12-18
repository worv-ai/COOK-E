"""Measured placement geometry: rotate clear, then release across a real gap."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cooke.human import human_skills as sk


class SliceReleaseTest(unittest.TestCase):
    def test_rotation_clearance_and_release_gate(self):
        for gap in (.005, .01, .02):
            with self.subTest(gap=gap):
                self.check_gap(gap)

    def check_gap(self, gap):
        points = np.array([[x, y, z] for x in (-.06, .06) for y in (-.05, .05)
                           for z in (.05, .06)])
        low = np.array([-.06, -.05, .05])
        high = np.array([.06, .05, .06])
        pinch = np.array([0., 0., .12])
        scene = SimpleNamespace(
            model=None, data=SimpleNamespace(xmat=np.eye(3).reshape(1, 9)),
            geoms=lambda _: [0], body=lambda _: 0,
            box=lambda _: (low, high), centre=lambda _: (low + high) / 2,
        )
        human = SimpleNamespace(
            model=None, data=None, release_checks={}, holding=lambda _: "l", measured_pinch=lambda _: pinch.copy(),
            frame=SimpleNamespace(point=lambda p: p, world_point=lambda p: p),
            body=SimpleNamespace(pinch=lambda _: pinch.copy()),
        )
        with patch.dict(os.environ, {}), \
                patch("cooke.kitchen.props.geom_points",
                      return_value=points), \
                patch("cooke.human.shared_plate_guard.SharedSpaceGuard"):
            phases = sk._lay_slice(scene, "bread", lambda: np.zeros(2), lambda: 0.)
            phases[0]["fn"](human)
            lift = next(p for p in phases if p.get("name") == "lift slice clear of support")
            goal = lift["steps"][0](human)["l"]
            radius = np.linalg.norm(points - pinch, axis=1).max()
            self.assertGreaterEqual(goal["z"] - radius, .04 - 1e-9)
            release = next(p for p in phases if p.get("name") == "confirm release gap")["until"]
            self.assertFalse(release(human))
            self.assertIsNotNone(human.release_checks["bread"]())
            low[2], high[2] = gap, gap + .01
            self.assertTrue(release(human))
            self.assertIsNone(human.release_checks["bread"]())
            low[0] += .04
            high[0] += .04
            self.assertFalse(release(human))
            low[0] -= .04
            high[0] -= .04
            scene.data.xmat[:] = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]).ravel()
            self.assertFalse(release(human))


if __name__ == "__main__":
    unittest.main()
