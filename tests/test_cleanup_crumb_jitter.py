"""Kitchen Cleanup crumb start jitter (cleanup_common.jitter_crumbs, CLEANUP_CRUMB_JITTER_M): the same seed draws the
same moves, another seed others; every crumb stays in its zone, within the radius and apart from the others; off
without a radius or a seed. A three-stone MJCF, no task scene.

  MUJOCO_GL=disable PYTHONPATH=. python -m unittest tests.test_cleanup_crumb_jitter
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/run/cleanup"))

import cleanup_common as cc  # noqa: E402

XML = """<mujoco><worldbody><geom type="plane" size="1 1 .1"/>
<body name="crumb_0" pos="0.50 0.00 0.01"><freejoint/><geom size="0.01"/></body>
<body name="crumb_1" pos="0.53 0.00 0.01"><freejoint/><geom size="0.01"/></body>
<body name="crumb_2" pos="0.80 0.20 0.01"><freejoint/><geom size="0.01"/></body>
</worldbody></mujoco>"""
ZONES = {"a": (0.45, 0.60, -0.05, 0.05), "b": (0.70, 0.90, 0.10, 0.30)}


def fake():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def zone_of(p):
        return next((z for z, (x0, x1, y0, y1) in ZONES.items() if x0 <= p[0] <= x1 and y0 <= p[1] <= y1), None)

    names = ["crumb_0", "crumb_1", "crumb_2"]
    engine = SimpleNamespace(crumb_names=names, records={n: dict(body=model.body(n).id) for n in names},
                             _zone_of=zone_of)  # fmt: skip
    return model, data, engine


class JitterTest(unittest.TestCase):
    def test_seeded_moves_stay_in_zone_within_radius_and_apart(self):
        model, data, engine = fake()
        start = {n: data.xpos[engine.records[n]["body"]].copy() for n in engine.crumb_names}
        moved = cc.jitter_crumbs(model, data, engine, 401, radius=0.01)
        self.assertTrue(moved)
        now = {n: data.xpos[engine.records[n]["body"]].copy() for n in engine.crumb_names}
        for n in engine.crumb_names:
            self.assertLessEqual(np.linalg.norm((now[n] - start[n])[:2]), 0.01 + 1e-9)
            self.assertEqual(engine._zone_of(now[n]), engine._zone_of(start[n]))
            self.assertAlmostEqual(now[n][2], start[n][2])
        self.assertGreaterEqual(np.linalg.norm((now["crumb_0"] - now["crumb_1"])[:2]), cc.CRUMB_GAP_M)
        model2, data2, engine2 = fake()
        self.assertEqual(cc.jitter_crumbs(model2, data2, engine2, 401, radius=0.01), moved)
        model3, data3, engine3 = fake()
        self.assertNotEqual(cc.jitter_crumbs(model3, data3, engine3, 402, radius=0.01), moved)

    def test_off_without_radius_or_seed(self):
        model, data, engine = fake()
        q = data.qpos.copy()
        self.assertEqual(cc.jitter_crumbs(model, data, engine, 401, radius=0.0), {})
        self.assertEqual(cc.jitter_crumbs(model, data, engine, None, radius=0.01), {})
        np.testing.assert_array_equal(data.qpos, q)


if __name__ == "__main__":
    unittest.main()
