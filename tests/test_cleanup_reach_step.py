"""Kitchen Cleanup's person steps toward a moved object out of his standing reach (cleanup.skills.reach_step), and to
the place after such a pick (spot_step); nothing changes for what lies where it started."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from cooke.tasks.cleanup import skills as cs


def scene(at, start=(0.5, 0.0, 0.0), base=(0.0, -0.3, 0.0)):
    engine = SimpleNamespace(home={}, items=[dict(name="mustard", start=np.array(start, float))])
    model = SimpleNamespace(body=lambda name: SimpleNamespace(id=0))
    return SimpleNamespace(engine=engine, model=model, data=SimpleNamespace(xpos=np.array([base], float)),
                           centre=lambda item: np.array(at, float))  # fmt: skip


def human():
    return SimpleNamespace(natural=object(), queue=[])


class ReachStep(unittest.TestCase):
    def run_step(self, sc):
        h = human()
        cs.reach_step(sc, "mustard", lambda: sc.centre("mustard"), side=lambda _h: "l")["fn"](h)
        return h

    def test_a_moved_object_beyond_his_reach_is_stepped_toward(self):
        h = self.run_step(scene(at=(0.70, 0.62, 0.0)))
        self.assertEqual([p["kind"] for p in h.queue], ["stance"])
        self.assertEqual(h.queue[0]["max_step"], cs.SPOT_STEP_M)
        np.testing.assert_allclose(h.queue[0]["point"](h), [0.70, 0.62, 0.0])
        self.assertEqual(h.reach_stepped, {"mustard"})

    def test_an_unmoved_or_near_object_is_not(self):
        for sc in (scene(at=(0.70, 0.62, 0.0), start=(0.70, 0.60, 0.0)),
                   scene(at=(0.40, 0.20, 0.0))):  # moved, within PICK_STEP_AT_M  # fmt: skip
            with self.subTest(at=sc.centre("mustard")):
                h = self.run_step(sc)
                self.assertEqual(h.queue, [])
                self.assertEqual(h.reach_stepped, set())

    def test_the_place_is_stepped_to_only_after_such_a_pick(self):
        for stepped, kinds in ((set(), []), ({"turner"}, ["stance"])):
            with self.subTest(stepped=stepped):
                h = human()
                h.reach_stepped = set(stepped)
                cs.spot_step("turner", lambda: np.array([0.6, -0.4, 0.0]), lambda _h: "r")["fn"](h)
                self.assertEqual([p["kind"] for p in h.queue], kinds)


if __name__ == "__main__":
    unittest.main()
