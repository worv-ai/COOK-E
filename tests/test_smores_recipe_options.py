"""Recipe option task.smores.top_cracker: s'mores without the final top cracker.

Default stays the four-layer recipe. The variant ends each s'more at the assembled toasted
marshmallow, never offers PlaceTopCracker, shows a shorter public recipe, and uses its own
horizon entry, provisional (default-recipe horizon) until a variant Solo is qualified.
"""
from types import SimpleNamespace as NS
import unittest

import mujoco

from cooke.runtime.run_spec import ROOT
from cooke.tasks.smores.rules import BindingUnavailable, GrillTaskRules
from cooke.tasks.smores.runtime import load_package
from test_smores_free_board import fixture

EXP = ROOT / "configs/tasks/smores"
TASK_DIR = ROOT / "configs/tasks/smores/engine"


def lift(rt, name, dz=.1):
    q = rt.model.jnt_qposadr[rt.model.body_jntadr[rt.body(name)]]
    rt.data.qpos[q + 2] += dz
    mujoco.mj_forward(rt.model, rt.data)


class Predicate(unittest.TestCase):
    def test_variant_complete_without_top_and_default_still_requires_top(self):
        rt = fixture()
        lift(rt, "top0")
        self.assertFalse(rt.goal()["satisfied"])
        rt = fixture()
        rt.top_cracker_enabled = False
        lift(rt, "top0")
        result = rt.goal()
        self.assertTrue(result["satisfied"], result)
        self.assertEqual(result["completed"], 1)
        slot = next(iter(result["slots"].values()))
        self.assertIsNone(slot["observed_binding"]["top"])
        self.assertEqual(slot["evidence"]["top"], dict(disabled=True))
        self.assertTrue(slot["checks"]["layer_order"])

    def test_variant_present_unused_top_and_other_checks_still_apply(self):
        rt = fixture()
        rt.top_cracker_enabled = False
        result = rt.goal()
        self.assertTrue(result["satisfied"], result)
        self.assertIsNone(next(iter(result["slots"].values()))["observed_binding"]["top"])
        for problem in ("raw", "fallen", "unsupported"):
            with self.subTest(problem=problem):
                rt = fixture()
                rt.top_cracker_enabled = False
                lift(rt, "top0")
                if problem == "raw":
                    from cooke.tasks.smores.common import HeatSessionTracker
                    rt.sessions = HeatSessionTracker(list(rt.items), 30, 90)
                elif problem == "fallen":
                    rt._fallen.add("marsh0")
                else:
                    lift(rt, "chocolate0")
                self.assertFalse(rt.goal()["satisfied"], problem)


class Offer(unittest.TestCase):
    def rules(self, top):
        package = load_package(TASK_DIR)
        runtime = NS(model=None, data=None, items={}, task_id="smores_flat", package=package,
                     top_cracker_enabled=top, chocolate_enabled=True)
        return GrillTaskRules(runtime, [], None)

    def test_place_top_cracker_not_offered_under_variant(self):
        self.assertIn("PlaceTopCracker", self.rules(True).tasks)
        rules = self.rules(False)
        self.assertNotIn("PlaceTopCracker", rules.tasks)
        self.assertIn("AssembleSkewer", rules.tasks)
        self.assertIn("PlaceTopCracker", rules.document)
        with self.assertRaisesRegex(BindingUnavailable, "not part of the selected recipe"):
            rules.bind_assembly("0", dict(task="PlaceTopCracker"), set(), None)


if __name__ == "__main__":
    unittest.main()
