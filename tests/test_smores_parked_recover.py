"""Parked-rod recovery (an H+R run, 94.89 s): a rod parked on the worktop with its shaft end butted against
the supply board's side face (native gap 0.5 um) was refused its recovery lift because the first IK frame
drifted the end 1.13 mm into that face ("source escape exceeded the shallow adjacent bound @geom:373").

Small XML/namespace cases are artificial fixtures, not recipe evidence.
"""
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import mujoco
import numpy as np

EYE = np.eye(3)
GEOMETRY = "cooke.tasks.smores.recovery_geometry.heat_apparatus_geometry"


class RestingAgainstFixtureDeparture(unittest.TestCase):
    def setUp(self):
        self.callback = mujoco.get_mjcb_contactfilter()
        mujoco.set_mjcb_contactfilter(None)

    def tearDown(self):
        mujoco.set_mjcb_contactfilter(self.callback)

    def escape(self, beside_m, hot=False):
        from test_smores_source_lift_reanchor import fixture
        from cooke.tasks.smores.recovery_segments import _SourceContactEscape
        f = fixture(obstacle="grill")
        side = f.model.geom("overhead").id
        f.model.geom_pos[side] = [.0225+.05+beside_m, 0., .003]
        mujoco.mj_forward(f.model, f.data)
        f.scratch.qpos[:] = f.data.qpos
        mujoco.mj_kinematics(f.model, f.scratch)
        with mock.patch(GEOMETRY, return_value=hot):
            escape = _SourceContactEscape(f.adapter, "piece", f.scratch, initial_support=True)
        piece = f.model.geom("piece_geom").id
        return f, escape, (piece, side), f.rt.pos("piece")

    def test_a_fixture_the_piece_lies_against_may_be_grazed_up_to_3mm_then_must_clear(self):
        from cooke.human.human_skills import SkillError
        f, escape, pair, start = self.escape(.00005)
        row = escape.rows[pair]
        self.assertTrue(row["resting_against"])
        self.assertAlmostEqual(row["graze_limit"], .003)
        escape._sample(row, *pair, (start+[.002, 0., .001], EYE), .1)
        self.assertLess(row["deepest_gap"], -.001)
        for k in range(1, 6):
            escape._sample(row, *pair, (start+[.002, 0., .001+.004*k], EYE), .1+.1*k)
        escape.finish()
        self.assertTrue(row["cleared"])
        self.assertEqual(list(escape.graze_pairs()), [tuple(sorted(pair))])
        self.assertTrue(any(r["resting_against"] for r in escape.summary()))
        f, escape, pair, start = self.escape(.00005)
        with self.assertRaisesRegex(SkillError, "shallow adjacent bound"):
            escape._sample(escape.rows[pair], *pair, (start+[.0036, 0., .001], EYE), .1)

    def test_heating_apparatus_and_a_fixture_merely_nearby_keep_the_1mm_bound(self):
        from cooke.human.human_skills import SkillError
        f, escape, pair, start = self.escape(.00005, hot=True)
        self.assertFalse(escape.rows[pair].get("resting_against"))
        with self.assertRaisesRegex(SkillError, "shallow adjacent bound"):
            escape._sample(escape.rows[pair], *pair, (start+[.002, 0., .001], EYE), .1)
        f, escape, pair, start = self.escape(.0005)
        self.assertFalse(escape.rows[pair].get("resting_against"))
        with self.assertRaisesRegex(SkillError, "shallow adjacent bound"):
            escape._sample(escape.rows[pair], *pair, (start+[.002, 0., 0.], EYE), .1)
        self.assertEqual(escape.graze_pairs(), {})


class HeldParkedRodAssembly(unittest.TestCase):
    """A parked rod grasped by an interrupted recovery is lifted off by RecoverReleasedSkewer first."""

    def rules(self, parked):
        from cooke.tasks.smores.rules import GrillTaskRules as GrillRules
        rt = NS(roast_ok=lambda key: True, parked_payloads=parked, top_cracker_enabled=True)
        return GrillRules, NS(runtime=rt, items={"01": dict(phase="held_removed")})

    def test_assembly_waits_for_the_recovery_lift_of_a_held_parked_rod(self):
        from cooke.tasks.smores.rules import BindingUnavailable
        cls, rules = self.rules({"01": {}})
        with self.assertRaisesRegex(BindingUnavailable, "parked support"):
            cls.bind_assembly(rules, "0", dict(task="AssembleSkewer"), {"human_skewer_01"}, "01")


if __name__ == "__main__":
    unittest.main()
