"""An H+R run (sim 171.6-179.9 s): parking release height and partner occupancy of a started base.

Small XML cases are artificial fixtures, not recipe evidence. Execution
belongs to the root-submitted regression allocation.
"""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from cooke.tasks.smores.free_board import polygon_near
from cooke.tasks.smores.repair import RepairRules, RepairSkills
from cooke.tasks.smores.task import FlatRules, FlatRuntime
from cooke.tasks.smores.rules import GrillTaskRules
from test_smores_obstruction_recovery import pose
from test_smores_repair import PublicMaterialParking


class ParkingReleaseHeight(unittest.TestCase):
    def plan(self, skills_cfg=None):
        rt, human, adapter, name, rules, base = PublicMaterialParking.fixture(self)
        if skills_cfg is not None:
            rt.package["runtime"]["skills"] = skills_cfg
        row = RepairRules.bind_repair(rules, "0", base, set(human.attached), None)[0]
        skills = adapter.skills
        skills.band = NS(food_hand="l", rod_hand="r")
        skills.position = rt.pos
        skills.call = lambda fn: dict(kind="call", fn=fn)
        skills.steps = lambda label, commands, **kw: dict(kind="steps", name=label, steps=commands, **kw)
        skills.dwell = lambda *args: dict(kind="dwell")
        skills.satisfied = lambda *args: lambda: True
        skills.material_parking_step = lambda *args: lambda h: {}
        skills.material_lift = lambda *args: lambda h: {}
        skills.material_phase_witness = lambda *args: skills.call(lambda h: None)
        with patch("cooke.tasks.smores.recovery_segments.checked_steps",
                   side_effect=lambda adapter, phases, **kw: phases):
            phases = RepairSkills._plan(skills, "ParkHeldMaterial", name, row)
        finalization = next(p["human_finalization"] for p in phases if "human_finalization" in p)
        return rt, adapter, name, row, finalization

    def test_finger_limited_approach_is_blended_to_the_measured_floor(self):
        rt, adapter, name, row, finalization = self.plan()
        self.assertGreaterEqual(finalization.translation_m, .011)
        self.assertLessEqual(finalization.translation_m, .025)
        self.assertGreater(finalization.speed_m_s, 0.)
        goal, rotation = finalization.target()
        floor = adapter.receiving_floor(row["park_floor_geom"])
        low = min(b.bounds[0][2] for b in adapter.transformed(name, np.zeros(3), rotation))
        self.assertAlmostEqual(goal[2], floor[2]-low+.001)
        np.testing.assert_allclose(goal[:2], np.asarray(row["park_target"])[:2])
        pose(rt, name, goal+[0., 0., .0108])
        self.assertIn("height", adapter.parking_release_reason(name, row))
        pose(rt, name, goal)
        self.assertIsNone(adapter.parking_release_reason(name, row))

    def test_runtime_yaml_overrides_the_bound(self):
        _, _, _, _, finalization = self.plan(dict(material_parking_final_alignment_max_translation_m=.005,
                                                  material_parking_final_alignment_speed_m_s=.02))
        self.assertAlmostEqual(finalization.translation_m, .005)
        self.assertAlmostEqual(finalization.speed_m_s, .02)


def board(robot_xyz=(0., 0., .5)):
    """Own base at the origin, a partner chocolate, an own chocolate and a Robot finger (mocap)."""
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <geom name="flat_board_floor" type="box" pos="0 0 -.01" size=".4 .3 .01"/>
      <body name="base" pos="0 0 .003"><freejoint/><geom type="box" size=".025 .025 .003" mass=".01"/></body>
      <body name="partner_choc" pos=".035 0 .0035"><freejoint/><geom type="box" size=".017 .0105 .0035" mass=".004"/></body>
      <body name="own_choc" pos="0 .15 .0035"><freejoint/><geom type="box" size=".017 .0105 .0035" mass=".004"/></body>
      <body name="far_partner" pos=".2 .2 .0035"><freejoint/><geom type="box" size=".017 .0105 .0035" mass=".004"/></body>
      <body name="yam_finger" mocap="true" pos="{' '.join(map(str, robot_xyz))}">
        <geom type="box" size=".01 .01 .02"/></body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rt = object.__new__(FlatRuntime)
    rt.model, rt.data, rt.prefix, rt._cache, rt.items = model, data, "", {}, {}
    rt.materials = {"base": dict(kind="cracker", size_xyz_m=[.05, .05, .006], source_side="human"),
                    "partner_choc": dict(kind="chocolate", size_xyz_m=[.034, .021, .007], source_side="robot"),
                    "own_choc": dict(kind="chocolate", size_xyz_m=[.034, .021, .007], source_side="human"),
                    "far_partner": dict(kind="chocolate", size_xyz_m=[.034, .021, .007], source_side="robot")}
    rt.sandwiches = {1: dict(bottom="base", chocolate=None, skewer=None, top=None)}
    rt.external_held, rt._held = set(), set()
    rt.attached = lambda: set(rt._held) | set(rt.external_held)
    return rt


def move(rt, name, xyz):
    joint = int(rt.model.body_jntadr[rt.body(name)])
    adr = int(rt.model.jnt_qposadr[joint])
    rt.data.qpos[adr:adr+3] = xyz
    mujoco.mj_forward(rt.model, rt.data)


class PartnerAtBase(unittest.TestCase):
    def test_partner_food_intruding_into_the_base_footprint_blocks_further_layers(self):
        rt = board()
        self.assertEqual(rt.layer_partner_blockers(1, "human"), ["partner partner_choc"])
        self.assertEqual(rt.layer_partner_blockers(1, "robot"), [])
        move(rt, "partner_choc", [.025+.017, 0., .0035])
        self.assertEqual(rt.layer_partner_blockers(1, "human"), [])
        move(rt, "partner_choc", [0., 0., .0095])
        rt.sandwiches[1]["chocolate"] = "partner_choc"
        self.assertEqual(rt.layer_partner_blockers(1, "human"), [])

    def test_own_released_food_and_far_partner_food_do_not_block(self):
        rt = board()
        move(rt, "partner_choc", [.3, -.2, .0035])
        move(rt, "own_choc", [.01, 0., .0095])
        self.assertEqual(rt.layer_partner_blockers(1, "human"), [])

    def test_partner_held_food_over_the_base_and_robot_geometry_at_it_block(self):
        rt = board()
        move(rt, "partner_choc", [.3, -.2, .0035])
        move(rt, "far_partner", [.03, 0., .09])
        self.assertEqual(rt.layer_partner_blockers(1, "human"), [])
        rt.external_held = {"far_partner"}
        self.assertEqual(rt.layer_partner_blockers(1, "human"), ["partner-held far_partner"])
        rt.external_held = set()
        rt.data.mocap_pos[0] = [.04, 0., .06]
        mujoco.mj_forward(rt.model, rt.data)
        self.assertEqual(rt.layer_partner_blockers(1, "human"), ["Robot hand"])
        rt.data.mocap_pos[0] = [.04, 0., .30]
        mujoco.mj_forward(rt.model, rt.data)
        self.assertEqual(rt.layer_partner_blockers(1, "human"), [])

    def test_no_started_base_reports_nothing(self):
        rt = board()
        rt.sandwiches[1]["bottom"] = None
        self.assertEqual(rt.layer_partner_blockers(1, "human"), [])

    def test_polygon_near_margin(self):
        square = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
        self.assertTrue(polygon_near(square, square+[1.003, 0.], .004))
        self.assertFalse(polygon_near(square, square+[1.005, 0.], .004))


class LayerOffer(unittest.TestCase):
    def rules(self, rt, kind="human"):
        rules = object.__new__(FlatRules)
        rules.runtime, rules.binding_diagnostics, rules.policy_cfg = rt, {}, {}
        rules.actors = [dict(id="0", kind=kind, side="human")]
        return rules

    def test_human_is_not_offered_a_layer_where_the_partner_is_working(self):
        rt = board()
        offered = [dict(actor="0", task="PlaceChocolate", item="s01", plate=1, material="own_choc")]
        for task in ("PlaceChocolate", "AssembleSkewer", "PlaceTopCracker"):
            rules = self.rules(rt)
            base = dict(actor="0", side="human", task=task)
            with patch.object(GrillTaskRules, "bind_assembly", return_value=[dict(o, task=task) for o in offered]):
                self.assertEqual(FlatRules.bind_assembly(rules, "0", base, set(), None), [])
            excluded = rules.binding_diagnostics[("0", task)]["excluded"]
            self.assertEqual(excluded, [dict(slot=1, reason="partner is working at this base: partner partner_choc")])
        move(rt, "partner_choc", [.3, -.2, .0035])
        rules = self.rules(rt)
        with patch.object(GrillTaskRules, "bind_assembly", return_value=list(offered)):
            self.assertEqual(FlatRules.bind_assembly(rules, "0", dict(actor="0", task="PlaceChocolate"), set(), None),
                             offered)

    def test_robot_actor_bindings_are_unchanged(self):
        rt = board()
        offered = [dict(actor="0", task="PlaceChocolate", item="s01", plate=1, material="own_choc")]
        rules = self.rules(rt, kind="robot")
        with patch.object(GrillTaskRules, "bind_assembly", return_value=list(offered)):
            self.assertEqual(FlatRules.bind_assembly(rules, "0", dict(actor="0", task="PlaceChocolate"), set(), None),
                             offered)


if __name__ == "__main__":
    unittest.main()
