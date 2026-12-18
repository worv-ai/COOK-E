"""Bounded source assistance restoration and structured blocker roles.

Small XML cases are artificial fixtures, not recipe evidence. The refusal
reason strings stay unchanged; roles are separate structured fields.
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from test_smores_source_lift_reanchor import fixture
from cooke.human.human_obstruction_recovery import HumanObstructionRecovery
from cooke.human.human_skills import SkillError
from cooke.tasks.smores.material_extraction import SourceMaterialExtraction
from cooke.tasks.smores.recovery_geometry import (
    blocker_descriptor, heat_apparatus_geometry,
)
from cooke.tasks.smores.recovery_segments import record_blocker

GEOMETRY = "cooke.tasks.smores.recovery_geometry"
SEGMENTS = Path(__file__).resolve().parents[1]/"cooke/tasks/smores/recovery_segments.py"


class SourceAssistance(unittest.TestCase):
    def setUp(self):
        self.callback = mujoco.get_mjcb_contactfilter()
        mujoco.set_mjcb_contactfilter(None)

    def tearDown(self):
        mujoco.set_mjcb_contactfilter(self.callback)

    def deep(self, f, gap):
        obstruction = deepcopy(f.obstruction)
        obstruction["native_gap_m"] = gap
        return obstruction

    def test_first_frame_dip_beyond_reanchor_qualifies_bounded_support_assistance(self):
        for gap in (-.0036, -.0054):
            with self.subTest(gap=gap):
                f = fixture()
                x = SourceMaterialExtraction(f.adapter, "piece", (), self.deep(f, gap))
                self.assertIn(tuple(sorted(f.pair)), x.pairs)
                self.assertEqual(x.minimum_allowed_gap(tuple(sorted(f.pair))), -.01)
                goal, _ = x.target()
                np.testing.assert_allclose(goal-x.origin, [0., 0., .08])
                self.assertIsNone(x.violation())
                self.assertIsNone(f.h.recovery_pair_lease)

    def test_own_supply_container_rim_qualifies_but_other_fixtures_do_not(self):
        f = fixture(obstacle="dish")
        rim = f.model.geom("overhead").id
        f.model.geom_pos[rim, 0] = .08
        mujoco.mj_forward(f.model, f.data)
        obstruction = self.deep(f, -.003)
        obstruction["obstacle"] = dict(geom_id=rim)
        with self.assertRaisesRegex(SkillError, "non-support"):
            SourceMaterialExtraction(f.adapter, "piece", (), obstruction)
        f.rt.support = NS(support_geoms=lambda runtime, name: {f.model.geom("source").id, rim} if name == "source" else set())
        x = SourceMaterialExtraction(f.adapter, "piece", (), obstruction)
        self.assertTrue(x.container_pair)
        self.assertIn(tuple(sorted((f.pair[0], rim))), x.pairs)
        f2 = fixture(obstacle="dish")
        f2.model.geom_pos[f2.model.geom("overhead").id, 0] = .08
        f2.model.geom_pos[f2.model.geom("overhead").id, 2] = .04
        mujoco.mj_forward(f2.model, f2.data)
        f2.rt.support = NS(support_geoms=lambda runtime, name: {f2.model.geom("overhead").id})
        obstruction = self.deep(f2, -.003)
        obstruction["obstacle"] = dict(geom_id=f2.model.geom("overhead").id)
        with self.assertRaisesRegex(SkillError, "non-support"):
            SourceMaterialExtraction(f2.adapter, "piece", (), obstruction)

    def test_assisted_correction_may_pass_a_leased_rim_shallowly_but_not_deeply(self):
        f = fixture()
        x = SourceMaterialExtraction(f.adapter, "piece", (), self.deep(f, -.0036))
        pair = tuple(sorted(f.pair))
        x.initial[pair] = .002
        with patch("mujoco.mj_geomDistance", return_value=-.004):
            x.check_translation(np.array([0., 0., .001]), assisted=True, require_separated=False)
            with self.assertRaisesRegex(SkillError, "lacks native clearance"):
                x.check_translation(np.array([0., 0., .001]), assisted=False, require_separated=False)
        with patch("mujoco.mj_geomDistance", return_value=-.0105):
            with self.assertRaisesRegex(SkillError, "lacks native clearance"):
                x.check_translation(np.array([0., 0., .001]), assisted=True, require_separated=False)

    def test_deep_overlap_and_heater_support_refuse(self):
        f = fixture()
        with self.assertRaises(SkillError):
            SourceMaterialExtraction(f.adapter, "piece", (), self.deep(f, -.0101))
        f = fixture()
        with patch(GEOMETRY+".heat_apparatus_geometry", return_value=True):
            with self.assertRaisesRegex(SkillError, "heating apparatus"):
                SourceMaterialExtraction(f.adapter, "piece", (), self.deep(f, -.0036))

    def test_robot_and_human_obstacles_never_qualify(self):
        for name in ("yam_left_gripper", "base"):
            with self.subTest(obstacle=name):
                f = fixture(obstacle=name)
                obstruction = self.deep(f, -.003)
                obstruction["obstacle"] = dict(geom_id=f.model.geom("overhead").id)
                with self.assertRaises(SkillError):
                    SourceMaterialExtraction(f.adapter, "piece", (), obstruction)

    def test_failure_chain_keeps_source_assistance_as_last_step_before_refusal(self):
        text = SEGMENTS.read_text()
        route = text.index('expectation["route_attempted"] = True')
        minor = text.index("minor=True)")
        assist = text.index("SourceMaterialExtraction(adapter, name, pairs, obstruction,")
        event = text.index('kind="human_source_extraction_assistance"')
        refusal = text.index('raise SkillError("current recovery segment refused: "+str(failure))')
        self.assertLess(route, minor)
        self.assertLess(minor, assist)
        self.assertLess(assist, event)
        self.assertLess(event, refusal)
        self.assertIn('raise SkillError("current recovery payload sweep intersects "+native.owner)', text)


class HeatApparatus(unittest.TestCase):
    def zone(self, source, center, half):
        return NS(zone=NS(source=source, rot=((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)),
                          center=tuple(center), half=tuple(half)))

    def test_heat_zone_owner_rack_and_volume_are_heat_apparatus(self):
        f = fixture(obstacle="grill")
        overhead, counter = f.model.geom("overhead").id, f.model.geom("counter").id
        self.assertFalse(heat_apparatus_geometry(f.adapter, overhead))
        f.rt.heat_marsh = self.zone("anchor:grill", (0., 0., .0225), (.02, .02, .01))
        self.assertTrue(heat_apparatus_geometry(f.adapter, overhead))
        self.assertFalse(heat_apparatus_geometry(f.adapter, counter))
        f.rt.heat_marsh = self.zone("anchor:grill", (.085, 0., .0085), (.02, .02, .01))
        self.assertTrue(heat_apparatus_geometry(f.adapter, overhead))
        f.rt.heat_marsh = self.zone("site:absent", (0., 0., .012), (.02, .02, .002))
        self.assertTrue(heat_apparatus_geometry(f.adapter, overhead))
        self.assertFalse(heat_apparatus_geometry(f.adapter, counter))
        f.rt.rack_geoms = [{counter}, set()]
        self.assertTrue(heat_apparatus_geometry(f.adapter, counter))

    def test_owner_stand_parts_are_ordinary_fixed_geometry(self):
        from cooke.tasks.smores.recovery_geometry import fixed_geometry
        from cooke.tasks.smores.recovery_segments import _fixture_pass_obstacle
        f = fixture(obstacle="grill")
        overhead = f.model.geom("overhead").id
        for center in ((0., 0., .0245), (0., 0., .5), (.2, 0., .0085)):
            with self.subTest(center=center):
                f.rt.heat_marsh = self.zone("anchor:grill", center, (.02, .02, .01))
                self.assertFalse(heat_apparatus_geometry(f.adapter, overhead))
                self.assertEqual(blocker_descriptor(f.adapter, [overhead])["blocker_role"], "fixture")
                self.assertTrue(fixed_geometry(f.adapter, overhead))
                self.assertTrue(_fixture_pass_obstacle(f.adapter, "piece", overhead))
        f.rt.heat_marsh = self.zone("anchor:grill", (0., 0., .0225), (.02, .02, .01))
        self.assertEqual(blocker_descriptor(f.adapter, [overhead])["blocker_role"], "heat_apparatus")
        self.assertFalse(_fixture_pass_obstacle(f.adapter, "piece", overhead))
        f.rt.heat_marsh = NS(zone=NS(source="site:x", rot=None, center=(0., 0., 0.), half=(1., 1., 1.)))
        self.assertTrue(heat_apparatus_geometry(f.adapter, overhead))


class BlockerRoles(unittest.TestCase):
    def test_robot_human_fixture_and_material_roles(self):
        f = fixture(obstacle="yam_left_gripper")
        robot = blocker_descriptor(f.adapter, ["@geom:%d" % f.model.geom("overhead").id])
        self.assertEqual(robot["blocker_role"], "robot")
        self.assertEqual(robot["blocker_geom"], f.model.geom("overhead").id)
        self.assertEqual((robot["blocker_part"], robot["blocker_side"]), ("gripper", "left"))
        self.assertEqual(robot["blocker_body"], "yam_left_gripper")
        other = fixture(obstacle="base")
        human = blocker_descriptor(other.adapter, [other.model.geom("overhead").id])
        self.assertEqual(human["blocker_role"], "human")
        fixed = blocker_descriptor(f.adapter, [f.model.geom("counter").id])
        self.assertEqual(fixed["blocker_role"], "fixture")
        self.assertNotIn("blocker_part", fixed)
        material = blocker_descriptor(f.adapter, ["piece"])
        self.assertEqual(material["blocker_role"], "material")
        mixed = blocker_descriptor(f.adapter, [f.model.geom("counter").id, f.model.geom("overhead").id])
        self.assertEqual(mixed["blocker_role"], "robot")
        self.assertEqual(len(mixed["blockers"]), 2)

    def test_record_keeps_binding_result_events_and_never_raises(self):
        f = fixture(obstacle="yam_left_gripper")
        geom = f.model.geom("overhead").id
        row = record_blocker(f.adapter, "segment_blocked", [geom], segment="lower",
                             reason=["current recovery payload sweep intersects @geom:%d" % geom])
        self.assertEqual(f.adapter.binding["obstruction_blocker"]["blocker_role"], "robot")
        self.assertEqual(f.adapter.binding["recovery_events"][-1]["branch"], "segment_blocked")
        self.assertEqual(f.rt.events[-1]["kind"], "human_obstruction_blocker")
        self.assertEqual(row["reason"], ["current recovery payload sweep intersects @geom:%d" % geom])
        with patch(GEOMETRY+".blocker_descriptor", side_effect=RuntimeError("broken")):
            row = record_blocker(f.adapter, "segment_blocked", [geom])
        self.assertEqual(row["blocker_role"], "unknown")

    def test_nominal_robot_refusal_reason_is_unchanged_and_carries_roles(self):
        f = fixture(obstacle="yam_left_gripper")
        geom = "@geom:%d" % f.model.geom("overhead").id
        logged = []
        recovery = NS(task="PlaceBottomCracker", item="piece", info={}, progress=None,
                      log=lambda branch, **kw: logged.append(dict(branch=branch, **kw)))
        adapter = f.adapter
        adapter.support_failure = lambda: None
        adapter.original_conflict = lambda: None
        adapter.blockers = lambda stage: [geom]
        adapter.prepare_original_action_pairs = lambda blockers: False
        adapter.defer_to_current_segment = lambda stage, blockers: False
        f.h.original_action_pair_scope = None
        controller = HumanObstructionRecovery(adapter, recovery, dict(world_time_s=30.))
        with self.assertRaisesRegex(SkillError, r"^physical obstruction: protected_or_owned_obstruction$"):
            controller.inspect(f.h)
        row = logged[-1]
        self.assertEqual(row["branch"], "obstruction_blocked")
        self.assertEqual(row["reason"], "protected_or_owned_obstruction")
        self.assertEqual(row["blockers"], [geom])
        self.assertEqual(row["blocker_role"], "robot")
        self.assertEqual(row["blocker_part"], "gripper")
        self.assertEqual(controller.pending["blocker_role"], "robot")
        self.assertEqual(adapter.binding["obstruction_blocker"]["blocker_role"], "robot")

    def test_pre_grasp_fixture_refusal_defers_to_segment_gateway_but_actors_do_not(self):
        f = fixture(obstacle="yam_left_gripper")
        f.h.attached = {}
        counter, overhead = "@geom:%d" % f.model.geom("counter").id, "@geom:%d" % f.model.geom("overhead").id
        self.assertFalse(f.adapter.defer_to_current_segment("pickup", [counter]))
        f.adapter.binding["held_segment_gateway"] = True
        self.assertTrue(f.adapter.defer_to_current_segment("pickup", [counter]))
        self.assertEqual(f.rt.events[-1]["kind"], "human_nominal_pickup_deferred")
        self.assertFalse(f.rt.events[-1]["goal_credit"])
        self.assertFalse(f.adapter.defer_to_current_segment("pickup", [counter, overhead]))
        self.assertFalse(f.adapter.defer_to_current_segment("pickup", ["piece"]))
        with patch(GEOMETRY+".heat_apparatus_geometry", return_value=True):
            self.assertFalse(f.adapter.defer_to_current_segment("pickup", [counter]))
        f.adapter.config = dict(f.adapter.config, nominal_pickup_defer=dict(enabled=False))
        self.assertFalse(f.adapter.defer_to_current_segment("pickup", [counter]))

    def test_held_fixture_pass_qualifies_static_fixtures_only_and_is_bounded(self):
        from cooke.tasks.smores import recovery_segments as segments
        f = fixture(obstacle="yam_left_gripper")
        self.assertTrue(segments._fixture_pass_obstacle(f.adapter, "piece", f.model.geom("counter").id))
        self.assertFalse(segments._fixture_pass_obstacle(f.adapter, "piece", f.model.geom("overhead").id))
        with patch(GEOMETRY+".heat_apparatus_geometry", return_value=True):
            self.assertFalse(segments._fixture_pass_obstacle(f.adapter, "piece", f.model.geom("counter").id))
        f.adapter.config = dict(f.adapter.config, held_fixture_pass=dict(max_depth_m=.05, lease_s=9.))
        cfg = segments._fixture_pass_config(f.adapter)
        self.assertLessEqual(cfg["max_depth_m"], .015)
        self.assertLessEqual(cfg["lease_s"], 2.)
        self.assertLess(cfg["max_elapsed_s"], cfg["lease_s"])
        f.h.attached = {}
        self.assertFalse(segments._fixture_pass_obstacle(f.adapter, "piece", f.model.geom("counter").id))


if __name__ == "__main__":
    unittest.main()
