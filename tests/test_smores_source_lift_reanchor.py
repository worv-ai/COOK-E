"""Real native geometry for the tiny Human-only source-lift correction.

Small XML cases are artificial fixtures, not successful recipe evidence.
Execution belongs to the root-submitted combined regression allocation.
"""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from cooke.human.human_skills import SkillError
from cooke.tasks.smores.material_extraction import (
    SourceLiftReanchor, SourceMaterialExtraction, MaterialExtractionMotion,
)
from cooke.tasks.smores.obstruction_adapter import SmoresObstructionAdapter


def fixture(*, obstacle=None, robot_owner=False, source_z=-.003):
    blocker = '' if obstacle is None else (
        f'<body name="{obstacle}"><geom name="overhead" type="box" '
        'pos="0 0 .0085" size=".05 .05 .003"/></body>')
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <geom name="counter" type="box" pos="0 0 -.05" size=".3 .3 .05"/>
      <geom name="source" type="box" pos="0 0 {source_z}" size=".06 .06 .001"/>
      <body name="wrist" pos="0 0 .003"><joint name="wrist_z" type="slide" axis="0 0 1"/>
        <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/></body>
      <body name="piece" pos="0 0 .003"><freejoint/>
        <geom name="piece_geom" type="box" size=".0225 .0225 .002" mass=".01"/>
      </body>'''+blocker+'''</worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    h = NS(model=model, data=data, attached={"piece": ("l", np.zeros(3), np.eye(3))},
           hand_geoms={}, recovery_pair_lease=None, queue=[])
    h._hand_pose = lambda hand: (data.xpos[model.body("wrist").id].copy(), np.eye(3))
    rt = NS(model=model, data=data, materials={"piece": dict(source_container="source",
        source_side="human", kind="cracker")}, items={}, events=[], material_used=set(),
        body=lambda name: model.body(name).id, pos=lambda name: data.xpos[model.body(name).id].copy(),
        manipulable_items=lambda: ["piece"], material_in_supply=lambda name: True,
        in_assembly=lambda name: False, material_measure=lambda name: NS(hot=False, in_discard=False),
        claims=NS(owners=lambda key: set()), external_held=set(),
        attached=lambda: set(h.attached), support=NS(support_geoms=lambda runtime, name: {model.geom("source").id}),
        sessions=NS(state={}))
    rt.actors = [dict(id="0", kind="robot" if robot_owner else "human", human=h)]
    skills = NS(runtime=rt, human=h, rotation=lambda name: data.xmat[model.body(name).id].reshape(3, 3).copy())
    adapter = SmoresObstructionAdapter(skills, "PlaceBottomCracker",
        dict(actor="0", item="s02", plate=2, material="piece"), dict(clearance_m=.001))
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    address = int(model.jnt_qposadr[model.body_jntadr[model.body("piece").id]])
    scratch.qpos[address+2] -= .002
    mujoco.mj_kinematics(model, scratch)
    payload, counter = model.geom("piece_geom").id, model.geom("counter").id
    gap = float(mujoco.mj_geomDistance(model, scratch, payload, counter, .05, None))
    obstruction = dict(frame_index=0, estimated_elapsed_s=0., material="piece",
        native_gap_m=gap, native_joint_frame_endpoint_position=[0., 0., .001],
        native_joint_frame_endpoint_rotation=np.eye(3).tolist(),
        payload=dict(geom_id=payload), obstacle=dict(geom_id=counter))
    return NS(model=model, data=data, h=h, rt=rt, adapter=adapter, obstruction=obstruction,
              scratch=scratch, address=address, pair=(payload, counter))


class StrictSourceLift(unittest.TestCase):
    def setUp(self):
        self.callback = mujoco.get_mjcb_contactfilter()
        mujoco.set_mjcb_contactfilter(None)

    def tearDown(self):
        mujoco.set_mjcb_contactfilter(self.callback)

    def extraction(self, f):
        return SourceLiftReanchor(f.adapter, "piece", f.obstruction, (lambda h: {},))

    def test_source_normalization_reports_only_the_current_segment(self):
        f = fixture()
        x = self.extraction(f)
        motion = MaterialExtractionMotion(x, lambda h: None)
        x.separated, x.violation = lambda: True, lambda: None
        motion.controller.handle = NS(certificate=None)
        effect = motion.native_effect()
        self.assertTrue(effect["segment_satisfied"])
        self.assertFalse(effect["task_satisfied"])

    def test_refused_normalization_resumes_the_shared_fallback(self):
        f = fixture()
        resumed = lambda h: None
        motion = MaterialExtractionMotion(self.extraction(f), lambda h: None, blocked=resumed)
        f.adapter.skills.call = lambda fn: dict(kind="call", fn=fn)
        with patch.object(motion.controller, "advance", return_value=NS(status="blocked", certificate=None)):
            motion.poll(f.h)
        self.assertIs(f.h.queue[0]["fn"], resumed)
        self.assertIsNone(f.h.recovery_motion_service)

    def test_shallow_permission_rejects_a_fixed_pair_and_deeper_loose_overlap(self):
        from cooke.tasks.smores.recovery_geometry import NativeClearance

        f = fixture()
        native = NativeClearance(f.adapter, f.scratch, allow_loose=True)
        pose = f.rt.pos("piece"), np.eye(3)
        self.assertFalse(native.certify("piece", *f.pair, pose, pose, .04, allowed_overlap_m=.001))
        native.gap = lambda *args: -.002
        with patch("cooke.tasks.smores.recovery_geometry.fixed_geometry", return_value=False), \
             patch("cooke.tasks.smores.recovery_geometry.loose_human_material_pair",
                   return_value="loose"):
            self.assertFalse(native.certify("piece", *f.pair, pose, pose, .04, allowed_overlap_m=.001))

    def test_recorded_kind_of_first_fk_dip_needs_positive_native_clearance(self):
        f = fixture()
        before = (f.data.qpos.copy(), f.data.qvel.copy(), f.model.geom_contype.copy(),
                  f.model.geom_conaffinity.copy(), deepcopy(f.h.attached))
        x = self.extraction(f)
        self.assertAlmostEqual(f.obstruction["native_gap_m"], -.001, places=7)
        self.assertAlmostEqual(x.rise_m, .0022, places=7)
        gaps = x.check_translation(np.array([0., 0., x.rise_m]))
        self.assertTrue(all(g >= x.clearance_m for g in gaps.values()))
        self.assertFalse(x.measurement["pair_lease"])
        for actual, expected in zip((f.data.qpos, f.data.qvel, f.model.geom_contype, f.model.geom_conaffinity), before[:4]):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(f.h.attached["piece"][1], before[4]["piece"][1])
        np.testing.assert_array_equal(f.h.attached["piece"][2], before[4]["piece"][2])
        self.assertIsNone(mujoco.get_mjcb_contactfilter())

    def test_actual_table_penetration_cannot_be_relabelled_as_initial_mismatch(self):
        f = fixture()
        f.data.qpos[f.address+2] = .001
        mujoco.mj_forward(f.model, f.data)
        f.obstruction["native_joint_frame_endpoint_position"][2] = 0.
        with self.assertRaises(SkillError):
            self.extraction(f)

    def test_changed_first_frame_geometry_witness_is_not_assumed_current(self):
        f = fixture()
        f.model.geom_pos[f.model.geom("counter").id, 2] -= .001
        mujoco.mj_forward(f.model, f.data)
        with self.assertRaisesRegex(SkillError, "witness changed"):
            self.extraction(f)

    def test_actual_edge_footprint_qualifies_only_the_strict_clear_source(self):
        f = fixture()
        f.model.geom_pos[f.model.geom("counter").id, 1] = -.310345475
        mujoco.mj_forward(f.model, f.data)
        with self.assertRaisesRegex(SkillError, "non-support"):
            SourceMaterialExtraction(f.adapter, "piece", (), f.obstruction)
        x = self.extraction(f)
        self.assertTrue(x.source_overlaps_support(f.adapter.geom_box(f.pair[1])))
        self.assertTrue(all(gap >= x.clearance_m for gap in x.check_translation(
            np.array([0., 0., x.rise_m])).values()))
        self.assertIsNone(f.h.recovery_pair_lease)

    def test_disjoint_source_footprint_never_qualifies(self):
        f = fixture()
        f.model.geom_pos[f.model.geom("counter").id, 1] = -.34
        mujoco.mj_forward(f.model, f.data)
        with self.assertRaisesRegex(SkillError, "non-support"):
            self.extraction(f)

    def test_one_measured_rise_keeps_qualified_source_clear_at_predicted_fk(self):
        f = fixture(source_z=.0001)
        x = self.extraction(f)
        source_pair = (f.pair[0], f.model.geom("source").id)
        key = ":".join(map(str, source_pair))
        self.assertIn(key, x.measurement["required_source_gaps_m"], x.measurement)
        self.assertGreater(x.rise_m, x.measurement["initial_rise_m"])
        self.assertLessEqual(x.rise_m, .006)
        self.assertAlmostEqual(x.measurement["required_source_gaps_m"][key], .0012)
        self.assertGreaterEqual(x.measurement["raised_source_fk_gaps_m"][key], .0012)
        self.assertTrue(x.check_translation(np.array([0., 0., x.rise_m])))
        self.assertIsNone(f.h.recovery_pair_lease)

    def test_clear_authored_source_lift_has_no_reanchor(self):
        from cooke.tasks.smores.recovery_segments import checked_steps
        f = fixture()
        h, rt = f.h, f.rt
        rt.claims.history, rt.heat = [], NS(snapshot=lambda: {})
        h.body = NS(names=["wrist_z"], state=np.zeros(1))
        h.body.joints = lambda: h.body.state.copy()
        h.natural, h.force_side = NS(pending=None), None
        h.hand_body = {"l": f.model.body("wrist").id}
        h.objects_h, h.frame_interval = lambda: {}, lambda *args: .04
        def move(*args):
            h.body.state = np.array([.02])
            return [h.body.state.copy()], [], "accepted"
        h._move = move
        def preview(step, *, prepare=None):
            state = h.body.state.copy()
            try:
                if prepare: prepare(h)
                step(h)
                return True
            except SkillError:
                return False
            finally:
                h.body.state = state
        h.preview_reach = preview
        f.adapter.skills.call = lambda fn: dict(kind="call", fn=fn)
        commands = (lambda driver: {},)
        phases = checked_steps(f.adapter, [dict(kind="steps", steps=commands,
            name="raise ingredient clear of supply", source_material_lift=True)],
            original_task="PlaceBottomCracker", original_item="s02")
        before = f.data.qpos.copy()
        with patch("cooke.tasks.smores.material_extraction.SourceLiftReanchor",
                   side_effect=AssertionError("clear authored lift entered correction")):
            phases[0]["fn"](h)
        self.assertTrue(f.adapter.binding["segment_previews"][-1]["ok"])
        self.assertNotIn("source_reanchor_declined", f.adapter.binding)
        self.assertFalse(rt.events)
        self.assertFalse(h.queue)
        self.assertIsNone(h.recovery_pair_lease)
        np.testing.assert_array_equal(f.data.qpos, before)

    def test_overhead_fixture_robot_and_human_remain_obstacles(self):
        for name in ("grill", "yam_peer", "base"):
            with self.subTest(obstacle=name):
                f = fixture(obstacle=name)
                x = self.extraction(f)
                before = f.data.qpos.copy()
                with self.assertRaises(SkillError):
                    x.check_translation(np.array([0., 0., x.rise_m]))
                np.testing.assert_array_equal(f.data.qpos, before)
                self.assertIsNone(f.h.recovery_pair_lease)

    def test_late_frame_deep_large_unknown_and_nonrotation_predictions_refuse(self):
        changes = (dict(frame_index=1), dict(native_gap_m=-.003),
                   dict(native_joint_frame_endpoint_position=[.02, 0., .001]),
                   dict(native_joint_frame_endpoint_position=[0., 0., float("nan")]),
                   dict(native_joint_frame_endpoint_rotation=np.zeros((3, 3)).tolist()))
        for change in changes:
            with self.subTest(change=change):
                f = fixture()
                f.obstruction.update(change)
                with self.assertRaises(SkillError):
                    self.extraction(f)

    def test_robot_owner_and_changed_partner_ownership_refuse(self):
        with self.assertRaises(SkillError):
            self.extraction(fixture(robot_owner=True))
        f = fixture()
        x = self.extraction(f)
        f.rt.claims.owners = lambda key: {"robot"} if key in ("piece", "material/piece") else set()
        self.assertIsNotNone(x.violation())

    def test_changed_grasp_is_not_reanchored_and_normal_mode_cannot_lease(self):
        f = fixture()
        x = self.extraction(f)
        f.h.attached["piece"] = ("r", np.zeros(3), np.eye(3))
        self.assertIsNotNone(x.violation())
        motion = MaterialExtractionMotion(x, lambda h: None)
        self.assertEqual(list(motion.normal_candidates({})), [dict(attachment_up_m=x.rise_m)])
        self.assertEqual(list(motion.assisted_candidates({}, [])), [])
        sentinel = object()
        f.h.recovery_pair_lease = sentinel
        motion.restore("normal branch completed")
        self.assertIs(f.h.recovery_pair_lease, sentinel)

    def test_correction_bound_and_measurement_are_data_not_geometry_ids(self):
        f = fixture()
        x = self.extraction(f)
        with self.assertRaises(SkillError):
            x.check_translation(np.array([0., 0., .0061]))
        self.assertEqual(x.measurement["maximum_reanchor_m"], .006)
        self.assertIn("actual_wrist_rotation", x.measurement)
        self.assertIn("first_predicted_position_m", x.measurement)


if __name__ == "__main__":
    unittest.main()
