"""Native exact-pair counterexamples for departing an observed supply contact.

XML arrangements are test fixtures. The production guard writes private scratch
poses only; these tests never step or change a live recovery world.
"""
from types import SimpleNamespace as NS
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cooke.human.human_obstruction_recovery import CollisionBox
from cooke.human.human_skills import SkillError
from cooke.tasks.smores.recovery_segments import _SourceContactEscape
from cooke.tasks.smores.material_extraction import SourceMaterialExtraction, MaterialExtractionLease
from cooke.human.contact_rules import ContactPolicy


def fixture(*, gap=-.00005, angle=30., declared=True, jointed=False, peer=False, mesh=False,
            neighbor=False, neighbor_gap=.0000837705933, neighbor_contacts=True, touching=False, fixed_actor=None):
    rotation = Rotation.from_euler("x", angle, degrees=True).as_matrix()
    normal = rotation[:, 2]
    position = normal*(.005+.003+gap)
    quat = " ".join(map(str, Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]))
    asset = ('<asset><mesh name="source_mesh" vertex="-.08 -.08 -.005 .08 -.08 -.005 '
             '.08 .08 -.005 -.08 .08 -.005 -.08 -.08 .005 .08 -.08 .005 '
             '.08 .08 .005 -.08 .08 .005"/></asset>') if mesh else ''
    shape = 'type="mesh" mesh="source_mesh"' if mesh else 'type="box" size=".08 .08 .005"'
    source = f'<geom name="source" {shape} quat="{quat}"/>'
    if jointed:
        source = '<body name="moving_source"><joint type="slide" axis="1 0 0"/>'+source+'</body>'
    contact_options = '' if neighbor_contacts else 'contype="0" conaffinity="0"'
    neighbor_body = (f'<body name="neighbor" pos="{position[0]+.012+neighbor_gap} {position[1]} {position[2]}">'
                     f'<freejoint/><geom name="neighbor_geom" type="box" size=".006 .006 .003" mass=".01" {contact_options}/>'
                     '</body>') if neighbor else ''
    touching_body = (f'<body name="touching" pos="{position[0]-.012+.0000102313957} {position[1]} {position[2]}">'
                     '<freejoint/><geom name="touching_geom" type="box" size=".006 .006 .003" mass=".01"/>'
                     '</body>') if touching else ''
    counter = '<geom name="unobserved" type="box" pos="1 0 0" size=".01 .01 .01"/>'
    if fixed_actor:
        counter = f'<body name="{fixed_actor}">{counter}</body>'
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><option gravity="0 0 0"/>{asset}<worldbody>
      {source}
      <body name="piece" pos="{' '.join(map(str, position))}" quat="{quat}">
        <freejoint/><geom name="piece_geom" type="box" size=".006 .006 .003" mass=".01"/>
      </body>{neighbor_body}{touching_body}{counter}
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    scratch.mocap_pos[:] = data.mocap_pos
    scratch.mocap_quat[:] = data.mocap_quat
    body = model.body("piece").id
    source_geom, own_geom = model.geom("source").id, model.geom("piece_geom").id
    rt = NS(model=model, data=data, materials={"piece": {"source_container": "source" if declared else None,
        "source_side": "human", "kind": "cracker"}}, body=lambda name: model.body(name).id,
        pos=lambda name: data.xpos[model.body(name).id].copy(), material_in_supply=lambda name: True,
        support=NS(support_geoms=lambda runtime, name: {source_geom}), actors=[],
        attached=lambda: {"piece"}, material_used=set(), in_assembly=lambda name: False,
        speed=lambda name: 0., claims=NS(owners=lambda key: set()), external_held=set())
    if neighbor:
        rt.materials["neighbor"] = dict(source_container="source", source_side="human", kind="cracker")
    if touching:
        rt.materials["touching"] = dict(source_container="source", source_side="human", kind="cracker")
    adapter = NS(runtime=rt, actor="0", payload=lambda name: [name],
                 geoms=lambda name: [model.geom(name+"_geom").id],
                 _geom_owners={own_geom: "piece", **({source_geom: "other_material"} if peer else {})})
    if neighbor:
        adapter._geom_owners[model.geom("neighbor_geom").id] = "neighbor"
    if touching:
        adapter._geom_owners[model.geom("touching_geom").id] = "touching"
    def box(geom):
        r = data.geom_xmat[geom].reshape(3, 3).copy()
        return CollisionBox(data.geom_xpos[geom]+r@model.geom_aabb[geom, :3],
                            model.geom_aabb[geom, 3:].copy(), r, geom, "@geom:"+str(geom))
    return NS(model=model, data=data, scratch=scratch, adapter=adapter, box=box, position=data.xpos[body].copy(),
        rotation=data.xmat[body].reshape(3, 3).copy(), normal=normal,
        carried=box(own_geom), source=box(source_geom), other=box(model.geom("unobserved").id))


class NativeSourceContact(unittest.TestCase):
    def setUp(self):
        self.callback = mujoco.get_mjcb_contactfilter()
        mujoco.set_mjcb_contactfilter(None)

    def tearDown(self):
        mujoco.set_mjcb_contactfilter(self.callback)

    def guard(self, **kwargs):
        f = fixture(**kwargs)
        return f, _SourceContactEscape(f.adapter, "piece", f.scratch)

    def check(self, f, guard, position=None, *, rotation=None, seconds=0., source=None):
        return guard.check(f.carried, f.source if source is None else source,
            (f.position if position is None else position, f.rotation if rotation is None else rotation), seconds)

    def test_actual_tilted_source_contact_can_depart_without_flat_top_exemption(self):
        f, guard = self.guard()
        self.assertGreater(f.data.ncon, 0)
        self.assertEqual(len(guard.rows), 1)
        self.assertTrue(f.carried.intersects(f.source, .0002))
        self.assertGreater(f.source.bounds[1][2], f.carried.bounds[0][2]+.001)
        self.assertTrue(self.check(f, guard))
        self.assertTrue(self.check(f, guard, f.position+f.normal*.003, seconds=.2))
        guard.finish()
        self.assertTrue(guard.summary()[0]["cleared"])
        self.assertGreater(guard.summary()[0]["final_gap_m"], .002)

    def test_query_uses_actual_fk_sample_pose_in_private_data_not_stale_live_piece(self):
        f, guard = self.guard()
        before = (f.data.qpos.copy(), f.data.qvel.copy(), f.data.eq_active.copy(), f.data.time,
                  f.model.geom_contype.copy(), f.model.geom_conaffinity.copy(), mujoco.get_mjcb_contactfilter())
        target = f.position+f.normal*.004
        self.assertTrue(self.check(f, guard, target))
        np.testing.assert_allclose(f.scratch.xpos[f.model.body("piece").id], target, atol=1e-12)
        np.testing.assert_array_equal(f.data.qpos, before[0])
        np.testing.assert_array_equal(f.data.qvel, before[1])
        np.testing.assert_array_equal(f.data.eq_active, before[2])
        self.assertEqual(f.data.time, before[3])
        np.testing.assert_array_equal(f.model.geom_contype, before[4])
        np.testing.assert_array_equal(f.model.geom_conaffinity, before[5])
        self.assertIs(mujoco.get_mjcb_contactfilter(), before[6])

    def test_deep_unobserved_jointed_peer_or_nonupward_contacts_gain_no_departure(self):
        for kwargs in (dict(gap=-.003), dict(gap=.003), dict(declared=False),
                       dict(jointed=True), dict(peer=True), dict(angle=90.)):
            with self.subTest(kwargs=kwargs):
                f, guard = self.guard(**kwargs)
                self.assertFalse(guard.rows)
                self.assertFalse(self.check(f, guard))

    def test_unobserved_other_geometry_keeps_ordinary_collision_check(self):
        f, guard = self.guard()
        self.assertFalse(self.check(f, guard, source=f.other))
        self.assertEqual(guard.summary()[0]["samples"], 0)

    def test_deeper_motion_is_refused_and_live_state_is_unchanged(self):
        f, guard = self.guard()
        before = f.data.qpos.copy()
        self.assertTrue(self.check(f, guard))
        with self.assertRaisesRegex(SkillError, "worsened measured contact"):
            self.check(f, guard, f.position-f.normal*.0002, seconds=.1)
        self.assertLess(guard.summary()[0]["last_sample"]["native_gap_m"], guard.summary()[0]["initial_gap_m"])
        self.assertLess(min(guard.summary()[0]["last_sample"]["outward_m"]), 0.)
        np.testing.assert_array_equal(f.data.qpos, before)

    def test_tangential_or_stationary_motion_cannot_certify_departure(self):
        for displacement in (np.zeros(3), np.array([.003, 0., 0.])):
            with self.subTest(displacement=displacement):
                f, guard = self.guard()
                self.assertTrue(self.check(f, guard, f.position+displacement, seconds=.1))
                with self.assertRaisesRegex(SkillError, "did not actually separate"):
                    guard.finish()

    def test_cleared_pair_cannot_reenter_or_reopen_original_exemption(self):
        f, guard = self.guard()
        self.assertTrue(self.check(f, guard, f.position+f.normal*.003, seconds=.1))
        guard.finish()
        with self.assertRaisesRegex(SkillError, "reentered cleared contact"):
            self.check(f, guard, f.position+f.normal*.0002, seconds=.2)

    def test_initial_escape_has_finite_distance_rotation_and_time_bounds(self):
        cases = ((np.array([.04, 0., 0.]), None, .1),
                 (np.zeros(3), 20., .1),
                 (np.zeros(3), None, 2.1))
        for displacement, delta, seconds in cases:
            with self.subTest(seconds=seconds, displacement=displacement, rotation=delta):
                f, guard = self.guard()
                target_rotation = f.rotation if delta is None else \
                    Rotation.from_rotvec(f.normal*np.deg2rad(delta)).as_matrix()@f.rotation
                np.testing.assert_allclose(target_rotation[:, 2], f.source.rotation[:, 2], atol=1e-12)
                with self.assertRaisesRegex(SkillError, "bound"):
                    self.check(f, guard, f.position+displacement,
                        rotation=target_rotation, seconds=seconds)

    def test_unknown_fk_pose_is_not_assumed_to_be_clear(self):
        f, guard = self.guard()
        with self.assertRaisesRegex(SkillError, "unknown actual FK pose"):
            self.check(f, guard, np.full(3, np.nan))

    def test_measured_positive_near_source_pair_can_depart_without_native_contact(self):
        for mesh in (False, True):
            with self.subTest(mesh=mesh):
                f, guard = self.guard(gap=.000009557, angle=0., mesh=mesh)
                self.assertEqual(f.data.ncon, 0)
                self.assertEqual(len(guard.rows), 1)
                self.assertTrue(f.carried.intersects(f.source, .0002))
                before = f.data.qpos.copy()
                self.assertTrue(self.check(f, guard))
                self.assertTrue(self.check(f, guard, f.position+f.normal*.003, seconds=.2))
                guard.finish()
                row = guard.summary()[0]
                self.assertIn("not an observed contact", row["qualification"])
                self.assertTrue(row["cleared"])
                self.assertGreater(row["final_gap_m"], .003)
                np.testing.assert_array_equal(f.data.qpos, before)

    def test_near_pair_requires_actual_clearance_band_and_declared_static_upward_source(self):
        for kwargs in (dict(gap=.0003), dict(declared=False), dict(jointed=True),
                       dict(peer=True), dict(angle=90.)):
            with self.subTest(kwargs=kwargs):
                f, guard = self.guard(**dict(dict(gap=.00001), **kwargs))
                self.assertFalse(guard.rows)
                self.assertFalse(self.check(f, guard))

    def test_positive_near_pair_cannot_deepen_into_source_or_reenter_after_clearance(self):
        f, guard = self.guard(gap=.00001, angle=0.)
        with self.assertRaisesRegex(SkillError, "worsened measured contact"):
            self.check(f, guard, f.position-f.normal*.00002, seconds=.1)
        f, guard = self.guard(gap=.00001, angle=0.)
        self.assertTrue(self.check(f, guard, f.position+f.normal*.003, seconds=.1))
        guard.finish()
        with self.assertRaisesRegex(SkillError, "reentered cleared contact"):
            self.check(f, guard, f.position, seconds=.2)

    def test_positive_lateral_same_source_sibling_requires_native_end_separation(self):
        f, guard = self.guard(gap=.00001, angle=0., neighbor=True)
        sibling = f.box(f.model.geom("neighbor_geom").id)
        self.assertTrue(f.carried.intersects(sibling, .0002))
        self.assertTrue(self.check(f, guard, source=sibling))
        with self.assertRaisesRegex(SkillError, "did not actually separate"):
            guard.finish()
        self.assertTrue(self.check(f, guard, f.position+[0., 0., .008], seconds=.2, source=sibling))
        guard.finish()
        row = next(row for row in guard.summary() if row["source_geom"] == sibling.geom)
        self.assertIn("same-source sibling", row["qualification"])
        self.assertTrue(row["cleared"])
        self.assertGreater(row["final_gap_m"], .001)

    def test_sibling_departure_protects_source_identity_ownership_usage_and_partner_guard(self):
        for issue in ("source", "side", "kind", "held", "claim", "used", "assembly",
                      "moving", "unknown_motion", "deep", "partner"):
            with self.subTest(issue=issue):
                f = fixture(gap=.00001, angle=0., neighbor=True,
                            neighbor_gap=-.002 if issue == "deep" else .0000837705933)
                rt = f.adapter.runtime
                if issue in ("source", "side", "kind"):
                    key = {"source": "source_container", "side": "source_side", "kind": "kind"}[issue]
                    rt.materials["neighbor"][key] = "other"
                elif issue == "held":
                    rt.external_held.add("neighbor")
                elif issue == "claim":
                    rt.claims.owners = lambda key: {"actor:1"} if key == "material/neighbor" else set()
                elif issue == "used":
                    rt.material_used.add("neighbor")
                elif issue == "assembly":
                    rt.in_assembly = lambda name: name == "neighbor"
                elif issue == "moving":
                    rt.speed = lambda name: .06
                elif issue == "unknown_motion":
                    rt.speed = lambda name: float("nan")
                elif issue == "deep":
                    pass
                else:
                    from unittest.mock import patch
                    with patch("cooke.tasks.smores.repair.partner_conflict",
                               return_value="Robot is contacting the target"):
                        guard = _SourceContactEscape(f.adapter, "piece", f.scratch)
                    self.assertNotIn((f.carried.geom, f.model.geom("neighbor_geom").id), guard.rows)
                    continue
                guard = _SourceContactEscape(f.adapter, "piece", f.scratch)
                self.assertNotIn((f.carried.geom, f.model.geom("neighbor_geom").id), guard.rows)

    def test_positive_lateral_sibling_cannot_close_gap_or_reenter(self):
        for initial_gap in (.0000837705933, -.0000102313957):
            for cleared in (False, True):
                with self.subTest(cleared=cleared, gap=initial_gap):
                    f, guard = self.guard(gap=.00001, angle=0., neighbor=True, neighbor_gap=initial_gap)
                    sibling = f.box(f.model.geom("neighbor_geom").id)
                    if cleared:
                        self.assertTrue(self.check(f, guard, f.position+[0., 0., .008], seconds=.1, source=sibling))
                        target, reason = f.position, "reentered"
                    else:
                        target, reason = f.position+[.00002, 0., 0.], "worsened"
                    with self.assertRaisesRegex(SkillError, reason):
                        self.check(f, guard, target, seconds=.2, source=sibling)

    def test_mixed_source_fixture_positive_lateral_and_observed_shallow_sibling_are_classified_together(self):
        f, guard = self.guard(gap=-.00001, angle=0., neighbor=True, touching=True)
        obstacles = [f.source, f.box(f.model.geom("neighbor_geom").id), f.box(f.model.geom("touching_geom").id)]
        self.assertEqual(len(guard.rows), 3)
        audit = {row["source_geom"]: row for row in guard.classifications}
        self.assertEqual(set(audit), {box.geom for box in obstacles})
        self.assertTrue(all(row["qualified"] for row in audit.values()))
        contact = audit[obstacles[-1].geom]
        self.assertTrue(contact["observed_contact"])
        self.assertAlmostEqual(contact["native_gap_m"], -.0000102313957, places=9)
        self.assertTrue(all(abs(normal[2]) < .1 for normal in contact["contact_normals"]))
        before = (f.data.qpos.copy(), f.data.qvel.copy(), f.model.geom_contype.copy(),
                  f.model.geom_conaffinity.copy(), mujoco.get_mjcb_contactfilter())
        for box in obstacles:
            self.assertTrue(self.check(f, guard, f.position+[0., 0., .008], seconds=.2, source=box))
        guard.finish()
        self.assertTrue(all(row["used"] and row["cleared"] for row in guard.summary()))
        np.testing.assert_array_equal(f.data.qpos, before[0])
        np.testing.assert_array_equal(f.data.qvel, before[1])
        np.testing.assert_array_equal(f.model.geom_contype, before[2])
        np.testing.assert_array_equal(f.model.geom_conaffinity, before[3])
        self.assertIs(mujoco.get_mjcb_contactfilter(), before[4])

    def assisted_fixture(self, *, fixed_actor=None):
        f = fixture(angle=0., neighbor=True, touching=True, fixed_actor=fixed_actor)
        counter = f.other.geom
        f.model.geom_pos[counter] = [0., 0., -.006]
        mujoco.mj_forward(f.model, f.data)
        f.scratch.qpos[:] = f.data.qpos
        human = NS(attached={"piece": ("l", np.zeros(3), np.eye(3))}, hand_geoms={})
        rt = f.adapter.runtime
        rt.actors, rt.events = [dict(id="0", kind="human", human=human)], []
        f.adapter.human, f.adapter.geom_box = human, f.box
        f.adapter.skills = NS(rotation=lambda name: f.data.xmat[rt.body(name)].reshape(3, 3).copy())
        guard = _SourceContactEscape(f.adapter, "piece", f.scratch)
        q = int(f.model.jnt_qposadr[f.model.body_jntadr[rt.body("piece")]])
        f.scratch.qpos[q:q+3] = f.position+[0., 0., -.0066]
        mujoco.mj_kinematics(f.model, f.scratch)
        gap = float(mujoco.mj_geomDistance(f.model, f.scratch, f.carried.geom, counter, .05, None))
        obstruction = dict(payload=dict(geom_id=f.carried.geom), obstacle=dict(geom_id=counter), native_gap_m=gap)
        f.adapter.config = dict(clearance_m=.001)
        return f, guard, obstruction, q

    def test_assisted_source_qualifies_complete_set_and_measured_static_dip(self):
        f, guard, obstruction, _ = self.assisted_fixture()
        extraction = SourceMaterialExtraction(f.adapter, "piece", guard.rows, obstruction)
        expected = {tuple(sorted(pair)) for pair in guard.rows}
        expected.add(tuple(sorted((f.carried.geom, f.other.geom))))
        self.assertEqual(extraction.pairs, expected)
        self.assertGreater(extraction.initial[tuple(sorted((f.carried.geom, f.other.geom)))], 0.)
        self.assertLess(obstruction["native_gap_m"], -.005)
        np.testing.assert_allclose(extraction.target()[0], f.position+[0., 0., .08])
        self.assertFalse(extraction.separated())

    def test_native_assisted_tracking_dip_then_separation_restores_only_exact_pairs(self):
        f, guard, obstruction, q = self.assisted_fixture()
        extraction = SourceMaterialExtraction(f.adapter, "piece", guard.rows, obstruction)
        masks = f.model.geom_contype.copy(), f.model.geom_conaffinity.copy()
        policy = ContactPolicy(f.model, backend="native")
        lease = MaterialExtractionLease(extraction, policy)
        try:
            lease.begin(0., "native fixture normal FK would penetrate counter")
            f.data.qpos[q:q+3] = f.position+[0., 0., -.0066]
            mujoco.mj_forward(f.model, f.data)
            self.assertIsNone(extraction.violation())
            lease.tick(.1)
            self.assertTrue(lease.active)
            actual_contacts = {tuple(sorted((int(c.geom1), int(c.geom2)))) for c in f.data.contact[:f.data.ncon]}
            self.assertFalse(actual_contacts & extraction.pairs)
            f.data.qpos[q:q+3] = f.position+[0., 0., .02]
            mujoco.mj_forward(f.model, f.data)
            self.assertTrue(extraction.separated())
            lease.tick(.3)
            self.assertFalse(lease.active)
            self.assertNotIn(lease.owner, policy.exclusions)
            np.testing.assert_array_equal(f.model.geom_contype, masks[0])
            np.testing.assert_array_equal(f.model.geom_conaffinity, masks[1])
        finally:
            lease.close("fixture finally")
            policy.close()

    def test_assisted_source_refuses_actor_ownership_and_excursion_bounds(self):
        for fixed_actor in ("yam_fixed_base", "other__base"):
            with self.subTest(fixed_actor=fixed_actor):
                f, guard, obstruction, _ = self.assisted_fixture(fixed_actor=fixed_actor)
                with self.assertRaisesRegex(SkillError, "Robot or Human"):
                    SourceMaterialExtraction(f.adapter, "piece", guard.rows, obstruction)
        f, guard, obstruction, q = self.assisted_fixture()
        f.adapter.runtime.actors[0]["kind"] = "robot"
        with self.assertRaisesRegex(SkillError, "Human"):
            SourceMaterialExtraction(f.adapter, "piece", guard.rows, obstruction)
        f.adapter.runtime.actors[0]["kind"] = "human"
        f.adapter.runtime.external_held = {"piece"}
        with self.assertRaisesRegex(SkillError, "Human"):
            SourceMaterialExtraction(f.adapter, "piece", guard.rows, obstruction)
        f.adapter.runtime.external_held = set()
        extraction = SourceMaterialExtraction(f.adapter, "piece", guard.rows, obstruction)
        f.data.qpos[q:q+3] = f.position+[0., 0., -.0101]
        mujoco.mj_forward(f.model, f.data)
        self.assertIsNotNone(extraction.violation())
        f.data.qpos[q:q+3] = f.position+[.031, 0., 0.]
        mujoco.mj_forward(f.model, f.data)
        self.assertIsNotNone(extraction.violation())

    def attachment_fixture(self):
        f, guard, obstruction, q = self.assisted_fixture()
        adapter, h, rt = f.adapter, f.adapter.human, f.adapter.runtime
        adapter.boxes = lambda name: [f.box(g) for g in adapter.geoms(name)]
        adapter.world_boxes = lambda names: [f.box(g) for g in range(f.model.ngeom)
                                             if g != f.carried.geom]
        h._hand_pose = lambda hand: (f.position.copy(), np.eye(3))
        h.measured_pinch = lambda hand: f.position.copy()
        h.objects_h = lambda: {"piece": rt.pos("piece")}
        h.frame = NS(world_point=lambda point: point, rotation=lambda rotation: rotation)
        h.validate_attachment_access = lambda hand, name: None
        def carry():
            f.data.qpos[q:q+3] = f.position+h.attached["piece"][1]
        h._carry, h.sync_pose = carry, lambda: None
        h.queue, h.wrist_rotation = [], {}
        adapter.skills.call, adapter.skills.pause = lambda fn: fn, lambda seconds: dict(kind="pause", duration=seconds)
        return f, SourceMaterialExtraction(adapter, "piece", guard.rows, obstruction), q

    def test_bounded_attachment_translation_is_private_and_rejoin_requires_actual_clearance(self):
        f, extraction, q = self.attachment_fixture()
        before = (f.data.qpos.copy(), f.data.qvel.copy(), f.model.geom_contype.copy(),
                  f.model.geom_conaffinity.copy(), mujoco.get_mjcb_contactfilter())
        self.assertTrue(extraction.check_translation(np.array([0., 0., .022]), assisted=True))
        with self.assertRaisesRegex(SkillError, "clearance|geometry"):
            extraction.check_translation(np.array([0., 0., -.022]), assisted=False)
        with self.assertRaisesRegex(SkillError, "30mm"):
            extraction.check_translation(np.array([0., 0., .031]), assisted=True)
        np.testing.assert_array_equal(f.data.qpos, before[0])
        np.testing.assert_array_equal(f.data.qvel, before[1])
        np.testing.assert_array_equal(f.model.geom_contype, before[2])
        np.testing.assert_array_equal(f.model.geom_conaffinity, before[3])
        self.assertIs(mujoco.get_mjcb_contactfilter(), before[4])
        f.data.qpos[q:q+3] = f.position+[0., 0., .1]
        mujoco.mj_forward(f.model, f.data)
        self.assertTrue(extraction.check_translation(np.array([0., 0., -.022]), assisted=False))

    def test_actual_attachment_increments_and_clear_rejoin_preserve_measured_coupling(self):
        f, extraction, q = self.attachment_fixture()
        h = f.adapter.human
        for phase in extraction.correction_phases(np.array([0., 0., .022])):
            if callable(phase):
                phase(h)
        np.testing.assert_allclose(f.adapter.runtime.pos("piece"), f.position+[0., 0., .022])
        self.assertTrue(extraction.separated())
        hand_position = f.position+[0., 0., .08]
        h._hand_pose = lambda hand: (hand_position.copy(), np.eye(3))
        h.measured_pinch = lambda hand: hand_position.copy()
        h._carry = lambda: f.data.qpos.__setitem__(slice(q, q+3), hand_position+h.attached["piece"][1])
        h._carry()
        mujoco.mj_forward(f.model, f.data)
        completed = []
        extraction.rejoin(h, lambda driver: completed.append(True))
        for phase in h.queue:
            if callable(phase):
                phase(h)
        self.assertEqual(completed, [True])
        np.testing.assert_allclose(h.attached["piece"][1], extraction.measured_grasp[1])
        np.testing.assert_allclose(f.adapter.runtime.pos("piece"), hand_position)
        corrections = [event for event in f.adapter.runtime.events
                       if event["kind"] == "human_source_attachment_correction"]
        self.assertTrue(corrections)
        self.assertTrue(all(np.linalg.norm(event["actual_world_delta_m"]) <= .001001
                            for event in corrections))
        self.assertEqual(f.adapter.runtime.events[-1]["kind"], "human_source_attachment_rejoined")

    def test_attachment_translation_never_ignores_unrelated_geometry_or_grip_limit(self):
        f, extraction, q = self.attachment_fixture()
        extraction.pairs.remove(tuple(sorted((f.carried.geom, f.other.geom))))
        f.model.geom_pos[f.other.geom] = f.position+[0., 0., .025]
        mujoco.mj_forward(f.model, f.data)
        with self.assertRaisesRegex(SkillError, "unrelated geometry"):
            extraction.check_translation(np.array([0., 0., .03]), assisted=True)
        f, extraction, q = self.attachment_fixture()
        from cooke.human.human_eef import GRAB_RADIUS_M
        f.adapter.human.measured_pinch = lambda hand: f.position+[0., 0., -GRAB_RADIUS_M]
        phases = extraction.correction_phases(np.array([0., 0., .03]))
        with self.assertRaisesRegex(SkillError, "grab radius"):
            phases[0](f.adapter.human)
        np.testing.assert_allclose(f.adapter.human.attached["piece"][1], np.zeros(3))

    def test_unobserved_negative_sibling_has_no_contact_departure(self):
        f, guard = self.guard(gap=.00001, angle=0., neighbor=True,
                              neighbor_gap=-.0000102313957, neighbor_contacts=False)
        geom = f.model.geom("neighbor_geom").id
        self.assertNotIn((f.carried.geom, geom), guard.rows)
        audit = next(row for row in guard.classifications if row["source_geom"] == geom)
        self.assertFalse(audit["qualified"])
        self.assertFalse(audit["observed_contact"])
        self.assertLess(audit["native_gap_m"], 0.)


if __name__ == "__main__":
    unittest.main()
