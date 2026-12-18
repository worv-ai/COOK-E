"""Bounded assistance when a held piece is lifted off released food it rests on.

An H+R run (sim 144.38s): a Robot cracker leaning on the Human's stacked
marshmallow was grasped by the Human; the first lift frame was refused because
the payload sweep intersected the marshmallow underneath. Small XML cases are
artificial fixtures, not recipe evidence.
"""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from cooke.human.human_skills import SkillError
from cooke.tasks.smores.material_extraction import SourceMaterialExtraction
from cooke.tasks.smores.obstruction_adapter import SmoresObstructionAdapter

GEOMETRY = "cooke.tasks.smores.recovery_geometry"


def stack_fixture(*, piece_z=.0119, side_material=False, marsh_actor=None):
    """A held cracker resting 0.1mm into a marshmallow on its skewer, on a counter."""
    side = ('<body name="choc" pos=".0449 0 .0119"><freejoint/>'
            '<geom name="choc_geom" type="box" size=".0225 .0225 .002" mass=".01"/></body>') if side_material else ''
    actor = ('<body name="yam_left_link" pos="0 0 .0050"><geom name="yam_geom" type="box" '
             'size=".0275 .0225 .005"/></body>') if marsh_actor else ''
    marsh = '' if marsh_actor else ('<body name="marsh" pos="0 0 .005"><freejoint/>'
                                     '<geom name="marsh_geom" type="box" size=".0275 .0225 .005" mass=".01"/></body>')
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <geom name="counter" type="box" pos="0 0 -.05" size=".3 .3 .05"/>
      {marsh}{actor}
      <body name="skewer" pos="0 .06 .005"><freejoint/>
        <geom name="skewer_geom" type="box" size=".1 .002 .002" mass=".01"/></body>
      <body name="wrist" pos="0 0 .05"><joint name="wrist_z" type="slide" axis="0 0 1"/>
        <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/></body>
      <body name="piece" pos="0 0 {piece_z}"><freejoint/>
        <geom name="piece_geom" type="box" size=".0225 .0225 .002" mass=".01"/></body>
      {side}</worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    h = NS(model=model, data=data, attached={"piece": ("l", np.zeros(3), np.eye(3))},
           hand_geoms={}, recovery_pair_lease=None, queue=[])
    h._hand_pose = lambda hand: (data.xpos[model.body("wrist").id].copy(), np.eye(3))
    materials = {"piece": dict(source_container="dish", source_side="robot", kind="cracker")}
    if side_material:
        materials["choc"] = dict(source_container="dish2", source_side="human", kind="chocolate")
    items = {} if marsh_actor else {"02": dict(skewer="skewer", marshmallow="marsh")}
    claims = {}
    rt = NS(model=model, data=data, materials=materials, items=items, events=[], material_used=set(),
        body=lambda name: model.body(name).id, pos=lambda name: data.xpos[model.body(name).id].copy(),
        manipulable_items=lambda: list(materials)+[n for rod in items.values() for n in rod.values()],
        material_in_supply=lambda name: False, in_assembly=lambda name: False,
        material_measure=lambda name: NS(hot=False, in_discard=False),
        claims=NS(owners=lambda key: set(claims.get(key, ()))), external_held=set(),
        attached=lambda: set(h.attached), support=NS(support_geoms=lambda runtime, name: set()),
        sessions=NS(state={}))
    rt.actors = [dict(id="0", kind="human", human=h)]
    skills = NS(runtime=rt, human=h, rotation=lambda name: data.xmat[model.body(name).id].reshape(3, 3).copy())
    adapter = SmoresObstructionAdapter(skills, "PlaceChocolate",
        dict(actor="0", item="piece", plate=1, material="piece"), dict(clearance_m=.001))
    payload = model.geom("piece_geom").id
    below = model.geom("yam_geom" if marsh_actor else "marsh_geom").id
    gap = float(mujoco.mj_geomDistance(model, data, payload, below, .05, None))
    obstruction = dict(frame_index=0, estimated_elapsed_s=0., material="piece", native_gap_m=gap,
        payload=dict(geom_id=payload), obstacle=dict(geom_id=below))
    return NS(model=model, data=data, h=h, rt=rt, adapter=adapter, obstruction=obstruction,
              pair=tuple(sorted((payload, below))), claims=claims)


class StackedFoodSupport(unittest.TestCase):
    def setUp(self):
        self.callback = mujoco.get_mjcb_contactfilter()
        mujoco.set_mjcb_contactfilter(None)

    def tearDown(self):
        mujoco.set_mjcb_contactfilter(self.callback)

    def make(self, f, obstruction=None):
        return SourceMaterialExtraction(f.adapter, "piece", (), obstruction or f.obstruction, initial_support=True)

    def test_contacting_released_food_below_qualifies_as_bounded_support(self):
        f = stack_fixture()
        self.assertTrue(-.001 <= f.obstruction["native_gap_m"] < 0.)
        x = self.make(f)
        self.assertEqual(x.stack_pairs, {f.pair: "marsh"})
        self.assertEqual(x.pairs, {f.pair})
        self.assertEqual(x.blocker_payloads, [["skewer", "marsh"]])
        self.assertEqual(x.minimum_allowed_gap(f.pair), -.01)
        goal, _ = x.target()
        np.testing.assert_allclose(goal-x.origin, [0., 0., .08])
        self.assertIsNone(x.violation())
        self.assertIsNone(f.h.recovery_pair_lease)

    def test_world_up_correction_passes_the_stack_shallowly_and_separates(self):
        f = stack_fixture()
        x = self.make(f)
        before = (f.data.qpos.copy(), f.model.geom_contype.copy(), f.model.geom_conaffinity.copy())
        gaps = x.check_translation(np.array([0., 0., .012]), assisted=True)
        self.assertGreaterEqual(min(gaps.values()), .001)
        with self.assertRaisesRegex(SkillError, "unrelated geometry: marsh|lacks native clearance"):
            x.check_translation(np.array([0., 0., .012]), assisted=False)
        for actual, expected in zip((f.data.qpos, f.model.geom_contype, f.model.geom_conaffinity), before):
            np.testing.assert_array_equal(actual, expected)

    def test_without_measured_food_support_the_old_refusal_remains(self):
        f = stack_fixture(piece_z=.0135)
        with self.assertRaisesRegex(SkillError, "owned Human source-material grasp"):
            self.make(f)

    def test_deep_stack_overlap_refuses(self):
        f = stack_fixture()
        obstruction = deepcopy(f.obstruction)
        obstruction["native_gap_m"] = -.0101
        with self.assertRaisesRegex(SkillError, "deep or unknown"):
            self.make(f, obstruction)

    def test_food_owned_or_touched_by_another_actor_never_qualifies(self):
        cases = dict(robot_holds_rod=lambda f: f.rt.external_held.add("skewer"),
                     partner_claim=lambda f: f.claims.setdefault("material/marsh", {"actor:1"}),
                     other_human_holds=lambda f: f.rt.actors.append(dict(id="1", kind="human",
                         human=NS(attached={"marsh": ("r", np.zeros(3), np.eye(3))}))))
        for label, apply in cases.items():
            with self.subTest(case=label):
                f = stack_fixture()
                apply(f)
                with self.assertRaises(SkillError):
                    self.make(f)

    def test_robot_geometry_and_heater_never_become_stack_support(self):
        f = stack_fixture(marsh_actor=True)
        with self.assertRaises(SkillError):
            self.make(f)
        f = stack_fixture()
        with patch(GEOMETRY+".heat_apparatus_geometry", return_value=True):
            with self.assertRaises(SkillError):
                self.make(f)

    def test_side_contact_is_not_support(self):
        f = stack_fixture(side_material=True)
        x = self.make(f)
        owners = set(x.stack_pairs.values())
        self.assertEqual(owners, {"marsh"})

    def test_ownership_change_during_assistance_is_a_violation(self):
        f = stack_fixture()
        x = self.make(f)
        self.assertIsNone(x.violation())
        f.rt.external_held.add("skewer")
        self.assertEqual(x.violation(), "source_assistance_material_became_owned")

    def test_assisted_candidates_end_with_widened_then_forced_fallback(self):
        from cooke.tasks.smores.material_extraction import MaterialExtractionMotion
        f = stack_fixture()
        x = self.make(f)
        f.h.recovery_pair_lifecycle = True
        f.rt.sessions.state["02"] = {}
        motion = MaterialExtractionMotion(x, lambda h: None)
        rows = list(motion.assisted_candidates(None, []))
        self.assertEqual(rows[-2], dict(attachment_up_m=.03, widen=True))
        self.assertTrue(rows[-1]["forced"] and rows[-1]["widen"])
        self.assertTrue(.012 <= rows[-1]["attachment_up_m"] <= .03)

    def test_supply_lifts_do_not_use_the_stack_rule(self):
        f = stack_fixture()
        f.rt.material_in_supply = lambda name: True
        f.rt.support = NS(support_geoms=lambda runtime, name: set())
        with self.assertRaisesRegex(SkillError, "non-support"):
            self.make(f)


def rod_fixture(*, on_food=True, lid=False, neighbour_gap=None):
    """A held mounted rod (skewer + marshmallow) whose marshmallow rests 0.1mm into chocolate."""
    base = .004 if on_food else 0.
    choc = ('<body name="choc" pos="0 0 .002"><freejoint/>'
            '<geom name="choc_geom" type="box" size=".0225 .0225 .002" mass=".01"/></body>') if on_food else ''
    marsh_z = base+.005-.0001
    extra = ""
    if lid:
        extra += (f'<body name="lid" pos="0 0 {marsh_z+.005+.002-.0001}"><freejoint/>'
                  '<geom name="lid_geom" type="box" size=".0225 .0225 .002" mass=".01"/></body>')
    if neighbour_gap is not None:
        extra += (f'<body name="rod2" pos="0 {.0225+.002+neighbour_gap} {marsh_z}"><freejoint/>'
                  '<geom name="rod2_geom" type="box" size=".1 .002 .002" mass=".01"/></body>')
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <geom name="counter" type="box" pos="0 0 -.05" size=".3 .3 .05"/>
      {choc}
      <body name="marsh" pos="0 0 {marsh_z}"><freejoint/>
        <geom name="marsh_geom" type="box" size=".0275 .0225 .005" mass=".01"/></body>
      {extra}
      <body name="skewer" pos="0 0 {marsh_z}"><freejoint/>
        <geom name="skewer_geom" type="box" size=".1 .002 .002" mass=".01"/></body>
      <body name="wrist" pos="0 0 .05"><joint name="wrist_z" type="slide" axis="0 0 1"/>
        <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/></body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    h = NS(model=model, data=data, attached={"skewer": ("r", np.zeros(3), np.eye(3))},
           hand_geoms={}, recovery_pair_lease=None, queue=[])
    h._hand_pose = lambda hand: (data.xpos[model.body("wrist").id].copy(), np.eye(3))
    materials = {"choc": dict(source_container="dish", source_side="human", kind="chocolate")} if on_food else {}
    if lid:
        materials["lid"] = dict(source_container="dish", source_side="human", kind="cracker")
    if neighbour_gap is not None:
        materials["rod2"] = dict(source_container="dish", source_side="human", kind="cracker")
    items = {"01": dict(skewer="skewer", marshmallow="marsh")}
    rt = NS(model=model, data=data, materials=materials, items=items, events=[], material_used=set(),
        body=lambda name: model.body(name).id, pos=lambda name: data.xpos[model.body(name).id].copy(),
        manipulable_items=lambda: list(materials)+["skewer", "marsh"],
        facts=lambda item, attached: dict(mounted=True),
        material_in_supply=lambda name: False, in_assembly=lambda name: False,
        material_measure=lambda name: NS(hot=False, in_discard=False),
        claims=NS(owners=lambda key: set()), external_held=set(),
        attached=lambda: set(h.attached), support=NS(support_geoms=lambda runtime, name: set()),
        sessions=NS(state={}))
    rt.actors = [dict(id="0", kind="human", human=h)]
    skills = NS(runtime=rt, human=h, rotation=lambda name: data.xmat[model.body(name).id].reshape(3, 3).copy())
    adapter = SmoresObstructionAdapter(skills, "RecoverReleasedSkewer",
        dict(actor="0", item="01", plate=1), dict(clearance_m=.001))
    marsh = model.geom("marsh_geom").id
    below = model.geom("choc_geom" if on_food else "counter").id
    gap = float(mujoco.mj_geomDistance(model, data, marsh, below, .05, None))
    obstruction = dict(frame_index=0, estimated_elapsed_s=0., material="skewer", native_gap_m=gap,
        payload=dict(geom_id=marsh), obstacle=dict(geom_id=below))
    return NS(model=model, data=data, h=h, rt=rt, adapter=adapter, obstruction=obstruction,
              pair=tuple(sorted((marsh, below))))


class StackedRodSupport(unittest.TestCase):
    def setUp(self):
        self.callback = mujoco.get_mjcb_contactfilter()
        mujoco.set_mjcb_contactfilter(None)

    def tearDown(self):
        mujoco.set_mjcb_contactfilter(self.callback)

    def test_mounted_rod_on_released_food_qualifies_and_moves_as_one_payload(self):
        f = rod_fixture()
        self.assertEqual(f.adapter.payload("skewer"), ["skewer", "marsh"])
        x = SourceMaterialExtraction(f.adapter, "skewer", (), f.obstruction, initial_support=True)
        self.assertEqual(x.stack_pairs, {f.pair: "choc"})
        self.assertEqual(x.pairs, {f.pair})
        self.assertIsNone(x.violation())
        self.assertEqual(len(x.payload_followers()), 1)
        gaps = x.check_translation(np.array([0., 0., .012]), assisted=True)
        self.assertGreaterEqual(min(gaps.values()), .001)
        scratch = mujoco.MjData(f.model)
        scratch.qpos[:] = f.data.qpos
        x.place_followers(scratch, f.rt.pos("skewer")+[0., 0., .02], np.eye(3))
        mujoco.mj_kinematics(f.model, scratch)
        np.testing.assert_allclose(scratch.xpos[f.model.body("marsh").id], f.rt.pos("marsh")+[0., 0., .02], atol=1e-9)

    def test_rod_obstruction_without_segment_witness_uses_the_measured_contact_depth(self):
        f = rod_fixture()
        f.obstruction["native_gap_m"] = None
        x = SourceMaterialExtraction(f.adapter, "skewer", (), f.obstruction, initial_support=True)
        self.assertIn(f.pair, x.pairs)
        f.data.qpos[f.model.jnt_qposadr[f.model.body_jntadr[f.model.body("choc").id]]+2] += .011
        mujoco.mj_forward(f.model, f.data)
        with self.assertRaises(SkillError):
            SourceMaterialExtraction(f.adapter, "skewer", (), f.obstruction, initial_support=True)

    def test_rod_on_a_fixture_only_gets_no_new_assistance(self):
        f = rod_fixture(on_food=False)
        with self.assertRaisesRegex(SkillError, "owned Human source-material grasp"):
            SourceMaterialExtraction(f.adapter, "skewer", (), f.obstruction, initial_support=True)

    def test_rod_held_or_touched_by_the_robot_refuses(self):
        f = rod_fixture()
        f.rt.external_held.add("marsh")
        with self.assertRaises(SkillError):
            SourceMaterialExtraction(f.adapter, "skewer", (), f.obstruction, initial_support=True)


class RealignRecovery(unittest.TestCase):
    def setUp(self):
        self.callback = mujoco.get_mjcb_contactfilter()
        mujoco.set_mjcb_contactfilter(None)

    def tearDown(self):
        mujoco.set_mjcb_contactfilter(self.callback)

    def test_food_lying_on_a_rod_is_a_prerequisite_but_food_below_is_not(self):
        from cooke.tasks.smores.repair import materials_resting_on
        f = rod_fixture(lid=True)
        f.h.attached.clear()
        self.assertEqual(materials_resting_on(f.rt, ["skewer", "marsh"]), ["lid"])
        f = rod_fixture()
        f.h.attached.clear()
        self.assertEqual(materials_resting_on(f.rt, ["skewer", "marsh"]), [])

    def test_released_food_box_overlap_is_cleared_only_by_positive_distance_and_ownership(self):
        from cooke.tasks.smores.recovery_geometry import released_food_clearance_pair
        f = rod_fixture(neighbour_gap=.003)
        rod2 = f.model.geom("rod2_geom").id
        self.assertTrue(released_food_clearance_pair(f.adapter, None, rod2))
        self.assertFalse(released_food_clearance_pair(f.adapter, None, f.model.geom("counter").id))
        f.rt.external_held.add("rod2")
        self.assertFalse(released_food_clearance_pair(f.adapter, None, rod2))

    def test_last_resort_widening_leases_only_nearby_released_food(self):
        f = rod_fixture(neighbour_gap=.003)
        x = SourceMaterialExtraction(f.adapter, "skewer", (), f.obstruction, initial_support=True)
        added = x.widen_pairs()
        marsh, rod2 = f.model.geom("marsh_geom").id, f.model.geom("rod2_geom").id
        self.assertEqual(added[tuple(sorted((marsh, rod2)))], "rod2")
        self.assertLessEqual(set(added.values()), {"rod2", "choc"})
        self.assertIn(tuple(sorted((marsh, rod2))), x.pairs)
        self.assertIn(["rod2"], x.blocker_payloads)
        self.assertNotIn("rod2", rod_fixture_widen(gap=.008).values())
        f = rod_fixture(neighbour_gap=.003)
        f.rt.external_held.add("rod2")
        x = SourceMaterialExtraction(f.adapter, "skewer", (), f.obstruction, initial_support=True)
        self.assertNotIn("rod2", x.widen_pairs().values())


def rod_fixture_widen(gap):
    f = rod_fixture(neighbour_gap=gap)
    return SourceMaterialExtraction(f.adapter, "skewer", (), f.obstruction, initial_support=True).widen_pairs()


if __name__ == "__main__":
    unittest.main()
