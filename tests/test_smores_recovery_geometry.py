"""Native narrow-phase and actual-support departure counterexamples."""
from types import SimpleNamespace as NS
import unittest

import mujoco
import numpy as np

from test_smores_source_contact import fixture
from cooke.human.human_skills import SkillError
from cooke.tasks.smores.material_extraction import SourceMaterialExtraction
from cooke.tasks.smores.recovery_geometry import NativeClearance, observed_support_geoms
from cooke.tasks.smores.recovery_segments import _SourceContactEscape


class NativeRecoveryGeometry(unittest.TestCase):
    def test_positive_native_sweep_resolves_mesh_envelope_without_mask_or_live_write(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco><asset><mesh name="triangle"
          vertex="0 0 0 .1 0 0 0 .1 0 0 0 .02 .1 0 .02 0 .1 .02"/></asset><worldbody>
          <geom name="fixture" type="mesh" mesh="triangle"/>
          <body name="piece" pos=".08 .08 .01"><freejoint/>
            <geom name="food" type="box" size=".004 .004 .004" mass=".01"/>
          </body></worldbody></mujoco>''')
        data, scratch = mujoco.MjData(model), mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        scratch.qpos[:] = data.qpos
        body, food, other = model.body("piece").id, model.geom("food").id, model.geom("fixture").id
        rt = NS(model=model, data=data, body=lambda name: body, pos=lambda name: data.xpos[body].copy())
        adapter = NS(runtime=rt, _geom_owners={food: "piece"}, payload=lambda name: [name])
        before = data.qpos.copy(), data.qvel.copy(), model.geom_contype.copy(), model.geom_conaffinity.copy(), mujoco.get_mjcb_contactfilter()
        narrow = NativeClearance(adapter, scratch)
        first, last = (np.array([.08, .08, .01]), np.eye(3)), (np.array([.08, .08, .03]), np.eye(3))
        self.assertTrue(narrow.certify("piece", food, other, first, last, .007))
        self.assertTrue(narrow.records[-1]["clear"])
        self.assertGreater(narrow.records[-1]["minimum_sampled_gap_m"], .02)
        for actual, expected in zip((data.qpos, data.qvel, model.geom_contype, model.geom_conaffinity), before[:4]):
            np.testing.assert_array_equal(actual, expected)
        self.assertIs(mujoco.get_mjcb_contactfilter(), before[4])

    def test_clear_endpoints_cannot_hide_major_fixture_crossing(self):
        f = fixture(angle=0., gap=.05)
        narrow = NativeClearance(f.adapter, f.scratch)
        first = (np.array([-.12, 0., 0.]), np.eye(3))
        last = (np.array([.12, 0., 0.]), np.eye(3))
        self.assertFalse(narrow.certify("piece", f.carried.geom, f.source.geom, first, last, .01))
        self.assertLessEqual(narrow.records[-1]["minimum_sampled_gap_m"], 0.)
        self.assertEqual(narrow.records[-1]["reason"], "native_clearance_below_margin")

    def test_actor_and_unknown_budget_cannot_receive_positive_clearance_certificate(self):
        f = fixture(fixed_actor="yam_fixed_base")
        narrow = NativeClearance(f.adapter, f.scratch)
        self.assertFalse(narrow.certify("piece", f.carried.geom, f.other.geom,
                                      (f.position, f.rotation), (f.position+[0., 0., .01], f.rotation), .01))
        narrow = NativeClearance(f.adapter, f.scratch, max_queries=1)
        self.assertFalse(narrow.certify("piece", f.carried.geom, f.source.geom,
                                      (f.position+[0., 0., .02], f.rotation), (f.position+[0., 0., .04], f.rotation), .01))
        self.assertEqual(len(narrow.cache), 1)

    def support_fixture(self):
        f = fixture(declared=False, angle=0.)
        rt = f.adapter.runtime
        rt.material_in_supply = lambda name: False
        rt.material_measure = lambda name: NS(hot=False, in_discard=False)
        rt.in_assembly = lambda name: True
        rt.material_used = {"piece"}
        human = NS(attached={"piece": ("l", np.zeros(3), np.eye(3))}, hand_geoms={})
        rt.actors = [dict(id="0", kind="human", human=human)]
        f.adapter.human, f.adapter.geom_box = human, f.box
        f.adapter.skills = NS(rotation=lambda name: f.data.xmat[rt.body(name)].reshape(3, 3).copy())
        f.adapter.config = dict(clearance_m=.0002)
        return f

    def test_actual_nonsupply_invalid_layer_support_can_depart_with_owned_measured_grasp(self):
        f = self.support_fixture()
        self.assertEqual(observed_support_geoms(f.adapter, "piece"), {f.source.geom})
        self.assertFalse(_SourceContactEscape(f.adapter, "piece", f.scratch).rows)
        guard = _SourceContactEscape(f.adapter, "piece", f.scratch, initial_support=True)
        self.assertTrue(guard.rows)
        extraction = SourceMaterialExtraction(f.adapter, "piece", guard.rows, None, initial_support=True)
        self.assertEqual(extraction.pairs, {tuple(sorted((f.carried.geom, f.source.geom)))})
        np.testing.assert_array_equal(extraction.measured_grasp[1], np.zeros(3))
        with self.assertRaises(SkillError):
            SourceMaterialExtraction(f.adapter, "piece", guard.rows, None)

    def test_nonsupply_departure_does_not_expand_to_unrelated_actor_or_hot_geometry(self):
        f = self.support_fixture()
        guard = _SourceContactEscape(f.adapter, "piece", f.scratch, initial_support=True)
        f.adapter.runtime.material_measure = lambda name: NS(hot=True, in_discard=False)
        with self.assertRaisesRegex(SkillError, "cold"):
            SourceMaterialExtraction(f.adapter, "piece", guard.rows, None, initial_support=True)
        f.adapter.runtime.material_measure = lambda name: NS(hot=False, in_discard=False)
        f.adapter.runtime.actors[0]["kind"] = "robot"
        with self.assertRaisesRegex(SkillError, "Human"):
            SourceMaterialExtraction(f.adapter, "piece", guard.rows, None, initial_support=True)


if __name__ == "__main__":
    unittest.main()
