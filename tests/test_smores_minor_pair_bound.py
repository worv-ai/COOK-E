"""Native regression for a recorded transient 1.54 mm authorized minor overlap."""
from types import SimpleNamespace as NS
import unittest

import mujoco
import numpy as np

from cooke.human.contact_rules import ContactPolicy
from cooke.human.human_skills import SkillError
from cooke.human.human_recovery_pair_lease import (
    ScratchRecoveryPairView, scoped_recovery_pairs,
)
from cooke.tasks.smores.material_extraction import (
    MaterialExtraction, MaterialExtractionLease, SourceMaterialExtraction,
)


class ScopedMinorBound(unittest.TestCase):
    def setUp(self):
        self.m=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <geom name="heater" type="box" pos=".5 0 .1" size=".02 .02 .02"/>
          <body name="piece" pos="0 0 .1"><freejoint/><geom name="piece" type="box" size=".01 .01 .01" mass=".01"/></body>
          <body name="minor" pos=".01998 0 .1"><freejoint/><geom name="minor" type="box" size=".01 .01 .01" mass=".01"/></body>
        </worldbody></mujoco>''')
        self.d=mujoco.MjData(self.m)
        mujoco.mj_forward(self.m,self.d)
        self.policy=ContactPolicy(self.m,backend="python")
        self.h=NS(attached={"piece":("l",np.zeros(3),np.eye(3))})
        rt=NS(model=self.m,data=self.d,materials={"piece":{},"minor":{}},items={},sandwiches={},
            actors=[dict(id="0",kind="human",human=self.h)],events=[],
            body=lambda name:self.m.body(name).id,pos=lambda name:self.d.xpos[self.m.body(name).id].copy(),
            attached=lambda:set(self.h.attached),claims=NS(owners=lambda key:set()),
            material_measure=lambda name:NS(hot=False,in_discard=False))
        adapter=NS(runtime=rt,human=self.h,actor="0",intended=lambda:(set(),set()),
            geoms=lambda name:[self.m.geom(name).id],
            _geom_owners={self.m.geom(name).id:name for name in ("piece","minor")},unavailable=lambda name:None,
            config=dict(clearance_m=.0002))
        self.x=MaterialExtraction(adapter,"piece")
        self.x.direction=np.array([0.,0.,1.])
        self.pair=tuple(sorted((self.m.geom("piece").id,self.m.geom("minor").id)))
        self.address=int(self.m.jnt_qposadr[self.m.body_jntadr[self.m.body("piece").id]])
        self.masks=self.m.geom_contype.copy(),self.m.geom_conaffinity.copy()

    def tearDown(self):
        lease=getattr(self.h,"recovery_pair_lease",None)
        if lease is not None:
            lease.close("test cleanup")
        self.policy.close()

    def gap(self,value):
        self.d.qpos[self.address]=.01998-(.02+value)
        mujoco.mj_forward(self.m,self.d)
        actual=self.x.distances()[self.pair]
        self.assertAlmostEqual(actual,value,places=8)
        return actual

    def lease(self):
        lease=MaterialExtractionLease(self.x,self.policy)
        self.h.recovery_pair_lease=lease
        return lease

    def test_normal_and_foreign_owner_keep_strict_bound_and_source_rule(self):
        self.assertIsNone(self.x.violation())
        self.gap(-.0015436712296643508)
        self.assertEqual(self.x.violation(),"extraction_penetration_worsened")
        self.policy.set_pairs("foreign-owner",[self.pair])
        self.assertEqual(self.x.violation(),"extraction_penetration_worsened")
        self.assertGreater(self.x.minimum_allowed_gap(self.pair),-.0011)
        protected=tuple(sorted((self.m.geom("piece").id,self.m.geom("heater").id)))
        self.assertNotIn(protected,self.x.pairs)
        with self.assertRaises(KeyError):
            self.x.minimum_allowed_gap(protected)
        self.assertEqual(SourceMaterialExtraction.__new__(SourceMaterialExtraction).minimum_allowed_gap(self.pair),-.01)

    def test_scratch_scope_accepts_observed_transient_then_requires_separation(self):
        view=ScratchRecoveryPairView(self.policy,[self.pair],[self.pair])
        with scoped_recovery_pairs(self.h,view):
            self.gap(-.0015436712296643508)
            self.assertIsNone(self.x.violation())
            self.assertFalse(self.x.separated())
            self.gap(-.0061)
            self.assertEqual(self.x.violation(),"extraction_penetration_worsened")
            self.gap(.0003)
            self.assertTrue(self.x.separated())
        self.assertNotIn("_recovery_scratch_pair_view",self.h.__dict__)
        self.assertGreater(self.x.minimum_allowed_gap(self.pair),-.0011)
        self.assertFalse(self.policy.exclusions)

    def test_live_lease_matches_preview_and_restores_before_over_cap_error(self):
        lease=self.lease().begin(0.,"qualified minor pair")
        self.gap(-.0015436712296643508)
        self.assertTrue(lease.tick(.01,separated=False))
        self.assertIsNone(self.x.violation())
        self.gap(-.0061)
        with self.assertRaisesRegex(SkillError,"penetration"):
            lease.tick(.02,separated=False)
        self.assertFalse(lease.active)
        self.assertNotIn(lease.owner,self.policy.exclusions)
        self.assertGreater(self.x.minimum_allowed_gap(self.pair),-.0011)
        np.testing.assert_array_equal(self.m.geom_contype,self.masks[0])
        np.testing.assert_array_equal(self.m.geom_conaffinity,self.masks[1])

    def test_success_error_and_cancel_end_pair_authority(self):
        for ending in ("success","error","cancel"):
            with self.subTest(ending=ending):
                lease=self.lease()
                if ending=="error":
                    with self.assertRaisesRegex(RuntimeError,"expected"):
                        with lease.scoped(0.,"error case"):
                            self.gap(-.0015436712296643508)
                            self.assertIsNone(self.x.violation())
                            raise RuntimeError("expected")
                else:
                    lease.begin(0.,ending)
                    self.gap(-.0015436712296643508)
                    self.assertIsNone(self.x.violation())
                    if ending=="success":
                        self.gap(.0003)
                        self.assertTrue(self.x.separated())
                        self.assertFalse(lease.tick(.01))
                    else:
                        self.assertFalse(lease.tick(.01,active=False,separated=False))
                self.assertFalse(lease.active)
                self.assertNotIn(lease.owner,self.policy.exclusions)
                self.gap(-.0015436712296643508)
                self.assertEqual(self.x.violation(),"extraction_penetration_worsened")


if __name__=="__main__":
    unittest.main()
