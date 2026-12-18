"""Scope contract for the existing native per-waypoint material correction."""
from types import SimpleNamespace as NS
import unittest

import numpy as np

from cooke.human.human_obstruction_recovery import CollisionBox
from cooke.tasks.smores.motion import SmoresMotionController
from cooke.human.scripted_human import HumanFrame


class MaterialLowerScopeTests(unittest.TestCase):
    def fixture(self):
        box=CollisionBox(np.array([.6, .05, .12]),np.array([.0225,.0225,.002]),np.eye(3),10,"cracker")
        adapter=NS(task="PlaceBottomCracker",binding=dict(material="cracker"),
            skills=NS(band=NS(side="human")),runtime=NS(materials={"cracker":{}}),
            intended=lambda:(set(),{20}),receiving_floor=lambda geom:(None,None,-.005),
            boxes=lambda name:[box])
        h=NS(phase_name="lower ingredient onto measured receiving support",_smores_payload_adapter=adapter,
            attached={"cracker":("l",np.zeros(3),np.eye(3))},frame=HumanFrame([0.,0.],0.,0.),
            _hand_pose=lambda side:(np.array([.5,.1,.25]),np.eye(3)))
        return h,{"l":dict(x=.6,y=.05,z=.1)}

    def test_correction_option_is_private_to_actual_human_base_lower(self):
        h,axes=self.fixture()
        result=SmoresMotionController.material_lower_clearance(h,axes)
        self.assertNotIn("payload_clearance",axes["l"])
        self.assertEqual(set(result["l"]),{"x","y","z","payload_clearance"})
        self.assertEqual(np.asarray(result["l"]["payload_clearance"]["vertices"]).shape,(8,3))
        self.assertAlmostEqual(result["l"]["payload_clearance"]["floor"],-.004)
        for field,value in (("phase_name","carry ingredient above shared assembly"),
                            ("phase_name","place loaded skewer on rack")):
            other,command=self.fixture()
            setattr(other,field,value)
            self.assertIs(SmoresMotionController.material_lower_clearance(other,command),command)
        for task in ("PlaceOnRack","RemoveFromRack","AssembleSkewer","PlaceChocolate","PlaceTopCracker"):
            other,command=self.fixture()
            other._smores_payload_adapter.task=task
            self.assertIs(SmoresMotionController.material_lower_clearance(other,command),command)
        other,command=self.fixture()
        other._smores_payload_adapter.skills.band.side="robot"
        self.assertIs(SmoresMotionController.material_lower_clearance(other,command),command)
        other,command=self.fixture()
        other._smores_payload_adapter.receiving_floor=lambda geom:None
        self.assertIs(SmoresMotionController.material_lower_clearance(other,command),command)
