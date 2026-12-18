import unittest
from types import SimpleNamespace as NS
import numpy as np
import mujoco
from cooke.human.human_skills import pickle_placement_targets, SkillError

class PicklePlacementTargetsTest(unittest.TestCase):
    def scene(self, yaw=0, size=.018):
        m = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
        <body name="bread" pos=".6 .2 0" quat="{np.cos(yaw/2)} 0 0 {np.sin(yaw/2)}">
          <geom name="bread_geom" type="box" size=".06 .05 .008"/></body>
        <body name="pickle" pos="0 0 .1"><geom name="pickle_geom" type="box" size="{size} {size} .004"/></body>
        </worldbody></mujoco>''')
        d = mujoco.MjData(m); mujoco.mj_forward(m,d)
        return NS(model=m, data=d, body=lambda n:m.body(n).id, geoms=lambda n:[m.geom(n+'_geom').id])

    def test_centred_separated_targets(self):
        targets = pickle_placement_targets(self.scene(), 'bread', 'pickle')
        np.testing.assert_allclose(targets.mean(0), [.6,.2])
        self.assertGreater(np.linalg.norm(targets[1]-targets[0]), .036)
        self.assertTrue(np.all(np.abs(targets[:,0]-.6)+.018 < .06))

    def test_orientation_follows_bread(self):
        targets = pickle_placement_targets(self.scene(np.pi/2), 'bread', 'pickle')
        np.testing.assert_allclose(targets[:,0], [.6,.6], atol=1e-8)
        self.assertGreater(abs(targets[1,1]-targets[0,1]), .036)

    def test_oversized_pieces_are_not_silently_stacked(self):
        with self.assertRaises(SkillError):
            pickle_placement_targets(self.scene(size=.04), 'bread', 'pickle')
