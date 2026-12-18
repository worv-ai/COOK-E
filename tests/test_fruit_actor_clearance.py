"""The scripted checker must see actor overlap even if contacts are masked."""

import unittest

import mujoco
import numpy as np

from scripts.run.fruit_skewer.actor_clearance import ActorClearance, internal_wrist_contact


class ActorClearanceTests(unittest.TestCase):
    def scene(self, x):
        model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
          <body name="base"><geom name="human" type="sphere" size=".1"/></body>
          <body name="robot_rig" pos="{x} 0 0"><geom name="robot" type="sphere" size=".1"/></body>
        </worldbody></mujoco>''')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        return model, data

    def test_masked_overlap_is_still_a_failure_and_query_preserves_state(self):
        model, data = self.scene(.19)
        audit = ActorClearance(model)
        model.geom_contype[:] = model.geom_conaffinity[:] = 0
        before = data.qpos.copy(), int(model.opt.disableflags)
        audit.update(data, "approach")
        result = audit.result()
        self.assertFalse(result["collision_free"])
        self.assertAlmostEqual(result["min_gap_mm"], -10.)
        self.assertEqual(result["near_pairs"][0]["phase"], "approach")
        np.testing.assert_array_equal(data.qpos, before[0])
        self.assertEqual(int(model.opt.disableflags), before[1])
        self.assertFalse(model.geom_contype.any())

    def test_positive_clearance_and_far_lower_bound(self):
        for x, expected in ((.21, 10.), (.4, 30.)):
            model, data = self.scene(x)
            audit = ActorClearance(model)
            audit.update(data, "reach")
            result = audit.result()
            self.assertTrue(result["collision_free"])
            self.assertAlmostEqual(result["min_gap_mm"], expected)
            self.assertEqual(result["control_ticks"], 1)


class WristContactTests(unittest.TestCase):
    def test_only_exact_same_wrist_housing_pair_is_anatomical(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="torso"><geom name="torso" size=".1"/>
            <body name="l_hand_yaw"><geom name="wrist" size=".02"/>
              <body name="l_hand_roll"><body name="l_hand_pitch">
                <body name="left_eef"><geom name="eef" size=".02"/>
                  <body name="lh_finger"><geom name="finger" size=".01"/></body>
                </body>
              </body></body>
            </body>
            <body name="r_hand_yaw"><geom name="other_wrist" size=".02"/></body>
          </body>
          <geom name="table" size=".1"/>
        </worldbody></mujoco>''')
        def classified(a, b):
            return internal_wrist_contact(model, model.geom(a).id, model.geom(b).id)
        self.assertTrue(classified("eef", "wrist"))
        self.assertTrue(classified("wrist", "eef"))
        for pair in (("eef", "other_wrist"), ("eef", "torso"),
                     ("finger", "wrist"), ("eef", "table")):
            self.assertFalse(classified(*pair), pair)

    def test_matching_names_without_wrist_ancestry_are_not_exempt(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="left_eef"><geom name="eef" size=".02"/></body>
          <body name="l_hand_yaw"><geom name="wrist" size=".02"/></body>
        </worldbody></mujoco>''')
        self.assertFalse(internal_wrist_contact(model, 0, 1))


if __name__ == "__main__":
    unittest.main()
