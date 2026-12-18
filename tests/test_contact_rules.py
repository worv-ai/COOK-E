"""Physical contact regression: target exceptions and every execution route."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
from cooke.human import contact_rules


class ContactRulesTest(unittest.TestCase):

    def scene(self):
        model = mujoco.MjModel.from_xml_string("""<mujoco><option gravity="0 0 0"/><worldbody>
        <body name="base"><body name="r_upper_arm_pitch"><joint name="arm" type="slide" axis="1 0 0"/>
          <geom name="arm" type="sphere" size=".01" pos="0 .3 0"/>
          <body name="r_hand_pitch"><geom name="hand" type="sphere" size=".04"/></body></body>
          <body name="l_hand_pitch" pos="0 1 0"><geom name="left" type="sphere" size=".04"/></body></body>
        <body name="prop_food" pos=".06 0 0"><freejoint/>
          <geom name="food" type="sphere" size=".04"/></body>
        <body name="prop_neighbour" pos=".06 .02 0"><freejoint/>
          <geom name="neighbour" type="sphere" size=".04"/></body>
        <body name="prop_plate" pos=".06 -.02 0"><geom name="plate" type="sphere" size=".04"/></body>
        <body name="appliance" pos=".06 .01 0"><geom name="housing" type="sphere" size=".04"/>
          <body name="lever"><joint name="lever_joint" type="slide" axis="0 0 1"/>
          <geom name="lever" type="sphere" size=".04"/></body>
          <body name="button" pos="0 -.03 0"><geom name="button" type="sphere" size=".04"/></body></body>
        <body name="other__base" pos=".06 -.04 0"><freejoint/>
          <body name="other__r_hand_pitch"><geom name="partner" type="sphere" size=".04"/></body></body>
        <body name="yam_link" pos=".06 .04 0"><freejoint/>
          <geom name="robot" type="sphere" size=".04"/></body>
        </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        policy = contact_rules.ContactPolicy(model)
        self.addCleanup(policy.close)
        h = SimpleNamespace(
            model=model,
            contacts_off=set(),
            attached={},
            allowed={"food"},
            motion_contacts=None,
            hand_geoms={"r": [model.geom("hand").id], "l": [model.geom("left").id]},
            item_geoms={"food": [model.geom("food").id]},
        )
        policy.humans = [("human", h)]
        return model, data, policy, h

    def contacts(self, model, data):
        mujoco.mj_forward(model, data)
        return {frozenset((model.geom(int(c.geom1)).name, model.geom(int(c.geom2)).name)) for c in data.contact}

    def test_actual_contacts_keep_target_support_partner_and_exact_controls(self):
        model, data, policy, human = self.scene()
        policy.refresh()
        pairs = self.contacts(model, data)
        for other in ("neighbour", "plate", "housing", "lever", "button"):
            self.assertNotIn(frozenset(("hand", other)), pairs)
        for a, b in (("hand", "food"), ("food", "plate"), ("hand", "partner"), ("hand", "robot"), ("robot", "food")):
            self.assertIn(frozenset((a, b)), pairs)
        human.allowed = set()
        human.motion_contacts = {"joints": ["lever_joint"], "hands": ["r"]}
        policy.refresh()
        pairs = self.contacts(model, data)
        self.assertIn(frozenset(("hand", "lever")), pairs)
        self.assertNotIn(frozenset(("hand", "housing")), pairs)
        self.assertNotIn(frozenset(("hand", "food")), pairs)
        human.motion_contacts = {"geoms": ["button"], "hands": ["r"]}
        policy.refresh()
        pairs = self.contacts(model, data)
        self.assertIn(frozenset(("hand", "button")), pairs)
        self.assertNotIn(frozenset(("hand", "lever")), pairs)
        human.motion_contacts = None
        policy.refresh()
        self.assertNotIn(frozenset(("hand", "button")), self.contacts(model, data))

    def test_capture_cleanup_keeps_surroundings_disabled(self):
        model, data, policy, human = self.scene()
        original = (model.geom_contype.copy(), model.geom_conaffinity.copy())
        policy.refresh()
        pair = contact_rules.PairContactPolicy(model, "r", "food")
        pair.activate()
        pairs = self.contacts(model, data)
        self.assertNotIn(frozenset(("hand", "food")), pairs)
        self.assertNotIn(frozenset(("hand", "neighbour")), pairs)
        self.assertIn(frozenset(("food", "plate")), pairs)
        pair.restore()
        np.testing.assert_array_equal(model.geom_contype, original[0])
        np.testing.assert_array_equal(model.geom_conaffinity, original[1])
        self.assertNotIn(frozenset(("hand", "neighbour")), self.contacts(model, data))
        human.contacts_off.add(("r", "food"))
        policy.refresh()
        self.assertNotIn(frozenset(("hand", "food")), self.contacts(model, data))


    def test_lever_permission_changes_physical_joint_motion(self):
        model = mujoco.MjModel.from_xml_string("""<mujoco><option gravity="0 0 0" timestep=".001"/>
          <worldbody><body name="base" mocap="true" pos="0 0 .055">
          <body name="r_hand_pitch"><geom size=".03"/></body></body>
          <body name="lever"><joint name="press" type="slide" axis="0 0 1" range="-.05 0"/>
          <geom size=".03" mass=".1"/></body></worldbody></mujoco>""")
        policy = contact_rules.ContactPolicy(model)
        self.addCleanup(policy.close)
        data = mujoco.MjData(model)
        for _ in range(50):
            mujoco.mj_step(model, data)
        self.assertAlmostEqual(data.qpos[0], 0.0)
        policy.allow("press", {(0, 1)})
        for _ in range(50):
            mujoco.mj_step(model, data)
        self.assertLess(data.qpos[0], -0.003)

    def test_all_runners_record_same_contract(self):
        spec = importlib.util.spec_from_file_location("sandwich_launch", "scripts/run/sandwich/launch.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        for mode in ("solo", "pair", "collab"):
            collab = Path(__file__).resolve().parent / "fixtures/experiments/sandwich_collab.yaml" if mode == "collab" else None
            _, _, meta = runner.sandwich_command(mode, None, Path("/tmp/contact-check"), experiment=collab)
            self.assertEqual(meta["collision_policy"], contact_rules.describe())

    def test_environment_path_rejection_only_concerns_partners(self):
        model, _, _, _ = self.scene()
        hand = model.body("r_hand_pitch").id
        self.assertFalse(contact_rules.check_pair(model, hand, model.body("prop_food").id))
        for name in ("other__base", "yam_link"):
            self.assertTrue(contact_rules.check_pair(model, hand, model.body(name).id))

    def test_native_matches_live_masks_and_shared_owner_permissions(self):
        model, data, policy, human = self.scene()
        copied = contact_rules.copy_model(model)
        policy.refresh()
        hand, food = model.geom("hand").id, model.geom("food").id
        policy.allow("second", [(hand, food)])
        policy.allow("human", [])
        for stage in range(3):
            if stage == 1:
                model.geom_contype[food] = model.geom_conaffinity[food] = 0
                policy.set_pairs("temporarily", [(hand, food)])
            if stage == 2:
                policy.release("temporarily")
                policy.allow("second", [])
            for world in (model, copied):
                for first in range(world.ngeom):
                    for second in range(world.ngeom):
                        self.assertEqual(
                            policy._filter(world, data, first, second),
                            policy.callback(world._address, data._address, first, second),
                        )

    def test_existing_python_callback_keeps_composition(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=".1"/></worldbody></mujoco>')
        previous = lambda model, data, first, second: 1
        mujoco.set_mjcb_contactfilter(previous)
        try:
            policy = contact_rules.ContactPolicy(model, existing_filter=previous)
            self.assertIsNone(policy.native)
            self.assertEqual(policy._filter(model, mujoco.MjData(model), 0, 0), 1)
            policy.close()
            self.assertIs(mujoco.get_mjcb_contactfilter(), previous)
        finally:
            mujoco.set_mjcb_contactfilter(None)

    def test_contact_precision_preserves_excluded_payload_support(self):
        model, data, policy, human = self.scene()
        policy.refresh()
        mujoco.mj_forward(model, data)
        self.assertTrue(policy.near_interaction(data, 0.01))
        human.contacts_off.add(("r", "food"))
        policy.refresh()
        self.assertTrue(policy.near_interaction(data, 0.01))
        self.assertNotIn(frozenset(("hand", "food")), self.contacts(model, data))
        human.contacts_off.clear()
        policy.refresh()
        data.geom_xpos[model.geom("food").id] = [10, 0, 0]
        self.assertFalse(policy.near_interaction(data, 0.01))

    def test_native_support_precision_survives_hand_release(self):
        model = mujoco.MjModel.from_xml_string("""<mujoco><option timestep=".002" gravity="0 0 0"/>
          <worldbody><geom name="support" type="box" size=".1 .1 .01" solref=".004 1"/>
          <body name="piece" pos="0 0 .019"><freejoint/>
          <geom type="box" size=".03 .03 .01" mass=".006" solref=".004 1"/>
          </body></worldbody></mujoco>""")
        data = mujoco.MjData(model)
        policy = contact_rules.ContactPolicy(model)
        self.addCleanup(policy.close)
        mujoco.mj_forward(model, data)
        self.assertFalse(policy.near_interaction(data, 0.01))
        self.assertEqual(policy.integration_steps(data, 0.01, 0.002), 20)
        data.qpos[2] = 1
        mujoco.mj_forward(model, data)
        self.assertEqual(policy.integration_steps(data, 0.01, 0.002), 5)


if __name__ == "__main__":
    unittest.main()
