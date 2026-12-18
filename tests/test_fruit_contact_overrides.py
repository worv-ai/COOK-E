"""Scenario-level contact overrides (v4m skewer grip) and the opt-in person motion flags."""

import os
from pathlib import Path
import tempfile
import unittest

import mujoco

from scripts.run.fruit_skewer.robot_moves import apply_contact_overrides
from cooke.tasks.fruit_skewer import skills as fs

XML = """<mujoco><worldbody>
<body name="prop_skewer_3"><freejoint/><geom name="prop_skewer_3_stick" type="capsule" size=".0015 .09"/>
<geom name="prop_skewer_3_tip" type="capsule" size=".0007 .004" pos=".1 0 0"/></body>
<body name="prop_holder_shared"><geom name="prop_holder_shared_wall_01" type="box" size=".01 .01 .01"/></body>
<body name="prop_kiwi_1"><freejoint/><geom name="prop_kiwi_1_ring_py" type="box" size=".01 .01 .01"/></body>
</worldbody></mujoco>"""


class ContactOverrideTests(unittest.TestCase):
    def scenario(self, text):
        path = Path(tempfile.mkdtemp()) / "scene.yaml"
        path.write_text(text)
        return path

    def test_overrides_set_values_idempotently_on_matching_geoms_only(self):
        model = mujoco.MjModel.from_xml_string(XML)
        path = self.scenario(
            "contact_overrides:\n"
            "- geoms: prop_skewer_\\w+_(stick|tip)\n  friction: [2.5, 0.05, 0.0001]\n"
            "- geoms: prop_holder_shared\\w*\n  priority: 1\n")
        for _ in range(2):
            applied = apply_contact_overrides(model, path)
        self.assertEqual([a["matched_geoms"] for a in applied], [2, 1])
        stick = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "prop_skewer_3_stick")
        ring = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "prop_kiwi_1_ring_py")
        wall = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "prop_holder_shared_wall_01")
        self.assertAlmostEqual(float(model.geom_friction[stick][0]), 2.5)
        self.assertAlmostEqual(float(model.geom_friction[ring][0]), 1.0)
        self.assertEqual(int(model.geom_priority[wall]), 1)

    def test_scene_without_key_is_unchanged(self):
        model = mujoco.MjModel.from_xml_string(XML)
        before = model.geom_friction.copy()
        self.assertEqual(apply_contact_overrides(model, self.scenario("name: scene\n")), [])
        self.assertTrue((model.geom_friction == before).all())

    def test_new_person_motion_flags_are_opt_in(self):
        if os.environ.get("FRUIT_PERSON_HOLDER_STANCE_SEARCH") is None:
            self.assertFalse(fs.HOLDER_STANCE_SEARCH)
        if os.environ.get("FRUIT_PERSON_STATION_LOCAL") is None:
            self.assertFalse(fs.STATION_LOCAL)
        self.assertEqual(fs.HOLDER_STANCE_LATERALS[0], 0.0)


if __name__ == "__main__":
    unittest.main()
