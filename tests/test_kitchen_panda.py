"""Panda placement, retained articulation, and hold-drive regression checks."""

import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = Path(os.environ.get("COOKE_HRI_BENCHMARK") or ROOT / "no-hri-benchmark")
LAYOUT = BENCHMARK / "hri_scenes/layout/layout061.hri.json"
SCENE = str(ROOT / "assets/fourier/gr1_robosuite/scene_gr1.xml")
PANDA = ROOT.parent / "mujoco_menagerie/franka_emika_panda/panda.xml"
HAVE_MUJOCO = all(importlib.util.find_spec(name) for name in ("mujoco", "numpy"))
HAVE_ASSETS = PANDA.exists() and LAYOUT.exists() and (BENCHMARK / "support/.venv_robocasa/bin/python").exists()


@unittest.skipUnless(HAVE_MUJOCO, "MuJoCo is required")
class PandaValidationTests(unittest.TestCase):
    def test_requires_kitchen_and_valid_mount_pose(self):
        from cooke.human.gr1_end_effectors import gr1_scene_with_tools
        from cooke.robot.kitchen_panda import add_kitchen_panda

        with self.assertRaisesRegex(ValueError, "requires --kitchen-layout"):
            with gr1_scene_with_tools(SCENE, "none", kitchen_panda=True):
                pass
        scene = ET.fromstring('<mujoco><worldbody><body name="hri_kitchen"/></worldbody></mujoco>')
        with TemporaryDirectory() as temp:
            layout = Path(temp) / "layout.yaml"
            for pose in ([], [0, 0, 0], [0, 0, 0, float("nan")]):
                layout.write_text(json.dumps({"hri": {"robot_base_pose": pose}}))
                with self.assertRaisesRegex(ValueError, "robot_base_pose"):
                    add_kitchen_panda(scene, layout)
            layout.write_text(json.dumps({"hri": {"robot_base_pose": [0, 0, 0, 0]}}))
            with self.assertRaisesRegex(FileNotFoundError, "--panda-model"):
                add_kitchen_panda(scene, layout, Path(temp) / "missing.xml")


@unittest.skipUnless(HAVE_MUJOCO and HAVE_ASSETS, "Local Panda model and kitchen compiler are required")
class PandaSceneTests(unittest.TestCase):
    def test_extra_objects_are_near_panda_and_settle_separately(self):
        import mujoco
        import numpy as np
        from cooke.human.gr1_end_effectors import gr1_scene_with_tools
        from cooke.kitchen.objaverse_objects import (
            DEFAULT_OBJECT_ROOT,
            DEFAULT_FIXTURE_ROOT,
            OBJECT_SETS,
            PANDA_OBJECTS,
        )
        from cooke.kitchen.kitchen_appliances import APPLIANCES
        from cooke.robot.panda_handover import body_descendants, object_bounds

        if not all(
            (DEFAULT_OBJECT_ROOT / item / "model.xml").exists() for item in OBJECT_SETS["grasp-variety"] + PANDA_OBJECTS
        ):
            self.skipTest("Local variety assets are absent")
        sources = [DEFAULT_FIXTURE_ROOT / asset / "model.xml" for _, asset, _ in APPLIANCES]
        if not all(p.exists() for p in sources):
            self.skipTest("Local appliance assets are absent")
        original_sources = [p.read_bytes() for p in sources]
        layout_sources = [LAYOUT, LAYOUT.with_suffix("").with_suffix(".yaml")]
        original_layouts = [p.read_bytes() for p in layout_sources]
        self.assertTrue(set(PANDA_OBJECTS).isdisjoint(OBJECT_SETS["grasp-variety"]))
        with gr1_scene_with_tools(
            SCENE,
            "gripper",
            object_set="grasp-variety",
            kitchen_layout=LAYOUT,
            kitchen_island_depth=0.9,
            kitchen_panda=True,
            panda_objects=True,
            kitchen_appliances=True,
        ) as (path, _):
            model = mujoco.MjModel.from_xml_path(path)
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, 0)
            mujoco.mj_forward(model, data)
            bodies = [model.body(f"obj{i}").id for i in range(12)]
            initial = data.xpos[bodies].copy()
            self.assertEqual(np.count_nonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE), 12)
            self.assertTrue(np.all(initial[:6, 0] < 0.49))
            panda = data.body("panda_base")
            self.assertAlmostEqual(panda.xpos[0], 1.35, places=6)
            local = (initial[6:] - panda.xpos) @ panda.xmat.reshape(3, 3)
            np.testing.assert_allclose(local[:, 0], [0.48] * 3 + [0.66] * 3, atol=0.001)
            self.assertTrue(np.all(np.linalg.norm(local[:, :2], axis=1) < 0.72))
            kitchen = data.body("hri_kitchen")
            signs = np.array(np.meshgrid(*[[-1, 1]] * 3)).T.reshape(-1, 3)
            counter = model.body("kitchen_preparation_counter_island_main").id
            low, high = object_bounds(model, data, counter)
            corners = (low + high) / 2 + signs * (high - low) / 2
            world = (corners - kitchen.xpos) @ kitchen.xmat.reshape(3, 3)
            self.assertAlmostEqual(np.ptp(world[:, 1]), 0.9, delta=0.005)
            pedestal = data.body("kitchen_pedestal_robot_station_main")
            np.testing.assert_allclose(pedestal.xpos[:2], panda.xpos[:2], atol=1e-6)
            for name, _, height in APPLIANCES:
                body = model.body(f"appliance_{name}").id
                descendants = body_descendants(model, body)
                self.assertEqual(sum(model.body_jntnum[list(descendants)]), 0)
                low, high = object_bounds(model, data, body)
                corners = (low + high) / 2 + signs * (high - low) / 2
                world = (corners - kitchen.xpos) @ kitchen.xmat.reshape(3, 3)
                low, high = world.min(0), world.max(0)
                self.assertAlmostEqual(low[2], 0.921, delta=0.002)
                self.assertAlmostEqual(high[2] - low[2], height, delta=0.005)
                self.assertGreater(low[0], -2.4)
                self.assertLess(high[0], -1.3)
                self.assertGreater(low[1], -0.55)
                self.assertLess(high[1], 0.55)
                visual = [
                    g for g in range(model.ngeom) if model.geom_bodyid[g] in descendants and model.geom_group[g] == 1
                ]
                self.assertTrue(visual)
                self.assertTrue(any(model.geom_matid[g] >= 0 for g in visual))
            for _ in range(1500):
                mujoco.mj_step(model, data)
            self.assertFalse(data.warning.number.any())
            np.testing.assert_allclose(data.xpos[bodies, :2], initial[:, :2], atol=0.02)
            self.assertTrue(np.all(data.xpos[bodies, 2] > -0.05))
            for contact in data.contact:
                owners = []
                for geom in contact.geom:
                    body = int(model.geom_bodyid[geom])
                    while body and body not in bodies:
                        body = int(model.body_parentid[body])
                    owners.append(body)
                self.assertFalse(all(owners) and owners[0] != owners[1])
        self.assertEqual([p.read_bytes() for p in sources], original_sources)
        self.assertEqual([p.read_bytes() for p in layout_sources], original_layouts)

    def test_mount_faces_gr1_and_articulated_drives_hold_home(self):
        import mujoco
        import numpy as np
        from cooke.human.gr1_end_effectors import gr1_scene_with_tools
        from cooke.robot.kitchen_panda import PANDA_HOME

        original = mujoco.MjModel.from_xml_path(SCENE)
        source_bytes = PANDA.read_bytes()
        with gr1_scene_with_tools(SCENE, "gripper", kitchen_layout=LAYOUT, kitchen_panda=True) as (path, _):
            model = mujoco.MjModel.from_xml_path(path)
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, 0)
            mujoco.mj_forward(model, data)
            self.assertEqual(model.nq, original.nq + 4 + 9)
            self.assertEqual(model.nu, original.nu + 4 + 9)
            kitchen, panda = data.body("hri_kitchen"), data.body("panda_base")
            world_position = kitchen.xmat.reshape(3, 3).T @ (panda.xpos - kitchen.xpos)
            np.testing.assert_allclose(world_position, [-0.3, 0.82, 0.76], atol=1e-7)
            np.testing.assert_allclose(panda.xmat.reshape(3, 3)[:, 0], [-1, 0, 0], atol=1e-7)
            self.assertGreater(panda.xpos[0], 1.5)
            self.assertEqual(model.body("panda_base").jntnum[0], 0)
            previous = mujoco.MjData(model)
            mujoco.mj_copyData(previous, model, data)
            previous.joint("panda_joint7").qpos[0] = -np.pi / 4
            mujoco.mj_forward(model, previous)
            old_hand, new_hand = previous.body("panda_hand"), data.body("panda_hand")
            np.testing.assert_allclose(new_hand.xpos, old_hand.xpos, atol=1e-8)
            relative = old_hand.xmat.reshape(3, 3).T @ new_hand.xmat.reshape(3, 3)
            np.testing.assert_allclose(relative, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-8)
            for name, target in PANDA_HOME.items():
                self.assertAlmostEqual(data.joint(name).qpos[0], target)
                joint_id = model.joint(name).id
                actuator_ids = np.flatnonzero(model.actuator_trnid[:, 0] == joint_id)
                self.assertEqual(len(actuator_ids), 1)
                self.assertEqual(model.actuator_trntype[actuator_ids[0]], mujoco.mjtTrn.mjTRN_JOINT)
                self.assertAlmostEqual(data.ctrl[actuator_ids[0]], target)
            for _ in range(1500):
                mujoco.mj_step(model, data)
            self.assertFalse(data.warning.number.any())
            for name, target in PANDA_HOME.items():
                self.assertAlmostEqual(data.joint(name).qpos[0], target, delta=0.015)
            for contact in data.contact:
                bodies = [model.body(model.geom_bodyid[g]).name for g in contact.geom]
                self.assertFalse(any(name.startswith("panda_") for name in bodies), bodies)
            actuator = model.actuator("panda_actuator1").id
            data.ctrl[actuator] = 0.1
            for _ in range(500):
                mujoco.mj_step(model, data)
            self.assertAlmostEqual(data.joint("panda_joint1").qpos[0], 0.1, delta=0.01)
        self.assertEqual(PANDA.read_bytes(), source_bytes)


if __name__ == "__main__":
    unittest.main()
