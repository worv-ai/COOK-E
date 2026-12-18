"""Custom kitchen composition checks using the installed benchmark compiler."""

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
HAVE_MUJOCO = all(importlib.util.find_spec(name) for name in ("mujoco", "numpy"))
HAVE_KITCHEN = HAVE_MUJOCO and LAYOUT.exists() and (BENCHMARK / "support/.venv_robocasa/bin/python").exists()


@unittest.skipUnless(HAVE_MUJOCO, "MuJoCo is required")
class KitchenValidationTests(unittest.TestCase):
    def test_invalid_layout_or_style_fails_before_compilation(self):
        from cooke.kitchen.hri_kitchen import _compile_layout

        with TemporaryDirectory() as temp:
            path = Path(temp) / "layout061.yaml"
            with self.assertRaisesRegex(ValueError, "kitchen file"):
                _compile_layout(path, 1, Path(temp), None, ROOT)
            path.write_text("hri: {}\n")
            with self.assertRaisesRegex(ValueError, "style"):
                _compile_layout(path, 0, Path(temp), None, ROOT)
            with self.assertRaisesRegex(FileNotFoundError, "compilation needs"):
                _compile_layout(path, 1, Path(temp), Path(temp) / "missing_python", ROOT)

    def test_compiler_drops_an_egl_device_that_is_not_a_visible_gpu(self):
        """robosuite in the compiler asserts MUJOCO_EGL_DEVICE_ID is among CUDA_VISIBLE_DEVICES: a software-EGL device
        chosen for the caller on a GPU node is left out, a matching one and a CPU node's are kept."""
        from cooke.kitchen.hri_kitchen import compiler_env

        env = compiler_env({"CUDA_VISIBLE_DEVICES": "0", "MUJOCO_EGL_DEVICE_ID": "8", "PATH": "/bin"})
        self.assertNotIn("MUJOCO_EGL_DEVICE_ID", env)
        self.assertEqual((env["MUJOCO_GL"], env["PATH"]), ("egl", "/bin"))
        kept = compiler_env({"CUDA_VISIBLE_DEVICES": "2,3", "MUJOCO_EGL_DEVICE_ID": "3"})
        self.assertEqual(kept["MUJOCO_EGL_DEVICE_ID"], "3")
        self.assertEqual(compiler_env({"MUJOCO_EGL_DEVICE_ID": "8"})["MUJOCO_EGL_DEVICE_ID"], "8")


@unittest.skipUnless(HAVE_KITCHEN, "Local HRI benchmark and its RoboCasa compiler are required")
class KitchenIntegrationTests(unittest.TestCase):
    def test_compact_island_preserves_appliance_sizes_and_edge_clearances(self):
        import numpy as np
        from cooke.kitchen.hri_kitchen import compact_island_layout

        original, old_metadata = compact_island_layout(LAYOUT, 1.1)
        compact, metadata = compact_island_layout(LAYOUT, 0.9)
        for before, after in zip(original["island"]["worktops"], compact["island"]["worktops"]):
            if before["type"] == "counter":
                self.assertAlmostEqual(after["size"][1], 0.9)
                np.testing.assert_allclose(np.array(after["size"])[[0, 2]], np.array(before["size"])[[0, 2]])
            else:
                self.assertEqual(before, after)
        for role, shift in (("human_pose", 0.1), ("robot_base_pose", -0.1)):
            np.testing.assert_allclose(np.array(metadata[role]) - old_metadata[role], [0, shift, 0, 0])
        self.assertEqual(original["rear_storage"], compact["rear_storage"])
        for depth in (0.8, 1.6, float("nan")):
            with self.subTest(depth=depth), self.assertRaisesRegex(ValueError, "depth must be"):
                compact_island_layout(LAYOUT, depth)

    def test_variety_preset_settles_without_object_overlap(self):
        import mujoco
        import numpy as np
        from cooke.human.gr1_end_effectors import gr1_scene_with_tools
        from cooke.kitchen.objaverse_objects import DEFAULT_OBJECT_ROOT, OBJECT_SETS

        if not all((DEFAULT_OBJECT_ROOT / name / "model.xml").exists() for name in OBJECT_SETS["grasp-variety"]):
            self.skipTest("Local variety assets are absent")
        with gr1_scene_with_tools(SCENE, "dex", object_set="grasp-variety", kitchen_layout=LAYOUT) as (path, _):
            model = mujoco.MjModel.from_xml_path(path)
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, 0)
            mujoco.mj_forward(model, data)
            bodies = [model.body(f"obj{i}").id for i in range(6)]
            initial = data.xpos[bodies].copy()
            for _ in range(1000):
                mujoco.mj_step(model, data)
            self.assertFalse(np.any(data.warning.number))
            np.testing.assert_allclose(data.xpos[bodies, :2], initial[:, :2], atol=0.02)
            self.assertTrue(np.all(data.xpos[bodies, 2] > -0.05))
            self.assertTrue(np.all(data.xpos[bodies, 0] < 0.49))
            for contact in data.contact:
                owners = []
                for geom in contact.geom:
                    body = int(model.geom_bodyid[geom])
                    while body and body not in bodies:
                        body = int(model.body_parentid[body])
                    owners.append(body)
                self.assertFalse(all(owners) and owners[0] != owners[1])

    def test_custom_layout_physics_frame_and_source_preservation(self):
        import mujoco
        import numpy as np
        from cooke.human.gr1_end_effectors import gr1_scene_with_tools
        from cooke.kitchen.hri_kitchen import gr1_standing_height

        yaml = LAYOUT.with_suffix("").with_suffix(".yaml")
        export = BENCHMARK / "hri_scenes/outputs/kitchens/layout061_style001.xml"
        originals = {path: path.read_bytes() for path in (LAYOUT, yaml, export) if path.exists()}
        robot = mujoco.MjModel.from_xml_path(SCENE)
        height = gr1_standing_height(robot)
        with gr1_scene_with_tools(SCENE, "gripper", ("apple/apple_0", "mug/mug_0"), kitchen_layout=LAYOUT) as (path, _):
            model = mujoco.MjModel.from_xml_path(path)
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, 0)
            mujoco.mj_forward(model, data)
            self.assertEqual(model.nq, robot.nq + 4 + 14)
            self.assertEqual(model.nu, robot.nu + 4)
            self.assertEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "grasp_table"), -1)
            self.assertEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"), -1)
            self.assertFalse(any("hri_robot_static" in model.body(i).name for i in range(model.nbody)))
            for i in range(model.njnt):
                self.assertFalse(model.joint(i).name.startswith("kitchen_"))
            counter = model.body("kitchen_preparation_counter_island_main").id
            np.testing.assert_allclose(data.xpos[counter], [0.73, 0.6, 0.46 - height], atol=1e-6)
            kitchen = model.body("hri_kitchen").id
            for index, expected_world_xy in enumerate(([-0.12, -0.38], [-0.48, -0.38])):
                position = data.xpos[model.body(f"obj{index}").id]
                self.assertAlmostEqual(position[0], 0.35, delta=0.001)
                world = data.xmat[kitchen].reshape(3, 3).T @ (position - data.xpos[kitchen])
                np.testing.assert_allclose(world[:2], expected_world_xy, atol=0.001)
            for contact in data.contact:
                names = [model.geom(int(geom)).name for geom in contact.geom]
                self.assertFalse(any(name.startswith("kitchen_") for name in names), names)
            np.testing.assert_allclose(data.xpos[model.body("base").id], [0, 0, 0])
            metadata = json.loads(LAYOUT.read_text())
            for zone in metadata["zones"]:
                geom = model.geom("kitchen_hri_zone_" + zone["name"])
                np.testing.assert_allclose(geom.size, np.array(zone["size"]) / 2)
                self.assertEqual(geom.contype, 0)
            for node in ET.parse(path).iter():
                if node.get("file"):
                    self.assertTrue(Path(node.get("file")).is_absolute())
                    self.assertTrue(Path(node.get("file")).exists())
            for _ in range(500):
                mujoco.mj_step(model, data)
            self.assertFalse(np.any(data.warning.number))
            self.assertTrue(np.all(np.isfinite(data.qpos)))
            for i in range(2):
                position = data.xpos[model.body(f"obj{i}").id]
                self.assertGreater(position[2], 0.92 - height)
                self.assertLess(position[2], 0.92 - height + 0.10)
                self.assertAlmostEqual(position[0], 0.35, delta=0.02)
        for path, content in originals.items():
            self.assertEqual(path.read_bytes(), content)


if __name__ == "__main__":
    unittest.main()
