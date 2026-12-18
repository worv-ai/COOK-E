"""Object assembly and contact tests; real RoboCasa checks skip if assets are absent."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

HAVE_MUJOCO = all(importlib.util.find_spec(name) for name in ("mujoco", "numpy"))
ROOT = Path(__file__).resolve().parents[1]
SCENE = str(ROOT / "assets/fourier/gr1_robosuite/scene_gr1.xml")


@unittest.skipUnless(HAVE_MUJOCO, "MuJoCo is required")
class ObjaverseTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        path = self.root / "test/cube"
        path.mkdir(parents=True)
        (path / "cube.obj").write_text(
            "v -1 -1 -1\nv 1 -1 -1\nv 1 1 -1\nv -1 1 -1\n"
            "v -1 -1 1\nv 1 -1 1\nv 1 1 1\nv -1 1 1\n"
            "f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\n"
            "f 4 8 7\nf 4 7 3\nf 1 5 8\nf 1 8 4\nf 2 3 7\nf 2 7 6\n"
        )
        (path / "model.xml").write_text("""<mujoco>
          <asset><mesh name="cube" file="cube.obj" scale=".05 .05 .05"/></asset>
          <default><default class="collision"><geom density="1000"/></default></default>
          <worldbody><body><body name="object">
            <geom type="mesh" mesh="cube" contype="0" conaffinity="0" group="1"/>
            <geom type="mesh" mesh="cube" class="collision"/>
          </body></body></worldbody>
        </mujoco>""")

    def test_duplicate_instances_scale_mass_home_and_table_contacts(self):
        import mujoco
        import numpy as np
        from cooke.human.gr1_end_effectors import gr1_scene_with_tools

        with gr1_scene_with_tools(SCENE, "none", ("test/cube", "test/cube"), self.root, 0.5, 0.12) as (path, _):
            model = mujoco.MjModel.from_xml_path(path)
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, 0)
            for index in range(2):
                self.assertAlmostEqual(model.body_subtreemass[model.body(f"obj{index}").id], 0.12)
                joint = model.joint(f"obj{index}_free")
                self.assertEqual(joint.type, mujoco.mjtJoint.mjJNT_FREE)
                qpos = data.qpos[joint.qposadr[0] : joint.qposadr[0] + 7]
                np.testing.assert_allclose(qpos, [0.46, -0.2 if index == 0 else 0.2, 0.028, 1, 0, 0, 0], atol=1e-6)
                mesh = model.mesh(f"obj{index}_cube").id
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                np.testing.assert_allclose(
                    np.ptp(model.mesh_vert[start : start + count], axis=0), [0.05] * 3, atol=1e-6
                )
            for _ in range(500):
                mujoco.mj_step(model, data)
            for index in range(2):
                self.assertAlmostEqual(data.xpos[model.body(f"obj{index}").id, 2], 0.025, delta=0.001)
            self.assertFalse(np.any(data.warning.number))
            self.assertGreater(data.ncon, 0)

    def test_bad_selection_and_parameters_fail_clearly(self):
        from cooke.human.gr1_end_effectors import gr1_scene_with_tools

        for objects, scale, mass, error in [
            (("missing/item",), 1, 0.1, FileNotFoundError),
            (("test/cube",), 0, 0.1, ValueError),
            (("test/cube",), 1, float("nan"), ValueError),
            (("test/cube",), 10, 0.1, ValueError),
            (("test/cube",) * 7, 1, 0.1, ValueError),
        ]:
            with self.subTest(objects=objects, scale=scale, mass=mass), self.assertRaises(error):
                with gr1_scene_with_tools(SCENE, "none", objects, self.root, scale, mass):
                    pass

    def test_named_set_validation_and_overlap_rejection(self):
        import xml.etree.ElementTree as ET
        from cooke.kitchen.objaverse_objects import add_objaverse_objects, resolve_object_set

        preset = resolve_object_set((), "grasp-variety")
        self.assertEqual(len(preset), 6)
        self.assertTrue({"knife", "banana", "alcohol"}.issubset({p.split("/")[0] for p in preset}))
        for objects, name in (((), "missing"), (("test/cube",), "grasp-variety")):
            with self.assertRaises(ValueError):
                resolve_object_set(objects, name)
        scene = ET.fromstring("<mujoco><asset/><default/><worldbody/></mujoco>")
        with self.assertRaisesRegex(ValueError, "too close"):
            add_objaverse_objects(scene, ("test/cube", "test/cube"), self.root, positions=[(0.4, 0), (0.45, 0)])

    def test_six_objects_fit_standalone_table(self):
        import mujoco
        import numpy as np
        from cooke.human.gr1_end_effectors import gr1_scene_with_tools

        with gr1_scene_with_tools(SCENE, "none", ("test/cube",) * 6, self.root, 0.5) as (path, _):
            model = mujoco.MjModel.from_xml_path(path)
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, 0)
            for _ in range(500):
                mujoco.mj_step(model, data)
            self.assertFalse(np.any(data.warning.number))
            for i in range(6):
                self.assertAlmostEqual(data.xpos[model.body(f"obj{i}").id, 2], 0.025, delta=0.001)

    def test_real_apple_gripper_contact_holds_and_releases(self):
        import mujoco
        import numpy as np
        from cooke.human.gr1_end_effectors import gr1_scene_with_tools
        from cooke.kitchen.objaverse_objects import DEFAULT_OBJECT_ROOT

        if not (DEFAULT_OBJECT_ROOT / "apple/apple_0/model.xml").exists():
            self.skipTest("Local RoboCasa apple asset is absent")
        with gr1_scene_with_tools(SCENE, "gripper", ("apple/apple_0",)) as (path, configs):
            model = mujoco.MjModel.from_xml_path(path)
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, 0)
            mujoco.mj_forward(model, data)
            joint = model.joint("obj0_free")
            eef = model.body("right_eef").id
            center = data.xpos[eef] + data.xmat[eef].reshape(3, 3) @ np.array([0, 0, -0.087])
            data.qpos[joint.qposadr[0] : joint.qposadr[0] + 3] = center
            for name in configs["right_arm"]["joint_names"]:
                data.ctrl[model.actuator(name).id] = 0
            for _ in range(500):
                mujoco.mj_step(model, data)
            self.assertGreater(data.xpos[model.body("obj0").id, 2], 0.11)
            for name in configs["right_arm"]["joint_names"]:
                data.ctrl[model.actuator(name).id] = 0.04
            for _ in range(500):
                mujoco.mj_step(model, data)
            self.assertLess(data.xpos[model.body("obj0").id, 2], 0.05)
            self.assertFalse(np.any(data.warning.number))

    @unittest.skipUnless(importlib.util.find_spec("trimesh"), "trimesh is required")
    def test_real_object_textures_preserve_uv_corners(self):
        import mujoco
        import numpy as np
        from cooke.kitchen.objaverse_objects import DEFAULT_OBJECT_ROOT
        from cooke.runtime.isaac_mirror_viewer import geom_mesh, textured_geom_mesh

        path = DEFAULT_OBJECT_ROOT / "apple/apple_0/model.xml"
        if not path.exists():
            self.skipTest("Local RoboCasa apple asset is absent")
        model = mujoco.MjModel.from_xml_path(str(path))
        vertices, faces = geom_mesh(model, 0)
        textured = textured_geom_mesh(model, 0, vertices, faces)
        self.assertIsNotNone(textured)
        self.assertEqual(len(textured.vertices), faces.size)
        np.testing.assert_allclose(textured.vertices, vertices[faces.reshape(-1)])
        mesh = model.geom_dataid[0]
        start = model.mesh_faceadr[mesh]
        uv_indices = model.mesh_facetexcoord[start : start + len(faces)].reshape(-1)
        np.testing.assert_allclose(textured.visual.uv, model.mesh_texcoord[model.mesh_texcoordadr[mesh] + uv_indices])
        self.assertEqual(textured.visual.material.baseColorTexture.size, (1024, 1024))
        self.assertGreater(len(textured.export(file_type="glb")), 1000)

    def test_lod_key_follows_mesh_bytes_and_face_budget(self):
        import os
        from unittest import mock
        from cooke.kitchen import objaverse_objects as oo

        original = self.root / "test/cube/cube.obj"
        relocated = self.root / "other.obj"
        payload = original.read_bytes()
        relocated.write_bytes(payload)
        with mock.patch.object(oo, "LOD_CACHE", self.root / "cache"), mock.patch.object(oo, "_LOD_BYTES_PER_FACE", 0):
            first = Path(oo.render_lod_mesh(original, max_faces=8))
            self.assertNotEqual(first, original)
            self.assertEqual(oo.render_lod_mesh(relocated, max_faces=8), str(first))
            previous = relocated.stat()
            relocated.write_bytes(payload.replace(b"v -1", b"v -2", 1))
            os.utime(relocated, ns=(previous.st_atime_ns, previous.st_mtime_ns))
            self.assertNotEqual(oo.render_lod_mesh(relocated, max_faces=8), str(first))
            self.assertNotEqual(oo.render_lod_mesh(original, max_faces=9), str(first))

    def test_render_lod_clusters_huge_untextured_visual_meshes(self):
        """A visual OBJ over the face budget is replaced by a cached clustered copy with the same extent."""
        import mujoco
        import numpy as np
        from unittest import mock

        from cooke.kitchen import objaverse_objects as oo

        n = 120
        x, y = np.meshgrid(np.linspace(0, 0.3, n), np.linspace(0, 0.2, n))
        z = 0.01 * np.sin(x * 40) * np.cos(y * 30)
        idx = np.arange(n * n).reshape(n, n) + 1
        quads = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
        big = self.root / "tray/tray_9/visual/model_normalized_0.obj"
        big.parent.mkdir(parents=True)
        big.write_text(
            "".join(f"v {a:.5f} {b:.5f} {c:.5f}\nvt 0 0\n" for a, b, c in zip(x.ravel(), y.ravel(), z.ravel()))
            + "".join(f"f {a} {b} {c}\nf {a} {c} {d}\n" for a, b, c, d in quads)
        )
        with mock.patch.object(oo, "LOD_CACHE", self.root / "lod"):
            self.assertEqual(oo.render_lod_mesh(big, max_faces=4000, textured=True), str(big))
            self.assertEqual(oo.render_lod_mesh(big, max_faces=10**6), str(big))
            lod = oo.render_lod_mesh(big, max_faces=4000)
            self.assertNotEqual(lod, str(big))
            self.assertEqual(oo.render_lod_mesh(big, max_faces=4000), lod)

        def compiled(path):
            xml = f'<mujoco><asset><mesh name="m" file="{path}"/></asset><worldbody><geom type="mesh" mesh="m"/>'
            return mujoco.MjModel.from_xml_string(xml + "</worldbody></mujoco>")

        full, small = compiled(big), compiled(lod)
        self.assertLessEqual(int(small.mesh_facenum[0]), 4000)
        np.testing.assert_allclose(small.geom_aabb[0, 3:], full.geom_aabb[0, 3:], atol=0.004)


def _have_libraries():
    if not HAVE_MUJOCO:
        return False
    from cooke.kitchen.objaverse_objects import OBJECT_LIBRARIES

    return all(
        (root / probe / "model.xml").is_file()
        for root, probe in zip(OBJECT_LIBRARIES.values(), ("knife/knife_6", "ham/ham_3", "mayonnaise/Mayonnaise001"))
    )


LEGACY_BUILDS = {
    "knife/knife_6": (4, 3, "8769c9143b", 0.15, [0.0341, 0.2313, 0.014]),
    "plate/plate_1": (34, 33, "f32a45b84b", 0.15, [0.1823, 0.1818, 0.0111]),
    "cutting_board/cutting_board_13": (4, 1, "c8f0d01306", 0.15, [0.1671, 0.2468, 0.0054]),
    "tray/tray_1": (34, 33, "f32a45b84b", 0.15, [0.1489, 0.2084, 0.018]),
    "bowl/bowl_8": (19, 17, "107f51cac3", 0.15, [0.12, 0.12, 0.0494]),
    "pan/pan_3": (36, 33, "3bff08bdda", 0.15, [0.14, 0.246, 0.0293]),
    "pan/pan_22": (36, 33, "3bff08bdda", 0.15, [0.1059, 0.2085, 0.0675]),
    "shaker/shaker_3": (4, 3, "8769c9143b", 0.15, [0.0515, 0.0451, 0.095]),
    "cereal/cereal_0": (3, 1, "af7aa51f8c", 0.15, [0.0377, 0.1191, 0.145]),
    "spoon/spoon_5": (9, 8, "723302d32f", 0.15, [0.0365, 0.1826, 0.0396]),
    "ladle/ladle_0": (18, 17, "c179cba7da", 0.15, [0.0635, 0.2081, 0.1102]),
    "fork/fork_10": (34, 33, "f32a45b84b", 0.15, [0.0411, 0.2097, 0.0279]),
    "apple/apple_0": (18, 17, "c179cba7da", 0.15, [0.0758, 0.0754, 0.0755]),
}


@unittest.skipUnless(_have_libraries(), "RoboCasa object libraries not downloaded (--with-objects)")
class ObjectLibraryTests(unittest.TestCase):
    """RoboCasa's three object libraries behind one asset-id scheme (objaverse_objects.OBJECT_LIBRARIES)."""

    def prepared(self, identifier):
        import contextlib
        import io
        import xml.etree.ElementTree as ET

        import mujoco

        from cooke.kitchen.objaverse_objects import prepare_objaverse_object

        with contextlib.redirect_stdout(io.StringIO()):
            source, low, high = prepare_objaverse_object(identifier, mass=0.15, prefix="t_")
        return source, low, high, mujoco.MjModel.from_xml_string(ET.tostring(source, encoding="unicode"))

    def test_ids_resolve_to_their_library(self):
        from cooke.kitchen.objaverse_objects import (
            DEFAULT_OBJECT_ROOT,
            OBJECT_LIBRARIES,
            asset_category,
            object_library,
            objaverse_model_path,
        )

        for identifier in LEGACY_BUILDS:
            self.assertEqual(objaverse_model_path(identifier), DEFAULT_OBJECT_ROOT / identifier / "model.xml")
        self.assertEqual(objaverse_model_path("objaverse/knife/knife_6"), objaverse_model_path("knife/knife_6"))
        self.assertEqual(object_library("aigen/ham/ham_3"), ("aigen", "ham/ham_3"))
        self.assertEqual(objaverse_model_path("aigen/ham/ham_3"), OBJECT_LIBRARIES["aigen"] / "ham/ham_3/model.xml")
        lid = "lightwheel/jar/Jar017/Jar017_Lid"
        self.assertEqual(objaverse_model_path(lid), OBJECT_LIBRARIES["lightwheel"] / "jar/Jar017/Jar017_Lid/model.xml")
        self.assertEqual(asset_category(lid), "jar")
        self.assertEqual(asset_category("knife/knife_6"), "knife")
        with self.assertRaisesRegex(FileNotFoundError, "lightwheel/mayonnaise/Mayonnaise001"):
            objaverse_model_path("lightwheel/mayonnaise/Mayonnaise999")

    def test_existing_ids_build_as_before(self):
        import hashlib

        for identifier, expected in LEGACY_BUILDS.items():
            _, low, high, model = self.prepared(identifier)
            flags = "".join("c" if model.geom_contype[g] else "v" for g in range(model.ngeom))
            build = (
                model.ngeom,
                model.nmesh,
                hashlib.sha1(flags.encode()).hexdigest()[:10],
                round(float(model.body_mass.sum()), 6),
                [round(float(x), 4) for x in high - low],
            )
            self.assertEqual(build, expected, identifier)

    def test_catalog_lists_every_library_with_paste_ready_ids(self):
        from cooke.kitchen.objaverse_objects import OBJECT_LIBRARIES, object_catalog

        catalog = object_catalog()
        self.assertIn("knife_6", catalog["knife"])
        self.assertIn("ham_3", catalog["aigen/ham"])
        self.assertIn("Jar017/Jar017_Lid", catalog["lightwheel/jar"])
        files = sum(len(list(root.rglob("model.xml"))) for root in OBJECT_LIBRARIES.values())
        self.assertEqual(sum(map(len, catalog.values())), files)
        self.assertEqual(object_catalog(("objaverse",)).keys(), {c for c in catalog if "/" not in c})

    def test_new_library_models_build_with_their_collision_geometry(self):
        import numpy as np

        cases = {
            "lightwheel/mayonnaise/Mayonnaise001": 11,
            "lightwheel/blender_jug/BlenderJug001": 20,
            "lightwheel/jar/Jar017/Jar017_Lid": None,
            "aigen/ham/ham_3": 32,
        }
        for identifier, hulls in cases.items():
            source, low, high, model = self.prepared(identifier)
            collision = [g for g in range(model.ngeom) if model.geom_contype[g]]
            if hulls is not None:
                self.assertEqual(len(collision), hulls, identifier)
            self.assertTrue(collision, identifier)
            self.assertAlmostEqual(float(model.body_mass.sum()), 0.15, places=6)
            self.assertTrue(np.all(high - low > 0.005) and np.all(high - low < 0.5), identifier)
            shown = [g for g in range(model.ngeom) if not model.geom_contype[g] and model.geom_rgba[g, 3] > 0]
            self.assertTrue(shown, identifier)
            meshes = [g for g in range(model.ngeom) if model.geom_dataid[g] >= 0 and model.geom_type[g] == 7]
            visual = {g for g in meshes if model.mesh(model.geom_dataid[g]).name.endswith("_vis")}
            self.assertEqual(visual, {g for g in shown if g in meshes}, identifier)
            self.assertFalse(
                [model.geom(g).name for g in shown if "reg_" in model.geom(g).name], identifier
            )
            self.assertTrue(np.all(model.site_rgba[:, 3] == 0), identifier)
            self.assertIsNone(source.find("compiler"))


if __name__ == "__main__":
    unittest.main()
