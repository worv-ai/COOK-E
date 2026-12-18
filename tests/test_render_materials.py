"""PBR material layers and food subsurface parameters through both renderer exporters."""

import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

HAVE_DEPS = all(importlib.util.find_spec(name) for name in ("mujoco", "trimesh", "PIL"))


def _glb_json(glb: bytes) -> dict:
    length = struct.unpack("<I", glb[12:16])[0]
    return json.loads(glb[20 : 20 + length])


@unittest.skipUnless(HAVE_DEPS, "MuJoCo, trimesh and Pillow are required")
class LayeredMaterialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mujoco
        from PIL import Image

        cls.folder = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(0)
        Image.fromarray(rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)).save(cls.folder / "diff.png")
        Image.fromarray(np.full((128, 128, 3), (128, 128, 255), dtype=np.uint8)).save(cls.folder / "nor.png")
        orm = np.dstack(
            [np.full((128, 128), 255, np.uint8), np.full((128, 128), 64, np.uint8), np.zeros((128, 128), np.uint8)]
        )
        Image.fromarray(orm).save(cls.folder / "arm.png")
        Image.fromarray(np.full((128, 128), 200, np.uint8)).save(cls.folder / "rough.png")
        xml = f"""<mujoco><asset>
            <texture name="t_rgb" type="2d" file="{cls.folder}/diff.png"/>
            <texture name="t_n" type="2d" file="{cls.folder}/nor.png"/>
            <texture name="t_orm" type="2d" file="{cls.folder}/arm.png"/>
            <texture name="t_rough" type="2d" file="{cls.folder}/rough.png"/>
            <material name="apple_mat">
              <layer texture="t_rgb" role="rgb"/><layer texture="t_n" role="normal"/><layer texture="t_orm" role="orm"/>
            </material>
            <material name="split_mat" metallic="0.25"><layer texture="t_rgb" role="rgb"/><layer texture="t_rough" role="roughness"/></material>
            <material name="plain" texture="t_rgb"/>
          </asset><worldbody>
            <body name="b1"><geom name="apple_g0" type="box" size=".05 .05 .05" material="apple_mat"/></body>
            <body name="b2"><geom name="split" type="box" size=".05 .05 .05" material="split_mat"/></body>
            <body name="b3"><geom name="plain_box" type="box" size=".05 .05 .05" material="plain"/></body>
            <body name="b4"><geom name="prop_ribs_g0" type="box" size=".05 .05 .05" rgba=".5 .2 .1 1"/></body>
          </worldbody></mujoco>"""
        cls.model = mujoco.MjModel.from_xml_string(xml)
        cls.data = mujoco.MjData(cls.model)
        mujoco.mj_forward(cls.model, cls.data)

    def test_layers_are_collected_and_legacy_materials_keep_their_look(self):
        from cooke.runtime.render_materials import LEGACY_ROUGHNESS, material_maps

        layered = material_maps(self.model, self.model.material("apple_mat").id, texture_size=64)
        self.assertIsNotNone(layered.normal)
        self.assertIsNotNone(layered.orm)
        self.assertEqual(layered.base_color.size, (64, 64))
        self.assertEqual((layered.roughness, layered.metallic), (1.0, 1.0))
        split = material_maps(self.model, self.model.material("split_mat").id)
        self.assertIsNotNone(split.orm)
        self.assertEqual(np.asarray(split.orm)[0, 0].tolist(), [255, 200, 255])
        self.assertEqual((split.roughness, split.metallic), (1.0, 0.25))
        plain = material_maps(self.model, self.model.material("plain").id)
        self.assertIsNone(plain.normal)
        self.assertEqual((plain.roughness, plain.metallic), (LEGACY_ROUGHNESS, 0.0))
        off = material_maps(self.model, self.model.material("apple_mat").id, pbr=False)
        self.assertIsNone(off.normal)
        self.assertEqual(off.roughness, LEGACY_ROUGHNESS)

    def test_glb_carries_normal_and_orm_textures(self):
        from cooke.runtime.isaac_mirror_viewer import geom_mesh, textured_geom_mesh

        geom = self.model.geom("apple_g0").id
        mesh = textured_geom_mesh(self.model, geom, *geom_mesh(self.model, geom), texture_size=64)
        material = _glb_json(mesh.export(file_type="glb"))["materials"][0]
        self.assertIn("normalTexture", material)
        self.assertIn("occlusionTexture", material)
        self.assertIn("metallicRoughnessTexture", material["pbrMetallicRoughness"])
        legacy = textured_geom_mesh(self.model, geom, *geom_mesh(self.model, geom), pbr=False)
        self.assertNotIn("normalTexture", _glb_json(legacy.export(file_type="glb"))["materials"][0])

    def test_subsurface_registry_and_glb_extensions(self):
        from cooke.runtime.render_materials import (
            MEAT,
            PRODUCE,
            add_subsurface_extensions,
            subsurface_for,
        )
        from cooke.runtime.isaac_mirror_viewer import geom_mesh, textured_geom_mesh

        self.assertIs(subsurface_for("prop_ribs_g0"), MEAT)
        self.assertIs(subsurface_for("prop_rib_rack_g1"), MEAT)
        self.assertIsNone(subsurface_for("prop_tray_g0"))
        self.assertIsNone(subsurface_for("prop_bowl_g2", "prop_oven_g0"))
        self.assertIs(subsurface_for(None, "obj0_apple_0_g0"), PRODUCE)
        self.assertIsNone(subsurface_for("plain_box", "kitchen_counter"))
        geom = self.model.geom("apple_g0").id
        glb = textured_geom_mesh(self.model, geom, *geom_mesh(self.model, geom), texture_size=64).export(
            file_type="glb"
        )
        patched = add_subsurface_extensions(glb, MEAT)
        document = _glb_json(patched)
        self.assertEqual(struct.unpack("<I", patched[8:12])[0], len(patched))
        self.assertIn("KHR_materials_transmission", document["extensionsUsed"])
        extensions = document["materials"][0]["extensions"]
        self.assertAlmostEqual(extensions["KHR_materials_transmission"]["transmissionFactor"], MEAT.transmission)
        self.assertEqual(extensions["KHR_materials_volume"]["attenuationColor"], list(MEAT.scattering_color))

    def test_obj_mesh_textures_keep_their_orientation(self):
        """MuJoCo flips OBJ 'vt' to a top-origin convention; the export must undo it so glTF samples the same texel."""
        import mujoco
        from PIL import Image

        from cooke.runtime.isaac_mirror_viewer import geom_mesh, textured_geom_mesh

        folder = Path(tempfile.mkdtemp())
        image = np.zeros((8, 8, 3), np.uint8)
        image[:4] = (255, 0, 0)
        image[4:] = (0, 0, 255)
        Image.fromarray(image).save(folder / "tb.png")
        obj = "v 0 0 0\nv 1 0 0\nv 1 0 1\nv 0 0 1\nv 0 0.01 0\nv 1 0.01 0\nv 1 0.01 1\nv 0 0.01 1\n"
        obj += "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf 1/1 2/2 3/3\nf 1/1 3/3 4/4\nf 5/1 7/3 6/2\nf 5/1 8/4 7/3\n"
        (folder / "quad.obj").write_text(obj)
        xml = (
            f'<mujoco><asset><texture name="t" type="2d" file="{folder}/tb.png"/><material name="m" texture="t"/>'
            f'<mesh name="q" file="{folder}/quad.obj"/></asset><worldbody>'
            '<geom name="q" type="mesh" mesh="q" material="m" contype="0" conaffinity="0"/></worldbody></mujoco>'
        )
        model = mujoco.MjModel.from_xml_string(xml)
        mesh = textured_geom_mesh(model, 0, *geom_mesh(model, 0))
        top = mesh.vertices[:, 2] > 0
        self.assertTrue(np.allclose(mesh.visual.uv[top, 1], 1.0))
        self.assertTrue(np.allclose(mesh.visual.uv[~top, 1], 0.0))
        glb = _glb_json(mesh.export(file_type="glb"))
        self.assertEqual(len(glb["images"]), 1)

    def test_isaac_export_writes_maps_factors_and_subsurface(self):
        from cooke.runtime.isaac_mirror_viewer import export_scene

        out = Path(tempfile.mkdtemp())
        export_scene(self.model, self.data, out, pbr=True, texture_size=64, subsurface=True)
        scene = json.loads((out / "scene.json").read_text())
        self.assertEqual(scene["version"], 2)
        geoms = {g["id"]: g for g in scene["geoms"]}
        apple = geoms[self.model.geom("apple_g0").id]
        self.assertEqual(set(apple["maps"]), {"normal", "orm"})
        self.assertTrue(all((out / name).is_file() for name in apple["maps"].values()))
        self.assertEqual(apple["roughness"], 1.0)
        self.assertEqual(apple["subsurface"]["weight"], 0.5)
        ribs = geoms[self.model.geom("prop_ribs_g0").id]
        self.assertIsNone(ribs["texture"])
        self.assertEqual(ribs["subsurface"]["weight"], 0.7)
        plain = geoms[self.model.geom("plain_box").id]
        self.assertEqual(plain["maps"], {})
        self.assertIsNone(plain["subsurface"])
        legacy = Path(tempfile.mkdtemp())
        export_scene(self.model, self.data, legacy, pbr=False)
        legacy_apple = {g["id"]: g for g in json.loads((legacy / "scene.json").read_text())["geoms"]}[apple["id"]]
        self.assertEqual(legacy_apple["maps"], {})
        self.assertIsNone(legacy_apple["subsurface"])


if __name__ == "__main__":
    unittest.main()
