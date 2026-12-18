"""The looks of the offline Isaac render (isaac_look): the studio look's surface classes, derived normal maps, seeded
lighting, the job's look block and the render label, and the robodojo look's stage (hidden MuJoCo room, RoboDojo's
table material, room and ground placed in RoboDojo's frame). No Isaac Sim needed; the HDRI download is stubbed."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
from PIL import Image

from cooke.runtime import isaac_look
from cooke.runtime.episode_render import render_label
from cooke.runtime.isaac_episode_export import isaac_settings

XML = """<mujoco><asset>
<texture name="kitchen_marble/marble_2d" type="2d" builtin="checker" rgb1=".9 .9 .9" rgb2=".6 .6 .6" width="64"
height="64"/>
<material name="kitchen_island_counter_top" texture="kitchen_marble/marble_2d"/>
<material name="kitchen_door_handle_mat" rgba=".7 .7 .7 1"/>
<material name="plate_mat" texture="kitchen_marble/marble_2d"/></asset>
<worldbody><light pos="0 0 3" dir="0 0 -1"/>
<geom name="counter" type="box" size=".5 .3 .02" material="kitchen_island_counter_top"/>
<geom name="handle" type="box" size=".05 .01 .01" pos="0 .4 0" material="kitchen_door_handle_mat"/>
<geom name="plate" type="box" size=".1 .1 .01" pos="0 0 .1" material="plate_mat"/></worldbody></mujoco>"""


class SurfaceTests(unittest.TestCase):
    def test_surface_classes_follow_robocasa_names(self):
        cases = {
            ("kitchen_sink_counter_island_counter_top", "kitchen_marble/marble_2d"): "counter",
            ("kitchen_left_cabinet_island_left_door_mat", "kitchen_flat/gray_2d"): "cabinet",
            ("kitchen_left_cabinet_island_left_door_handle_mat", "kitchen_metals/bright_metal"): "metal",
            ("kitchen_floor_room_wall_mat", "kitchen_floor_room_wall"): "floor",
            ("kitchen_rear_wall_room_wall_mat", "kitchen_rear_wall_room_wall"): "wall",
            ("kitchen_ingredient_shelves_left_rear_storage_level0_mat", "kitchen_flat/gray_2d"): "cabinet",
            ("kitchen_cooktop_island_Body001_material", None): None,
            ("avatar_body", "avatar_body"): None,
            (None, None): None,
        }
        for (material, texture), expected in cases.items():
            self.assertEqual(isaac_look.classify_surface(material, texture), expected, material)

    def test_normal_map_from_height(self):
        flat = isaac_look.height_normal_map(Image.new("RGB", (32, 32), (120, 120, 120)), 2.0)
        np.testing.assert_array_equal(np.asarray(flat)[0, 0], [128, 128, 255])
        ramp = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
        normal = np.asarray(isaac_look.height_normal_map(Image.fromarray(ramp), 2.0, blur=0))
        self.assertLess(int(normal[32, 32, 0]), 128)
        self.assertEqual(int(normal[32, 32, 1]), 128)

    def test_overrides_cover_kitchen_surfaces_only(self):
        from cooke.runtime.isaac_mirror_viewer import export_scene

        model = mujoco.MjModel.from_xml_string(XML)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        with tempfile.TemporaryDirectory() as temp:
            scene = Path(temp) / "scene"
            scene.mkdir()
            export_scene(model, data, scene)
            overrides = isaac_look.surface_overrides(model, scene, Path(temp) / "look")
            counter, handle = str(model.geom("counter").id), str(model.geom("handle").id)
            self.assertEqual(set(overrides), {counter, handle})
            self.assertEqual(overrides[counter]["surface"], "counter")
            self.assertTrue(Path(overrides[counter]["normal"]).is_file())
            self.assertEqual((overrides[handle]["metallic"], "normal" in overrides[handle]), (1.0, False))


class LightingTests(unittest.TestCase):
    def test_seeded_variants_are_per_episode_and_repeatable(self):
        default = isaac_look.lighting_variant(None, "ep_a")
        self.assertEqual((default.hdri, default.dome_rotation, default.key_scale), (isaac_look.DEFAULT_HDRI, 0.0, 1.0))
        a = isaac_look.lighting_variant(7, "logs/x/ep_a")
        self.assertEqual(a, isaac_look.lighting_variant(7, "/elsewhere/ep_a"))
        variants = {isaac_look.lighting_variant(7, f"ep_{i}") for i in range(8)}
        self.assertGreater(len(variants), 4)
        for v in variants:
            self.assertIn(v.hdri, isaac_look.HDRI_POOL)
            self.assertTrue(700 <= v.dome_intensity <= 1300 and 0 <= v.dome_rotation < 360)
            self.assertTrue(3500 <= v.key_temperature <= 7000 and 0.5 <= v.key_scale <= 1.2)
        self.assertEqual(isaac_look.lighting_variant(7, "ep_a", hdri="my.hdr").hdri, "my.hdr")

    def test_look_block_settings_and_label(self):
        self.assertEqual(isaac_look.look_spec("classic", None, None, None, "ep"), {})
        with self.assertRaises(ValueError):
            isaac_look.look_spec("glossy", None, None, None, "ep")
        model = mujoco.MjModel.from_xml_string(XML)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        from cooke.runtime.isaac_mirror_viewer import export_scene

        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "scene").mkdir()
            export_scene(model, data, Path(temp) / "scene")
            with patch.object(isaac_look, "fetch_hdri", side_effect=lambda name: Path(f"/hdri/{name}.hdr")):
                look = isaac_look.look_spec("studio", model, Path(temp) / "scene", temp, "ep_a", seed=3, exposure=0.5)
            json.dumps(look)
        self.assertEqual(look["hdri_path"], f"/hdri/{look['lighting']['hdri']}.hdr")
        self.assertEqual((look["name"], look["seed"], look["exposure"]), ("studio", 3, 0.5))
        settings = isaac_settings("RaytracedLighting", 8, 64, 256, 256, look=look)
        self.assertEqual(render_label(settings), "isaac:RaytracedLighting+studio/s3")
        self.assertEqual(render_label(isaac_settings("RaytracedLighting", 8, 64, 256, 256)), "isaac:RaytracedLighting")

    def test_hdri_path_is_used_as_is(self):
        with tempfile.NamedTemporaryFile(suffix=".hdr") as handle:
            self.assertEqual(isaac_look.fetch_hdri(handle.name), Path(handle.name).resolve())
        with self.assertRaises(FileNotFoundError):
            isaac_look.fetch_hdri("/nonexistent/room.exr")


KITCHEN_XML = """<mujoco><asset>
<texture name="kitchen_preparation_counter_island_top_look" type="2d" builtin="checker" rgb1=".6 .3 .1" rgb2=".5 .2 .1"
width="32" height="32"/>
<material name="kitchen_preparation_counter_island_top_look" texture="kitchen_preparation_counter_island_top_look"/>
<material name="kitchen_floor_room_wall_mat" rgba=".5 .5 .5 1"/>
<material name="kitchen_left_wall_room_wall_mat" rgba=".6 .3 .3 1"/>
<material name="kitchen_wall_cabinet_main_door_mat" rgba=".9 .9 .9 1"/></asset>
<worldbody><light pos="0 0 3" dir="0 0 -1"/>
<body name="hri_kitchen" pos=".7 0 -.965" quat=".70710678 0 0 .70710678">
<body name="kitchen_floor_room_main" pos="0 .45 -.02">
<geom name="floor" type="box" size="2.25 2.15 .02" material="kitchen_floor_room_wall_mat"/></body>
<body name="kitchen_left_wall_room_main" pos="-2.25 .45 1.05">
<geom name="wall" type="box" size=".02 2.15 1.05" material="kitchen_left_wall_room_wall_mat"/>
<geom name="wall_collision" type="box" size=".02 2.15 1.05" group="3"/></body>
<body name="kitchen_wall_cabinet_main" pos="2 0 1.5">
<geom name="cabinet" type="box" size=".3 .2 .3" material="kitchen_wall_cabinet_main_door_mat"/></body>
<body name="kitchen_preparation_counter_island_main" pos="0 -.05 .475" quat=".70710678 0 0 .70710678">
<geom name="top" type="box" pos="0 0 .45" size="HALF_X .7 .025" material="kitchen_preparation_counter_island_top_look"/>
</body></body>
<body name="cup" pos=".75 0 .05"><freejoint/><geom name="cup" type="cylinder" size=".04 .05"/></body>
</worldbody></mujoco>"""


def kitchen(table: bool = True, color: str | None = None):
    """The miniature kitchen; ``color`` "tint" or "plain": the table top as a scenario colours it
    (hri_kitchen.apply_counter_colors: its material plus COUNTER_COLOR_SUFFIX, rgba .4 .3 .2, texture kept or not)."""
    xml = KITCHEN_XML.replace("HALF_X", ".55" if table else ".6")
    if color:
        from cooke.kitchen.hri_kitchen import COUNTER_COLOR_SUFFIX

        look = "kitchen_preparation_counter_island_top_look"
        texture = f' texture="{look}"' if color == "tint" else ""
        xml = xml.replace(
            "</asset>", f'<material name="{look}{COUNTER_COLOR_SUFFIX}" rgba=".4 .3 .2 1"{texture}/></asset>'
        ).replace(f'material="{look}"/>', f'material="{look}{COUNTER_COLOR_SUFFIX}"/>')
    model = mujoco.MjModel.from_xml_string(xml)
    return model, {name: model.geom(name).id for name in ("floor", "wall", "cabinet", "top", "cup")}


@unittest.skipUnless(isaac_look.ROBODOJO_HDRI.is_file(), "needs third_party/RoboDojo's Assets")
class RoboDojoLookTests(unittest.TestCase):
    def test_room_and_table_selection(self):
        model, ids = kitchen()
        self.assertEqual(isaac_look.room_geoms(model), [ids["floor"], ids["wall"]])
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        tables, frame = isaac_look.robodojo_table(model, data)
        self.assertEqual(tables, [ids["top"]])
        np.testing.assert_allclose(frame[0], [0.7, 0.0, -0.965], atol=1e-9)
        np.testing.assert_allclose(frame[1], [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)], atol=1e-9)
        model, ids = kitchen(table=False)
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        self.assertEqual(isaac_look.robodojo_table(model, data), ([], None))

    def test_stage_places_robodojos_room_ground_and_table_material(self):
        model, ids = kitchen()
        stage = isaac_look.robodojo_stage(model)
        json.dumps(stage)
        self.assertEqual(stage["hide_geoms"], [ids["floor"], ids["wall"]])
        self.assertEqual(set(stage["mdl_geoms"]), {str(ids["top"])})
        table = stage["mdl_geoms"][str(ids["top"])]
        self.assertEqual(
            (Path(table["mdl"]).relative_to(isaac_look.ROBODOJO_ASSETS).as_posix(), table["material"]),
            ("Material/material_0122/Mahogany_Planks.mdl", "Mahogany_Planks"),
        )
        self.assertTrue(Path(table["mdl"]).is_file())
        (room,) = stage["references"]
        self.assertTrue(room["usd"].endswith("Room/Simple_Room_nolight/simple_room_nolight.usd"))
        self.assertEqual(room["scale"], [0.5, 0.5, 0.5])
        quat = [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]
        np.testing.assert_allclose(room["pose"], [0.7, 0.0, -0.965 - 0.0475, *quat], atol=1e-9)
        ground = stage["ground"]
        self.assertEqual(
            (Path(ground["mdl"]).name, ground["material"]), ("Wood_Tiles_Fineline.mdl", "Wood_Tiles_Fineline")
        )
        self.assertEqual(ground["size"], [7.0, 7.0, 0.1])
        np.testing.assert_allclose(ground["pose"], [0.7, 0.0, -0.965 - 0.05, *quat], atol=1e-9)
        self.assertEqual(isaac_look.robodojo_stage(kitchen(table=False)[0]), {})

    def test_scenario_table_colour_wins_but_the_room_stays(self):
        """A table a scenario coloured (kitchen.counter_tops) is still RoboDojo's table, so the room, ground and
        lights apply; a tint multiplies the mahogany MDL's diffuse_tint, a plain colour keeps the exported colour."""
        for color in ("tint", "plain"):
            with self.subTest(color=color):
                model, ids = kitchen(color=color)
                stage = isaac_look.robodojo_stage(model)
                json.dumps(stage)
                self.assertEqual([r["name"] for r in stage["references"]], ["robodojo_room"])
                self.assertEqual(stage["hide_geoms"], [ids["floor"], ids["wall"]])
                look = isaac_look.look_spec("robodojo", model, None, None, "ep")
                self.assertEqual(look["lighting"]["key_scale"], 0.0)
                entry = stage["mdl_geoms"].get(str(ids["top"]))
                if color == "plain":
                    self.assertIsNone(entry)
                else:
                    self.assertEqual(entry["material"], "Mahogany_Planks")
                    np.testing.assert_allclose(entry["inputs"]["diffuse_tint"], [0.1, 0.075, 0.05])

    def test_look_block_is_robodojos_fixed_lighting(self):
        model, _ = kitchen()
        look = isaac_look.look_spec("robodojo", model, None, None, "ep_a", seed=3, hdri="lebombo", exposure=0.5)
        json.dumps(look)
        self.assertEqual((look["name"], look["seed"], look["exposure"], look["surfaces"]), ("robodojo", None, 0.5, {}))
        self.assertEqual(Path(look["hdri_path"]), isaac_look.ROBODOJO_HDRI)
        lighting = look["lighting"]
        self.assertEqual((lighting["dome_intensity"], lighting["dome_rotation"]), (1000.0, 0.0))
        self.assertEqual((lighting["key_scale"], lighting["key_temperature"]), (0.0, None))
        self.assertEqual(look["rtx"]["/rtx/sceneDb/ambientLightIntensity"], 1.0)
        self.assertTrue(look["rtx"]["/rtx-transient/dldenoiser/enabled"])
        self.assertEqual(look["offline_rtx"], {"/rtx-transient/dldenoiser/enabled": False})
        self.assertTrue(look["stage"]["references"])
        bare = isaac_look.look_spec("robodojo", kitchen(table=False)[0], None, None, "ep_a")
        self.assertEqual((bare["stage"], bare["lighting"]["key_scale"]), ({}, 1.0))
        settings = isaac_settings("RaytracedLighting", 8, 64, 1280, 720, look=look)
        self.assertEqual(render_label(settings), "isaac:RaytracedLighting+robodojo")
        self.assertEqual(settings["rt_subframes"], 64)
        self.assertEqual(isaac_look.look_label("robodojo", 3), "+robodojo")


class CliTests(unittest.TestCase):
    def test_render_episode_forwards_the_look(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "render_episode_cli", Path(__file__).resolve().parents[1] / "scripts/tools/render_episode.py"
        )
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        from cooke.runtime import episode_render, isaac_episode_export

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(isaac_episode_export, "render_episodes", return_value=[]) as render,
            patch.object(episode_render, "read_manifest", return_value={}),
        ):
            cli.main(
                (Path(temp),), renderer="isaac", isaac_look="studio", isaac_light_seed=2, isaac_hdri="lebombo",
                isaac_exposure=-0.5, isaac_hdri_background=False,
            )  # fmt: skip
        options = render.call_args.kwargs
        self.assertEqual(
            (options["look"], options["light_seed"], options["hdri"], options["exposure"], options["hdri_background"]),
            ("studio", 2, "lebombo", -0.5, False),
        )
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(isaac_episode_export, "render_episodes", return_value=[]) as render,
            patch.object(episode_render, "read_manifest", return_value={}),
        ):
            cli.main((Path(temp),), renderer="isaac", isaac_look="robodojo", isaac_exposure=0.25)
        self.assertEqual((render.call_args.kwargs["look"], render.call_args.kwargs["exposure"]), ("robodojo", 0.25))


if __name__ == "__main__":
    unittest.main()
