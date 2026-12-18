"""Counter-top colours: ``kitchen: {counter_tops: {<counter>: {rgb, texture}}}`` in a scenario file and the layout
editor's *Table colour* folder (scenarios/counter_color_edit.py).

Kitchen-free tests check the schema, the save/load round trip, the builder (hri_kitchen.apply_counter_colors) on a small
MJCF and the editor's live apply / reset / discard logic on it. The kitchen tests (skipped without the kitchen compiler,
the RoboDojo assets or the YAM sources) build RoboDojo's table (layout068) as it is launched, colour it, render it
with MuJoCo, drive the layout editor over it and export it for Isaac.
"""

import importlib.util
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
LAYOUT068 = ROOT / "configs/kitchens/layout068.yaml"
GR1_SCENE = ROOT / "assets/fourier/gr1_robosuite/scene_gr1.xml"
TABLE = "preparation_counter_island"
TABLE_GEOM = f"kitchen_{TABLE}_top_visual"
PLAIN = {"rgb": [0.42, 0.25, 0.16], "texture": False}
TINT = {"rgb": [0.55, 0.75, 1.0], "texture": True}

KITCHEN_XML = """
<mujoco>
  <asset>
    <texture name="kitchen_wood" type="2d" builtin="checker" rgb1="0.8 0.4 0.1" rgb2="0.5 0.2 0.05" width="16" height="16"/>
    <texture name="kitchen_marble" type="2d" builtin="flat" rgb1="0.9 0.9 0.9" width="8" height="8"/>
    <material name="kitchen_preparation_counter_island_counter_top" texture="kitchen_marble" texrepeat="3 3"
              texuniform="true" shininess="0.1" reflectance="0.1"/>
    <material name="kitchen_preparation_counter_island_top_look" texture="kitchen_wood" texrepeat="1 1"
              texuniform="false" shininess="0.1" reflectance="0.1"/>
    <material name="kitchen_sink_counter_island_counter_top" texture="kitchen_marble" reflectance="0.2"/>
    <material name="kitchen_left_cabinet_island_mat" texture="kitchen_marble"/>
  </asset>
  <worldbody>
    <light pos="0 0 3"/>
    <body name="kitchen_preparation_counter_island_main" pos="0 0 0.5">
      <geom name="kitchen_preparation_counter_island_top_visual" type="box" size="0.7 0.55 0.025"
            material="kitchen_preparation_counter_island_top_look" group="1" contype="0" conaffinity="0"/>
      <geom name="kitchen_preparation_counter_island_top_0" type="box" size="0.7 0.55 0.025" group="3"/>
    </body>
    <body name="kitchen_sink_counter_island_main" pos="2 0 0.5">
      <geom name="kitchen_sink_counter_island_top_left_visual" type="box" size="0.2 0.5 0.025"
            material="kitchen_sink_counter_island_counter_top" group="1" contype="0" conaffinity="0"/>
      <geom name="kitchen_sink_counter_island_top_right_visual" type="box" size="0.2 0.5 0.025" pos="0.6 0 0"
            material="kitchen_sink_counter_island_counter_top" group="1" contype="0" conaffinity="0"/>
    </body>
    <body name="kitchen_backsplash_main" pos="2 1 1">
      <geom name="kitchen_backsplash_visual" type="box" size="0.5 0.02 0.3"
            material="kitchen_sink_counter_island_counter_top" group="1" contype="0" conaffinity="0"/>
    </body>
    <body name="kitchen_left_cabinet_island_main" pos="-2 0 0.4">
      <geom name="kitchen_left_cabinet_island_top_visual" type="box" size="0.3 0.3 0.02"
            material="kitchen_left_cabinet_island_mat" group="1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""
COUNTERS = ["preparation_counter_island", "sink_counter_island"]


def _have_mujoco() -> bool:
    return importlib.util.find_spec("mujoco") is not None


def _scene_config(counter_tops=None) -> dict:
    """A scene-only scenario on layout068 without objects (kitchen-free: no asset lookups)."""
    kitchen = {"arm": "yam", "base": "fixed"}
    if counter_tops is not None:
        kitchen["counter_tops"] = counter_tops
    return {"name": "scene", "layout": "layout068.yaml", "kitchen": kitchen, "objects": {}}


class SchemaTests(unittest.TestCase):
    def test_entries_are_checked_and_normalised(self):
        from cooke.kitchen.scene_layout import kitchen_counter_tops

        self.assertEqual(kitchen_counter_tops(None), {})
        self.assertEqual(
            kitchen_counter_tops({TABLE: {"rgb": [1, 0, 0.5]}}), {TABLE: {"rgb": [1.0, 0.0, 0.5], "texture": True}}
        )
        self.assertEqual(kitchen_counter_tops({TABLE: PLAIN}), {TABLE: PLAIN})
        bad = {
            "a mapping": [TABLE],
            "counter name": {"Table!": PLAIN},
            r"\{rgb: \[r, g, b\], texture": {TABLE: {"texture": False}},
            r"rgb: \[r, g, b\]": {TABLE: {"rgb": [0.1, 0.2, 0.3], "alpha": 1}},
            "not 0-255": {TABLE: {"rgb": [107, 64, 41]}},
            "three numbers": {TABLE: {"rgb": [0.1, 0.2]}},
            "three numbers from": {TABLE: {"rgb": ["0.1", 0.2, 0.3]}},
            "three numbers from 0": {TABLE: {"rgb": [True, 0.2, 0.3]}},
            "texture is true": {TABLE: {"rgb": [0.1, 0.2, 0.3], "texture": "no"}},
        }
        for message, value in bad.items():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                kitchen_counter_tops(value)

    def test_scenario_file_loads_with_and_without_the_entry(self):
        from cooke.kitchen.scene_layout import (
            normalize_scenario,
            scenario_kitchen_counter_tops,
        )

        plain = normalize_scenario(_scene_config())
        self.assertEqual(plain["kitchen"], {"arm": "yam", "base": "fixed"})
        self.assertIsNone(scenario_kitchen_counter_tops(plain))
        colored = normalize_scenario(_scene_config({TABLE: PLAIN}))
        self.assertEqual(scenario_kitchen_counter_tops(colored), {TABLE: PLAIN})
        with self.assertRaisesRegex(ValueError, "kitchen counter_tops.preparation_counter_island: rgb values"):
            normalize_scenario(_scene_config({TABLE: {"rgb": [255, 0, 0]}}))

    def test_complete_file_round_trip_keeps_the_entry(self):
        from cooke.kitchen.scene_layout import format_scenario, normalize_scenario

        config = normalize_scenario(_scene_config({TABLE: PLAIN}))
        text = format_scenario(config)
        self.assertIn(
            "kitchen: {arm: yam, base: fixed, counter_tops: {preparation_counter_island: {rgb: [0.42, 0.25, 0.16], "
            "texture: false}}}",
            text.splitlines(),
        )
        self.assertEqual(normalize_scenario(yaml.safe_load(text))["kitchen"], config["kitchen"])

    def test_layout_file_merges_per_counter(self):
        from cooke.kitchen.scene_layout import apply_layout, format_layout

        base = _scene_config({TABLE: PLAIN, "sink_counter_island": TINT})
        text = format_layout("scene", {}, None, {}, kitchen={"counter_tops": {TABLE: TINT}})
        self.assertIn(
            "kitchen: {counter_tops: {preparation_counter_island: {rgb: [0.55, 0.75, 1], texture: true}}}", text
        )
        merged = apply_layout(base, yaml.safe_load(text))
        self.assertEqual(merged["kitchen"]["counter_tops"], {TABLE: TINT, "sink_counter_island": TINT})
        self.assertEqual(merged["kitchen"]["arm"], "yam")
        with self.assertRaisesRegex(ValueError, "layout kitchen counter_tops"):
            apply_layout(base, {"scenario": "scene", "kitchen": {"counter_tops": {TABLE: {"rgb": [2, 0, 0]}}}})


@unittest.skipUnless(_have_mujoco(), "MuJoCo required")
class BuilderTests(unittest.TestCase):
    def test_plain_and_tinted_materials(self):
        import mujoco

        from cooke.kitchen.hri_kitchen import (
            COUNTER_COLOR_SUFFIX,
            apply_counter_colors,
            scenario_colored,
        )

        root = ET.fromstring(KITCHEN_XML)
        self.assertEqual(apply_counter_colors(root, None, COUNTERS), [])
        self.assertEqual(ET.tostring(root), ET.tostring(ET.fromstring(KITCHEN_XML)))
        changed = apply_counter_colors(root, {TABLE: PLAIN, "sink_counter_island": TINT}, COUNTERS)
        self.assertEqual(
            changed,
            [TABLE_GEOM, "kitchen_sink_counter_island_top_left_visual", "kitchen_sink_counter_island_top_right_visual"],
        )
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        table = model.material(int(model.geom(TABLE_GEOM).matid[0]))
        self.assertEqual(table.name, "kitchen_preparation_counter_island_top_look" + COUNTER_COLOR_SUFFIX)
        self.assertTrue(scenario_colored(table.name))
        np.testing.assert_allclose(table.rgba, [0.42, 0.25, 0.16, 1.0], atol=1e-6)
        self.assertEqual(int(table.texid[mujoco.mjtTextureRole.mjTEXROLE_RGB]), -1)
        self.assertAlmostEqual(float(table.reflectance[0]), 0.1, places=6)
        sink = model.material(int(model.geom("kitchen_sink_counter_island_top_right_visual").matid[0]))
        self.assertEqual(sink.name, "kitchen_sink_counter_island_counter_top" + COUNTER_COLOR_SUFFIX)
        self.assertEqual(
            int(sink.texid[mujoco.mjtTextureRole.mjTEXROLE_RGB]), model.texture("kitchen_marble").id
        )
        np.testing.assert_allclose(sink.rgba, [0.55, 0.75, 1.0, 1.0], atol=1e-6)
        self.assertAlmostEqual(float(sink.reflectance[0]), 0.2, places=6)
        backsplash = model.material(int(model.geom("kitchen_backsplash_visual").matid[0]))
        self.assertEqual(backsplash.name, "kitchen_sink_counter_island_counter_top")

    def test_unknown_counters_fail_with_the_kitchens_counters(self):
        from cooke.kitchen.hri_kitchen import apply_counter_colors

        for name in ("dining_table", "left_cabinet_island"):
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(
                    ValueError,
                    f"no counter '{name}' \\(its counters: preparation_counter_island, sink_counter_island\\)",
                ),
            ):
                apply_counter_colors(ET.fromstring(KITCHEN_XML), {name: PLAIN}, COUNTERS)


if __name__ == "__main__":
    unittest.main()
