"""RoboCasa fixtures added to a scenario layout (``kind: fixture``, robocasa_fixtures.py) and the layout editor."""

import importlib.util
import math
from pathlib import Path
import threading
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/kitchens/base_scenes/sandwich.yaml"
SCENE = ROOT / "assets/fourier/gr1_robosuite/scene_gr1.xml"
PREFIX = "prop_"
MICROWAVE, TOASTER, STOVE, SINK = (
    "microwaves/Microwave011",
    "toasters/Toaster001",
    "stoves/Stove001",
    "sinks/Sink001",
)
FIXTURES = {
    "sink_0": {"kind": "fixture", "asset": SINK, "xy": [0.62, 0.6], "yaw": -math.pi / 2},
    "microwave_0": {"kind": "fixture", "asset": MICROWAVE, "xy": [0.62, 1.35], "yaw": -math.pi / 2},
    "toaster_0": {"kind": "fixture", "asset": TOASTER, "xy": [0.62, 1.85], "yaw": -math.pi / 2},
    "stove_0": {"kind": "fixture", "asset": STOVE, "xy": [-0.9, -1.3], "yaw": math.pi / 2, "mount": "floor"},
}


def _have_fixtures():
    if importlib.util.find_spec("mujoco") is None:
        return False
    from cooke.kitchen.robocasa_fixtures import DEFAULT_FIXTURE_ROOT

    return all((DEFAULT_FIXTURE_ROOT / asset / "model.xml").is_file() for asset in (MICROWAVE, TOASTER, STOVE, SINK))


def _layout_text(fixtures: dict) -> str:
    lines = ["scenario: sandwich", "objects:"]
    lines += [f"  {name}: {yaml.safe_dump(spec, default_flow_style=True).strip()}" for name, spec in fixtures.items()]
    return "\n".join(lines) + "\n"


@unittest.skipUnless(_have_fixtures(), "RoboCasa fixture assets required (bash scripts/tools/setup_kitchen.sh)")
class FixtureModelTests(unittest.TestCase):
    def test_catalog_and_paths(self):
        from cooke.kitchen.robocasa_fixtures import (
            default_mount,
            default_name,
            fixture_catalog,
            fixture_model_path,
        )

        catalog = fixture_catalog()
        for category in ("microwaves", "toasters", "stoves", "sinks", "fridges", "coffee_machines"):
            self.assertIn(category, catalog)
        self.assertIn("Microwave011", catalog["microwaves"])
        if (fixture_model_path.__defaults__[0] / "blenders/Blender001/Blender001_Lid/model.xml").is_file():
            self.assertIn("Blender001/Blender001_Lid", catalog["blenders"])
        self.assertTrue(fixture_model_path(MICROWAVE).is_file())
        for bad in ("microwaves", "microwaves/../stoves/Stove001", "microwaves/NoSuchMicrowave"):
            with self.assertRaises((ValueError, FileNotFoundError)):
                fixture_model_path(bad)
        self.assertEqual(default_mount(STOVE), "floor")
        self.assertEqual(default_mount(MICROWAVE), "counter")
        self.assertEqual(default_mount(SINK), "counter")
        self.assertEqual(default_name("microwaves"), "microwave")
        self.assertEqual(default_name("accessories"), "accessory")

    def test_prepared_fixture_is_fixed_articulated_and_namespaced(self):
        import mujoco

        from cooke.kitchen.robocasa_fixtures import (
            find_fixtures,
            fixture_origin,
            insert_fixture_body,
            prepare_fixture,
        )

        source, low, high = prepare_fixture(MICROWAVE, prefix=PREFIX + "microwave_0_")
        self.assertTrue(np.all(high - low > 0.2))
        scene = ET.fromstring(
            '<mujoco><compiler angle="radian" autolimits="true"/><option timestep="0.002"/><default/><asset/>'
            "<worldbody/></mujoco>"
        )
        origin = fixture_origin([0.3, 0.2], 0.5, low, high, 0.0)
        body = insert_fixture_body(scene, source, PREFIX + "microwave_0", origin, [1, 0, 0, 0], "microwaves")
        self.assertIsNone(body.find("freejoint"))
        model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
        root = model.body(PREFIX + "microwave_0").id
        self.assertEqual(model.body_jntnum[root], 0)
        self.assertEqual(model.body_weldid[root], 0)
        self.assertEqual(model.nu, 0)
        door = model.joint(PREFIX + "microwave_0_microjoint")
        self.assertEqual(int(door.type[0]), int(mujoco.mjtJoint.mjJNT_HINGE))
        self.assertTrue(np.allclose(door.range, [-math.pi / 2, 0.0]))
        self.assertEqual(find_fixtures(model), {"microwave_0": ("microwaves", root)})
        for kind, count in ((mujoco.mjtObj.mjOBJ_MESH, model.nmesh), (mujoco.mjtObj.mjOBJ_MATERIAL, model.nmat)):
            for i in range(count):
                self.assertTrue(mujoco.mj_id2name(model, kind, i).startswith(PREFIX + "microwave_0_"))
        for i in range(model.njnt):
            self.assertTrue(model.joint(i).name.startswith(PREFIX + "microwave_0_"))
        region = model.geom(PREFIX + "microwave_0_reg_int").id
        self.assertEqual((model.geom_contype[region], model.geom_conaffinity[region]), (0, 0))
        self.assertGreater(model.geom_group[region], 2)
        for g in range(model.ngeom):
            if model.geom_contype[g] or model.geom_conaffinity[g]:
                self.assertEqual(model.geom_group[g], 3)

    def test_layout_entries_are_validated(self):
        from cooke.kitchen.scene_layout import (
            apply_layout,
            format_layout,
            normalize_scenario,
        )

        config = normalize_scenario(yaml.safe_load(CONFIG.read_text()))
        merged = apply_layout(config, {"objects": FIXTURES})
        self.assertEqual(merged["objects"]["microwave_0"]["scale"], 1.0)
        self.assertEqual(merged["objects"]["stove_0"]["mount"], "floor")
        text = format_layout("sandwich", {"stove_0": merged["objects"]["stove_0"]}, None, {})
        read = yaml.safe_load(text)["objects"]["stove_0"]
        self.assertEqual(set(read), set(merged["objects"]["stove_0"]))
        self.assertAlmostEqual(read["yaw"], math.pi / 2, places=4)
        self.assertEqual((read["asset"], read["mount"], read["scale"]), (STOVE, "floor", 1))
        entry = {"kind": "fixture", "asset": MICROWAVE, "xy": [0.6, 1.0]}
        for bad in (
            {**entry, "asset": "microwaves/NoSuchMicrowave"},
            {**entry, "scale": 0},
            {**entry, "mount": "wall"},
            {**entry, "mass": 1.0},
            {**entry, "xy": [0.6]},
        ):
            with self.assertRaises(ValueError):
                apply_layout(config, {"objects": {"microwave_0": bad}})
        with self.assertRaises(ValueError):
            normalize_scenario({**config, "objects": {**config["objects"], "m": {**entry, "asset": "x/y"}}})


class _Episodes:
    recording = preparing = False

    def __init__(self):
        self.metadata, self.adopted = {}, []

    def adopt_start(self, joints):
        self.adopted.append(list(joints))


class _Controller:
    def __init__(self, model, data):
        self.mj_model, self.mj_data, self.episodes, self._stop_event = model, data, _Episodes(), threading.Event()


if __name__ == "__main__":
    unittest.main()
