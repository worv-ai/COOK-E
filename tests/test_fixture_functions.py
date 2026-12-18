"""RoboCasa fixture behaviours (kitchen/fixture_functions.py) on small scenes built from the fixture model.xml files.

The scenes follow the scene builder's naming contract (fixture ``<name>`` -> fixed body ``prop_<name>``, elements
``prop_<name>_<original>``, site ``prop_<name>_fixture_<category>``) through a tiny local builder, so the
tests need only the vendored RoboCasa assets, not the kitchen setup. A free capsule ``hand_probe`` stands in for a
finger.
"""

from __future__ import annotations

import copy
import json
import os
import time
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "third_party/robocasa/robocasa/models/assets/fixtures"
HAVE_ASSETS = (FIXTURES / "microwaves/Microwave011/model.xml").is_file()

MICROWAVE = ("microwaves", "Microwave011", "microwave_0")
STOVE = ("stoves", "Stove001", "stove_0")
SINK = ("sinks", "Sink001", "sink_0")
TOASTER = ("toasters", "Toaster001", "toaster_0")
COFFEE = ("coffee_machines", "CoffeeMachine036", "coffee_machine_0")
KETTLE = ("electric_kettles", "ElectricKettle003", "electric_kettle_0")
LOCAL_BUILDER = os.environ.get("FIXTURE_TEST_LOCAL_BUILDER") == "1"


def _contract_body(category, instance, name, pos, assets, defaults, decorate_fn=None):
    """One fixture as a contract-named fixed body; its assets and default classes go to ``assets``/``defaults``."""
    folder = FIXTURES / category / instance
    tree = ET.parse(folder / "model.xml").getroot()
    prefix = f"prop_{name}_"
    for element in tree.find("asset") if tree.find("asset") is not None else []:
        element.set("name", prefix + element.get("name"))
        for key, value in list(element.attrib.items()):
            if key.startswith("file"):
                element.set(key, str(folder / value))
        if element.get("texture"):
            element.set("texture", prefix + element.get("texture"))
        assets.append(element)
    default = tree.find("default")
    if default is not None:
        default.set("class", prefix + "root")
        for nested in default.iter("default"):
            if nested is not default:
                nested.set("class", prefix + nested.get("class"))
        defaults.append(default)
    body = ET.Element("body", name=f"prop_{name}", pos=" ".join(map(str, pos)))
    if default is not None:
        body.set("childclass", prefix + "root")
    for child in list(tree.find("worldbody")):
        body.append(child)
    for element in body.iter():
        if element is body:
            continue
        if element.get("name"):
            element.set("name", prefix + element.get("name"))
        for key in ("mesh", "material", "class", "childclass"):
            if element.get(key):
                element.set(key, prefix + element.get(key))
    ET.SubElement(body, "site", name=f"prop_{name}_fixture_{category}", size="0.005", rgba="0 0 0 0")
    if decorate_fn is not None:
        decorate_fn(category, body, prefix)
    return body


def _scene_builder():
    """``(prepare_fixture, insert_fixture_body)`` from the scene builder when present, else None (local helper)."""
    if LOCAL_BUILDER:
        return None
    try:
        from cooke.kitchen.robocasa_fixtures import insert_fixture_body, prepare_fixture
    except ImportError:
        return None
    return prepare_fixture, insert_fixture_body


def build_scene(entries, decorate=True, probe=(0.0, -3.0, 1.0)):
    """MJCF string: fixtures ``(category, instance, name)`` 1.5 m apart along x, plus the ``hand_probe`` capsule."""
    from cooke.kitchen.fixture_functions import decorate as decorate_fn

    root = ET.Element("mujoco", model="fixture_test")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep="0.002")
    assets, defaults = ET.SubElement(root, "asset"), ET.SubElement(root, "default")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 4", dir="0 0 -1")
    builder = _scene_builder()
    for i, (category, instance, name) in enumerate(entries):
        origin, prefix = (1.5 * i, 0, 0.6), f"prop_{name}_"
        if builder is not None:
            prepare_fixture, insert_fixture_body = builder
            source, _, _ = prepare_fixture(f"{category}/{instance}", prefix=prefix)
            body = insert_fixture_body(root, source, f"prop_{name}", origin, category=category)
            if decorate:
                decorate_fn(category, body, prefix)
            continue
        world.append(
            _contract_body(category, instance, name, origin, assets, defaults, decorate_fn if decorate else None)
        )
    hand = ET.SubElement(world, "body", name="hand_probe", pos=" ".join(map(str, probe)), gravcomp="1")
    ET.SubElement(hand, "freejoint", name="hand_probe_free")
    ET.SubElement(hand, "geom", name="hand_probe_tip", type="capsule", size="0.008 0.02", rgba="1 0.8 0.6 1")
    return ET.tostring(root, encoding="unicode")


@unittest.skipUnless(HAVE_ASSETS, "vendored RoboCasa fixture assets required (third_party/robocasa)")
class FixtureFunctionsTests(unittest.TestCase):
    ENTRIES = (MICROWAVE, STOVE, SINK, TOASTER, COFFEE, KETTLE)
    _cache: dict = {}

    def setUp(self):
        import mujoco

        key = (self.ENTRIES, getattr(self, "DECORATE", True))
        if key not in self._cache:
            self._cache[key] = mujoco.MjModel.from_xml_string(build_scene(self.ENTRIES, decorate=key[1]))
        self.model = copy.deepcopy(self._cache[key])
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        from cooke.kitchen.fixture_functions import FixtureFunctions

        self.ff = FixtureFunctions.from_model(self.model, self.data, hand_bodies=("hand_probe",))
        self.assertIsNotNone(self.ff)

    def qpos(self, joint, value):
        import mujoco

        self.data.joint(joint).qpos[0] = value
        mujoco.mj_forward(self.model, self.data)

    def probe_at(self, point):
        import mujoco

        adr = self.model.joint("hand_probe_free").qposadr[0]
        self.data.qpos[adr : adr + 7] = [*point, 1, 0, 0, 0]
        mujoco.mj_forward(self.model, self.data)

    def probe_on_geom(self, geom):
        self.probe_at(self.data.geom(geom).xpos.copy())
        pair = {self.model.geom("hand_probe_tip").id, self.model.geom(geom).id}
        touching = [set(map(int, g)) == pair for g in self.data.contact.geom]
        self.assertTrue(any(touching), f"probe does not touch {geom}")

    def probe_away(self):
        self.probe_at((0.0, -3.0, 1.0))

    def tick(self, dt=0.02):
        self.data.time += dt
        self.ff.step(dt)

    def run_physics(self, seconds, tick=0.02):
        import mujoco

        substeps = round(tick / self.model.opt.timestep)
        for _ in range(round(seconds / tick)):
            for _ in range(substeps):
                mujoco.mj_step(self.model, self.data)
            self.ff.step(tick)

    def test_discovers_every_fixture_by_its_site(self):
        states = self.ff.states()
        self.assertEqual(
            {n: s["category"] for n, s in states.items()},
            {
                "microwave_0": "microwaves",
                "stove_0": "stoves",
                "sink_0": "sinks",
                "toaster_0": "toasters",
                "coffee_machine_0": "coffee_machines",
                "electric_kettle_0": "electric_kettles",
            },
        )
        self.assertFalse(states["microwave_0"]["on"])
        self.assertEqual(set(states["stove_0"]["burners"].values()), {"off"})
        self.assertFalse(states["sink_0"]["water_on"])

    def test_no_fixture_sites_means_no_runtime(self):
        import mujoco

        from cooke.kitchen.fixture_functions import FixtureFunctions

        model = mujoco.MjModel.from_xml_string(
            "<mujoco><worldbody><geom size='1 1 0.1' type='plane'/></worldbody></mujoco>"
        )
        self.assertIsNone(FixtureFunctions.from_model(model, mujoco.MjData(model)))

    def test_microwave_start_stop_and_door(self):
        p = "prop_microwave_0_"
        glow = self.model.geom(p + "fx_glow").id
        self.probe_on_geom(p + "start_button")
        self.tick()
        self.assertTrue(self.ff.states()["microwave_0"]["on"])
        self.assertGreater(self.model.geom_rgba[glow, 3], 0)
        self.probe_away()
        self.tick()
        self.assertTrue(self.ff.states()["microwave_0"]["on"], "stays on after the finger leaves")
        self.qpos(p + "microjoint", -1.2)
        self.tick()
        self.assertFalse(self.ff.states()["microwave_0"]["on"])
        self.assertEqual(self.model.geom_rgba[glow, 3], 0)
        self.probe_on_geom(p + "start_button")
        self.tick()
        self.assertFalse(self.ff.states()["microwave_0"]["on"], "no start with the door open")
        self.qpos(p + "microjoint", 0.0)
        self.tick()
        self.assertTrue(self.ff.states()["microwave_0"]["on"])
        self.probe_on_geom(p + "stop_button")
        self.tick()
        self.assertFalse(self.ff.states()["microwave_0"]["on"])

    def test_stove_knob_lights_its_burner(self):
        p = "prop_stove_0_"
        flame = self.model.geom(p + "fx_flame_front_left").id
        other = self.model.geom(p + "fx_flame_rear_right").id
        site = self.model.site(p + "burner_on_front_left").id
        self.assertEqual(self.model.site_rgba[site, 3], 0, "the flat RoboCasa site is hidden when a flame geom exists")
        self.assertEqual(self.model.geom_rgba[flame, 3], 0)
        self.qpos(p + "knob_front_left_joint", 1.0)
        self.tick()
        self.assertEqual(self.ff.states()["stove_0"]["burners"]["front_left"], "low")
        low = self.model.geom_rgba[flame].copy()
        self.assertGreater(low[3], 0)
        self.assertEqual(self.model.geom_rgba[other, 3], 0)
        self.qpos(p + "knob_front_left_joint", 2.0)
        self.tick()
        self.assertEqual(self.ff.states()["stove_0"]["burners"]["front_left"], "high")
        self.assertFalse(np.array_equal(self.model.geom_rgba[flame], low))
        self.qpos(p + "knob_front_left_joint", 0.1)
        self.tick()
        self.assertEqual(self.ff.states()["stove_0"]["burners"]["front_left"], "off")
        self.assertEqual(self.model.geom_rgba[flame, 3], 0)

    def test_sink_handle_turns_water_on(self):
        p = "prop_sink_0_"
        water = self.model.geom(p + "fx_water").id
        self.qpos(p + "handle_joint", 0.45)
        self.tick()
        state = self.ff.states()["sink_0"]
        self.assertTrue(state["water_on"])
        self.assertEqual(state["water_pressure"], "high")
        self.assertGreater(self.model.geom_rgba[water, 3], 0)
        self.qpos(p + "handle_joint", 0.2)
        self.tick()
        self.assertFalse(self.ff.states()["sink_0"]["water_on"])
        self.assertEqual(self.model.geom_rgba[water, 3], 0)

    def test_toaster_lever_toasts_then_pops(self):
        from cooke.kitchen import fixture_functions

        p = "prop_toaster_0_"
        glows = [self.model.geom(p + "fx_glow_slotL").id, self.model.geom(p + "fx_glow_slotR").id]
        with mock.patch.object(fixture_functions, "TOAST_SECONDS", (0.5, 2.0)):
            self.qpos(p + "knob_doneness_joint", 0.0)
            self.qpos(p + "lever_joint", 0.047)
            self.tick()
            pair = self.ff.states()["toaster_0"]["slot_pair_0"]
            self.assertTrue(pair["toasting"])
            self.assertAlmostEqual(pair["toast_total_seconds"], 0.5)
            self.assertTrue(all(self.model.geom_rgba[g, 3] > 0 for g in glows))
            self.run_physics(0.3)
            pair = self.ff.states()["toaster_0"]["slot_pair_0"]
            self.assertTrue(pair["toasting"])
            self.assertGreaterEqual(pair["lever"], 0.9, "the lever is latched down while toasting")
            self.run_physics(0.3)
            pair = self.ff.states()["toaster_0"]["slot_pair_0"]
            self.assertFalse(pair["toasting"])
            self.assertEqual(pair["pops"], 1)
            self.assertTrue(all(self.model.geom_rgba[g, 3] == 0 for g in glows))
            self.run_physics(1.0)
            self.assertLessEqual(self.ff.states()["toaster_0"]["slot_pair_0"]["lever"], 0.7, "the spring pops it up")

    def test_coffee_button_pours_for_a_while(self):
        from cooke.kitchen import fixture_functions

        p = "prop_coffee_machine_0_"
        stream = self.model.geom(p + "fx_coffee_liquid").id
        with mock.patch.object(fixture_functions, "COFFEE_POUR_SECONDS", 1.0):
            self.probe_on_geom(p + "start_button_1")
            self.tick()
            self.assertTrue(self.ff.states()["coffee_machine_0"]["on"])
            self.assertGreater(self.model.geom_rgba[stream, 3], 0)
            self.probe_away()
            for _ in range(60):
                self.tick()
            self.assertFalse(self.ff.states()["coffee_machine_0"]["on"])
            self.assertEqual(self.model.geom_rgba[stream, 3], 0)

    def test_kettle_switch_holds_then_releases(self):
        from cooke.kitchen import fixture_functions

        p = "prop_electric_kettle_0_"
        with mock.patch.object(fixture_functions, "KETTLE_BOIL_SECONDS", 0.5):
            self.qpos(p + "switch_joint", 0.012)
            self.tick()
            self.assertTrue(self.ff.states()["electric_kettle_0"]["on"])
            self.run_physics(0.3)
            self.assertGreaterEqual(self.ff.states()["electric_kettle_0"]["switch"], 0.95)
            self.run_physics(0.5)
            self.assertFalse(self.ff.states()["electric_kettle_0"]["on"])

    def test_record_and_replay_visuals(self):
        import mujoco

        from cooke.runtime.episode_visuals import (
            apply_recorded_visuals,
            dynamic_geom_names,
        )

        p = "prop_stove_0_"
        self.qpos(p + "knob_front_left_joint", 2.0)
        self.qpos("prop_sink_0_handle_joint", 0.3)
        self.tick()
        meta = self.ff.visual_metadata()
        row = self.ff.record()
        self.assertEqual(row.dtype, np.float32)
        self.assertEqual(len(row), len(meta["indicators"]) + len(meta["state_keys"]))
        render = mujoco.MjModel.from_xml_string(build_scene(self.ENTRIES))
        flame = render.geom(p + "fx_flame_front_left").id
        self.assertEqual(render.geom_rgba[flame, 3], 0)
        manifest = {"configuration": {"fixture_visual": json.loads(json.dumps(meta))}}
        self.assertIn(p + "fx_flame_front_left", dynamic_geom_names(manifest))
        apply_recorded_visuals(render, mujoco.MjData(render), {"fixtures": row}, manifest, {})
        np.testing.assert_allclose(render.geom_rgba[flame], self.model.geom_rgba[flame])
        water = render.geom("prop_sink_0_fx_water").id
        self.assertEqual(render.geom_rgba[water, 3], 0)

    def test_reset_clears_latched_state(self):
        self.probe_on_geom("prop_microwave_0_start_button")
        self.tick()
        self.assertTrue(self.ff.states()["microwave_0"]["on"])
        self.ff.reset()
        self.assertFalse(self.ff.states()["microwave_0"]["on"])
        self.assertEqual(self.model.geom_rgba[self.model.geom("prop_microwave_0_fx_glow").id, 3], 0)

    def test_step_is_cheap_with_six_fixtures(self):
        self.probe_on_geom("prop_microwave_0_start_button")
        self.qpos("prop_stove_0_knob_front_left_joint", 1.0)
        self.ff.step(0.02)
        runs = []
        for _ in range(5):
            start = time.perf_counter()
            for _ in range(500):
                self.ff.step(0.02)
            runs.append((time.perf_counter() - start) / 500)
        per_step = sorted(runs)[len(runs) // 2]
        print(f"\nFixtureFunctions.step with {len(self.ff.fixtures)} fixtures: {per_step * 1e3:.3f} ms")
        self.assertLess(per_step, 0.2e-3)


@unittest.skipUnless(HAVE_ASSETS, "vendored RoboCasa fixture assets required (third_party/robocasa)")
class UndecoratedFallbackTests(FixtureFunctionsTests):
    """Without decorate() the effects fall back to RoboCasa's site alpha (MuJoCo cameras only)."""

    ENTRIES = (STOVE, SINK)
    DECORATE = False

    def test_stove_site_alpha_fallback(self):
        p = "prop_stove_0_"
        site = self.model.site(p + "burner_on_front_left").id
        self.assertEqual(self.model.site_rgba[site, 3], 0)
        self.qpos(p + "knob_front_left_joint", 1.0)
        self.tick()
        self.assertEqual(self.model.site_rgba[site, 3], 0.5)
        self.qpos(p + "knob_front_left_joint", 0.0)
        self.tick()
        self.assertEqual(self.model.site_rgba[site, 3], 0)

    def test_sink_site_fallback_scales_radius(self):
        p = "prop_sink_0_"
        site = self.model.site(p + "water").id
        radius = float(self.model.site_size[site, 0])
        self.qpos(p + "handle_joint", 0.45)
        self.tick()
        self.assertEqual(self.model.site_rgba[site, 3], 0.5)
        self.assertAlmostEqual(float(self.model.site_size[site, 0]), radius)

    test_discovers_every_fixture_by_its_site = None
    test_microwave_start_stop_and_door = None
    test_stove_knob_lights_its_burner = None
    test_sink_handle_turns_water_on = None
    test_toaster_lever_toasts_then_pops = None
    test_coffee_button_pours_for_a_while = None
    test_kettle_switch_holds_then_releases = None
    test_record_and_replay_visuals = None
    test_reset_clears_latched_state = None
    test_step_is_cheap_with_six_fixtures = None


@unittest.skipUnless(HAVE_ASSETS, "vendored RoboCasa fixture assets required (third_party/robocasa)")
class DecorateTests(unittest.TestCase):
    def test_decorate_is_idempotent_and_follows_the_naming(self):
        from cooke.kitchen.fixture_functions import decorate

        assets, defaults = [], []
        body = _contract_body(*STOVE, (0, 0, 0), assets, defaults)
        first = decorate("stoves", body, "prop_stove_0_")
        self.assertEqual(len(first), 4)
        self.assertTrue(all(n.startswith("prop_stove_0_fx_flame_") for n in first))
        self.assertEqual(decorate("stoves", body, "prop_stove_0_"), [])
        raw = ET.parse(FIXTURES / "sinks/Sink001/model.xml").getroot().find("worldbody")[0]
        self.assertEqual(decorate("sinks", raw, "prop_sink_0_"), ["fx_water"])
        self.assertEqual(decorate("hoods", raw, "prop_hood_0_"), [])


if __name__ == "__main__":
    unittest.main()
