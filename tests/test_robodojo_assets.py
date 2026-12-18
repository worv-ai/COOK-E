"""RoboDojo's object models converted to the kitchen's object layout (scripts/tools/convert_robodojo_assets.py):
``robodojo/<category>/<instance>`` objects and fixtures, and the ones adapted for COOK-E under assets/custom_objects
(``custom/bread/...``, ``custom/toaster/...``). The build tests skip until the models are converted."""

import contextlib
import importlib.util
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONVERTED = ROOT / "assets/robodojo_objects"
CUSTOM = ROOT / "assets/custom_objects"
RACK, TOASTER, LAPTOP = "custom/bread_shelf/bread_shelf_0", "custom/toaster/toaster_0", "robodojo/laptop/laptop_0"
HAVE_MUJOCO = importlib.util.find_spec("mujoco") is not None


def _converted(*ids):
    def found(i):
        rest = Path(*i.split("/")[1:])
        if i.startswith("custom/"):
            return (CUSTOM / rest / "model.xml").is_file()
        return any((CONVERTED / group / rest / "model.xml").is_file() for group in ("objects", "fixtures"))

    return all(found(i) for i in ids)


class ConverterHelperTests(unittest.TestCase):
    """The mesh helpers, on a unit cube given as a triangle soup."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "scripts/tools"))
        import convert_robodojo_assets

        cls.conv = convert_robodojo_assets
        corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
        faces = np.array(
            [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6],
             [0, 6, 4], [1, 5, 7], [1, 7, 3]]
        )  # fmt: skip
        cls.soup = corners[faces].reshape(-1, 3)

    def test_weld_merges_the_soup(self):
        verts, tris = self.conv.weld(self.soup)
        self.assertEqual(len(verts), 8)
        self.assertEqual(tris.shape, (12, 3))
        np.testing.assert_allclose(verts[tris].reshape(-1, 3), self.soup)

    def test_obj_round_trip_keeps_only_used_vertices_and_uvs(self):
        verts, tris = self.conv.weld(self.soup)
        uvs = np.tile([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], (2, 1, 1))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.obj"
            self.conv.write_obj(path, verts, tris[:2], uvs)
            lines = path.read_text().splitlines()
        self.assertEqual(sum(line.startswith("v ") for line in lines), 4)
        self.assertEqual(sum(line.startswith("vt ") for line in lines), 3)
        self.assertTrue(all("/" in line for line in lines if line.startswith("f ")))

    def test_ids_number_a_category_across_kinds(self):
        models = [
            dict(kind="Clutter", category="cup", index="00000"),
            dict(kind="Rigid", category="cup", index="00001"),
            dict(kind="Rigid", category="cup", index="00000"),
            dict(kind="Articulation", category="toaster", index="00000"),
            dict(kind="Garment", category="Top_Long", index="00000"),
        ]
        self.conv.assign_ids(models)
        ids = {(m["kind"], m["index"]): (m["group"], m["id"]) for m in models}
        self.assertEqual(ids[("Rigid", "00000")], ("objects", "robodojo/cup/cup_0"))
        self.assertEqual(ids[("Rigid", "00001")], ("objects", "robodojo/cup/cup_1"))
        self.assertEqual(ids[("Clutter", "00000")], ("objects", "robodojo/cup/cup_2"))
        self.assertEqual(ids[("Articulation", "00000")], ("fixtures", "robodojo/toaster/toaster_0"))
        self.assertEqual(ids[("Garment", "00000")][0], "skipped")


@unittest.skipUnless(HAVE_MUJOCO, "MuJoCo required")
class LibraryRegistrationTests(unittest.TestCase):
    def test_ids_resolve_to_the_converted_folders(self):
        from cooke.kitchen.objaverse_objects import OBJECT_LIBRARIES, asset_category, object_library
        from cooke.kitchen.robocasa_fixtures import (
            default_mount,
            default_name,
            fixture_category,
            fixture_model_path,
        )

        self.assertEqual(OBJECT_LIBRARIES["robodojo"], CONVERTED.resolve() / "objects")
        self.assertEqual(object_library(RACK), ("custom", "bread_shelf/bread_shelf_0"))
        self.assertEqual(asset_category(RACK), "bread_shelf")
        self.assertEqual(fixture_category(TOASTER), "toaster")
        self.assertEqual(default_name(fixture_category(TOASTER)), "toaster")
        self.assertEqual(default_mount(TOASTER), "counter")
        for bad in ("custom/toaster", "custom/toaster/toaster_0/extra"):
            with self.assertRaises(ValueError):
                fixture_model_path(bad)
        with self.assertRaisesRegex(FileNotFoundError, "custom_objects"):
            fixture_model_path("custom/toaster/toaster_999")


@unittest.skipUnless(HAVE_MUJOCO and _converted(RACK, TOASTER, LAPTOP), "RoboDojo models not converted")
class ConvertedModelTests(unittest.TestCase):
    def test_object_builds_at_robodojo_size(self):
        from cooke.kitchen.objaverse_objects import prepare_objaverse_object

        with contextlib.redirect_stdout(io.StringIO()):
            source, low, high = prepare_objaverse_object(RACK, mass=0.35, prefix="t_")
        np.testing.assert_allclose(high - low, [0.158, 0.083, 0.076], atol=0.006)
        import mujoco

        model = mujoco.MjModel.from_xml_string(ET.tostring(source, encoding="unicode"))
        self.assertAlmostEqual(float(model.body_mass.sum()), 0.35, places=6)
        self.assertTrue(any(model.geom_contype[g] for g in range(model.ngeom)))

    def test_fixtures_build_with_their_joints(self):
        import mujoco

        from cooke.kitchen.robocasa_fixtures import prepare_fixture

        source, low, high = prepare_fixture(TOASTER, prefix="t_")
        model = mujoco.MjModel.from_xml_string(ET.tostring(source, encoding="unicode"))
        kinds = sorted(int(model.jnt_type[j]) for j in range(model.njnt))
        self.assertEqual(kinds.count(int(mujoco.mjtJoint.mjJNT_SLIDE)), 2)
        self.assertGreater(high[2] - low[2], 0.1)
        source, _, _ = prepare_fixture(RACK, prefix="r_")
        self.assertEqual(mujoco.MjModel.from_xml_string(ET.tostring(source, encoding="unicode")).njnt, 0)

    def test_laptop_starts_open_and_closes_at_zero(self):
        """RoboDojo's store-laptop check scores the lid near its upper limit (0): closed. The file's pose is the
        joint's recorded state (-110 deg), MuJoCo's ref."""
        import mujoco

        from cooke.kitchen.robocasa_fixtures import fixture_model_path

        model = mujoco.MjModel.from_xml_path(str(fixture_model_path(LAPTOP)))
        data = mujoco.MjData(model)
        self.assertAlmostEqual(float(model.qpos0[0]), np.radians(-110), places=3)
        lid = int(model.jnt_bodyid[0])

        def lid_top():
            mujoco.mj_forward(model, data)
            geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == lid and model.geom_group[g] == 1]
            return max(data.geom_xpos[g][2] + model.geom_rbound[g] for g in geoms)

        data.qpos[0] = model.qpos0[0]
        open_top = lid_top()
        data.qpos[0] = 0.0
        self.assertLess(lid_top(), open_top - 0.05)

    def test_catalogs_list_them(self):
        from cooke.kitchen.objaverse_objects import object_catalog
        from cooke.kitchen.robocasa_fixtures import fixture_catalog

        self.assertIn("bread_shelf_0", object_catalog(("custom",))["custom/bread_shelf"])
        fixtures = fixture_catalog()
        self.assertIn("toaster_0", fixtures["custom/toaster"])
        self.assertIn("microwaves", fixtures)


BREADS = [
    f"custom/bread/{b}_{lv}"
    for b in ("white", "brown")
    for lv in ("plain", "toast_light", "toast_medium", "toast_dark")
]


@unittest.skipUnless(HAVE_MUJOCO and _converted(TOASTER, *BREADS), "RoboDojo toaster / bread variants not made")
class ToastTests(unittest.TestCase):
    """A bread slice (scripts/tools/make_bread_variants.py) browns in a RoboDojo toaster held on (effects/toast.py)."""

    def build(self, asset):
        import mujoco

        from cooke.kitchen.fixture_functions import FixtureFunctions
        from cooke.kitchen.objaverse_objects import insert_objaverse_body, prepare_objaverse_object
        from cooke.kitchen.robocasa_fixtures import insert_fixture_body, prepare_fixture
        from cooke.kitchen.effects.toast import add_toast_materials

        scene = ET.fromstring('<mujoco><option gravity="0 0 0"/><worldbody/></mujoco>')
        source, low, high = prepare_fixture(TOASTER, prefix="prop_toaster_0_")
        insert_fixture_body(scene, source, "prop_toaster_0", (0, 0, -low[2]), category="toaster")
        with contextlib.redirect_stdout(io.StringIO()):
            bread, _, _ = prepare_objaverse_object(asset, mass=0.07, prefix="prop_bread_")
        for geom in bread.iter("geom"):
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
        body = insert_objaverse_body(
            scene, bread, "prop_bread", (0, 0, (high[2] - low[2]) / 2), (0.7071, 0.7071, 0, 0)
        )
        self.assertTrue(add_toast_materials(scene, body, asset))
        model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        return scene, model, data, FixtureFunctions.from_model(model, data)

    def test_variants_list_their_levels(self):
        from cooke.kitchen.effects.toast import toast_levels

        for asset in BREADS:
            levels, level = toast_levels(asset)
            self.assertEqual(levels[level], asset)
        self.assertIsNone(toast_levels("custom/bread/bread_0"))

    def test_slice_browns_while_the_lever_is_down_and_replays(self):
        import mujoco

        from cooke.kitchen.fixture_functions import apply_fixture_visuals
        from cooke.kitchen.effects.toast import LEVEL_SECONDS

        scene, model, data, ff = self.build("custom/bread/white_plain")
        toaster = next(f for f in ff.fixtures if f.category == "toaster")
        geom = ff.toast.breads[0]["geoms"][0]
        name = lambda m: m.material(m.geom_matid[geom]).name  # noqa: E731
        ff.step(1.0)
        self.assertEqual((toaster.toasting, ff.toast.levels), (False, [0]))
        for k in range(1, len(LEVEL_SECONDS) + 1):
            data.qpos[toaster.adr] = toaster.hi
            for _ in range(int((toaster.TOAST_SECONDS + toaster.POP_SECONDS + 0.2) / 0.01)):
                ff.step(0.01)
            self.assertFalse(toaster.toasting)
            self.assertEqual(ff.toast.levels, [k])
            self.assertEqual(name(model), f"prop_bread_toast{k}")
        replay = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
        apply_fixture_visuals(replay, ff.record(), ff.visual_metadata())
        self.assertEqual(name(replay), "prop_bread_toast3")
        data.qpos[toaster.adr] = toaster.lo
        ff.step(5.0)
        self.assertEqual(ff.toast.levels, [3])
        ff.reset()
        self.assertEqual((ff.toast.levels, name(model)), ([0], "prop_bread_toast0"))


WIDE_RACKS = [f"robodojo/bread_shelf/wide_{p}mm" for p in (30, 35, 40)]


FOOD_PROPS = (
    [f"pickle/{i}" for i in ("chip", "chips_3", "stacker", "stackers_2")]
    + [f"{c}/{i}" for c in ("mustard", "mayonnaise") for i in ("diner", "squeeze")]
    + [f"sauce_bowl/shallow_{d}cm" for d in (10, 12, 14, 16)]
)


@unittest.skipUnless(
    HAVE_MUJOCO and all((CUSTOM / p / "model.xml").is_file() for p in FOOD_PROPS),
    "run scripts/tools/make_sandwich_condiments.py and make_sauce_bowls.py",
)
class SandwichCondimentTests(unittest.TestCase):
    """Pickle slices and condiment bottles (scripts/tools/make_sandwich_condiments.py) rest still where they are put."""

    def test_props_settle(self):
        import mujoco

        from cooke.kitchen.objaverse_objects import insert_objaverse_body, prepare_objaverse_object

        for prop in FOOD_PROPS:
            scene = ET.fromstring('<mujoco><asset/><worldbody><geom type="plane" size="1 1 0.1"/></worldbody></mujoco>')
            with contextlib.redirect_stdout(io.StringIO()):
                source, low, high = prepare_objaverse_object(f"custom/{prop}", mass=0.1, prefix="p_")
            insert_objaverse_body(scene, source, "prop", (0.0, 0.0, -low[2] + 0.005))
            model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
            data = mujoco.MjData(model)
            for _ in range(1000):
                mujoco.mj_step(model, data)
            with self.subTest(prop=prop):
                self.assertGreater(data.xmat[1][8], 0.999)
                self.assertLess(np.linalg.norm(data.xpos[1][:2]), 0.002)
                self.assertAlmostEqual(data.xpos[1][2], -low[2], delta=0.004)
                if (
                    "pickle" not in prop and "sauce_bowl" not in prop
                ):
                    self.assertGreater(high[2] - low[2], 0.15)


def _scene():
    return ET.fromstring(
        '<mujoco><option timestep="0.002"/><asset/><worldbody><geom type="plane" size="1 1 0.1"/></worldbody></mujoco>'
    )


SPREAD_PROPS = ["sauce_bowl/shallow_10cm", "spread_jar/strawberry_jam", "spoon/teaspoon"]


@unittest.skipUnless(
    HAVE_MUJOCO and all((CUSTOM / p / "model.xml").is_file() for p in SPREAD_PROPS) and _converted(BREADS[0]),
    "run scripts/tools/make_spread_props.py and make_sauce_bowls.py",
)
class SpreadTests(unittest.TestCase):
    """A teaspoon dipped in a peanut-butter bowl loads; moved over a bread slice it leaves dabs; a row replays."""

    def test_scoop_spread_and_replay(self):
        import mujoco

        from cooke.kitchen.fixture_functions import FixtureFunctions, apply_fixture_visuals
        from cooke.kitchen.objaverse_objects import insert_objaverse_body, prepare_objaverse_object
        from cooke.kitchen.effects.spread import add_spread

        scene = _scene()

        def add(name, asset, pos, spec=None, free=True):
            spec = dict(spec or {}, scale=(spec or {}).get("scale", 1.0))
            with contextlib.redirect_stdout(io.StringIO()):
                src, lo, _ = prepare_objaverse_object(asset, mass=0.1, scale=spec["scale"], prefix=f"{name}_")
            body = insert_objaverse_body(scene, src, name, (pos[0], pos[1], -lo[2] + 0.001), free=free)
            add_spread(scene, body, spec, asset)

        add("bowl", "custom/sauce_bowl/shallow_10cm", (0, 0), {"spread": {"kind": "peanut_butter", "fill": 0.7}}, False)
        add("jar", "custom/spread_jar/strawberry_jam", (0.0, 0.12), free=False)
        add("bread", "custom/bread/white_plain", (0.15, 0.0))
        add("spoon", "custom/spoon/teaspoon", (-0.1, -0.12))
        xml = ET.tostring(scene, encoding="unicode")
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        ff = FixtureFunctions.from_model(model, data)
        effect = ff.spread
        self.assertEqual([c["name"] for c in effect.containers], ["bowl", "jar"])
        site, body = model.site("spoon_spread_tip").id, model.body("spoon").id
        q = model.jnt_qposadr[model.body_jntadr[body]]

        def tip_at(point, steps):
            for _ in range(steps):
                data.qpos[q : q + 7] = [*(np.asarray(point) - model.site_pos[site]), 1, 0, 0, 0]
                data.qvel[:] = 0
                mujoco.mj_step(model, data)
                ff.step(0.002)

        floor = data.xpos[model.body("bowl").id] + [0, 0, effect.containers[0]["interior"][0] + 0.004]
        tip_at(floor, 400)
        spoon = effect.tools[0]
        self.assertGreater(spoon["load"], 0.9)
        self.assertLess(effect.containers[0]["level"], 0.7)
        top = data.xpos[model.body("bread").id][2] + effect.breads[0]["half"][2] + 0.003
        for k in range(30):
            tip_at([0.12 + 0.002 * k, 0.0, top], 5)
        self.assertGreaterEqual(effect.breads[0]["used"], 4)
        self.assertLess(spoon["load"], 1.0)
        dab = model.geom("bread_spread_dab0").id
        self.assertEqual(model.geom_rgba[dab, 3], 1.0)
        mujoco.mj_forward(model, data)
        self.assertGreater(data.geom_xpos[dab, 2], data.xpos[model.body("bread").id][2] + 0.004)
        replay = mujoco.MjModel.from_xml_string(xml)
        apply_fixture_visuals(replay, ff.record(), ff.visual_metadata(), {})
        np.testing.assert_allclose(replay.geom_pos[dab], model.geom_pos[dab])
        self.assertEqual(replay.geom_rgba[dab, 3], 1.0)


TOASTERS = ("toaster_3_wide_30mm_easy", "toaster_4slot_30mm_dualcontrol")


@unittest.skipUnless(HAVE_MUJOCO and _converted(*(f"custom/toaster/{n}" for n in TOASTERS)), "the task toasters needed")
class ToasterCycleTests(unittest.TestCase):
    """The task toasters (custom/toaster/..., scripts/tools/toaster_slot_collision.py,
    fixture_functions._RoboDojoToaster): a slice stands in a slot showing ~3 cm, the lever pushed past 85 % latches and
    lowers it, it toasts, then pops up again."""

    def test_lever_scale_matches_travel(self):
        """The printed lever scale (make_toaster_slot_variants._add_lever_scales): each tick sits within 1 mm of the
        handle's middle height with the lever at that % of its travel, and clear of the handle's side."""
        import mujoco

        for name in TOASTERS:
            path = CUSTOM / "toaster" / name / "model.xml"
            if not path.is_file():
                continue
            model = mujoco.MjModel.from_xml_path(str(path))
            data = mujoco.MjData(model)
            levers = [b for b in ("link_0", "link_0b") if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) >= 0]
            for lever_name in levers:
                lever = model.body(lever_name).id
                jid = model.body_jntadr[lever]
                lo, hi = model.jnt_range[jid]
                for pct in (0, 25, 50, 75, 100):
                    with self.subTest(name=name, lever=lever_name, pct=pct):
                        data.qpos[model.jnt_qposadr[jid]] = lo + pct / 100 * (hi - lo)
                        mujoco.mj_forward(model, data)
                        pts = []
                        for g in range(model.ngeom):
                            if model.geom_bodyid[g] == lever and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                                m = model.geom_dataid[g]
                                v = model.mesh_vert[
                                    model.mesh_vertadr[m] : model.mesh_vertadr[m] + model.mesh_vertnum[m]
                                ]
                                pts.append(v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
                        pts = np.concatenate(pts)
                        outward = np.sign(pts[:, 0].mean() - data.xpos[model.body("base").id][0])
                        handle = pts[outward * pts[:, 0] >= (outward * pts[:, 0]).max() - 0.02]
                        tick = model.geom(f"scale_{lever_name}_{pct}").id
                        middle = (handle[:, 2].min() + handle[:, 2].max()) / 2
                        self.assertLess(abs(data.geom_xpos[tick][2] - middle), 0.001)
                        tick_y = data.geom_xpos[tick][1] - np.sign(data.geom_xpos[tick][1]) * model.geom_size[tick][1]
                        self.assertGreater(abs(tick_y), np.abs(handle[:, 1]).max())


if __name__ == "__main__":
    unittest.main()
