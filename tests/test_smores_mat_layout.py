"""Ingredient-mat layout (task.scene_layout: ingredient_mats).

The layout is the byte-exact layout config of the validated offline candidate (ingredient-mats), pinned by
SHA-256. The production scene must follow it: grill rim heater + round cracker, one mat per side with 3 crackers and
3 chocolates, the moved Human skewer board with 3 rods, 3 plating lanes, N = 3 with the no-top-cracker recipe.
The default dish layout stays selectable and unchanged.
"""
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


from scripts.run.smores import common_horizon, launch
from scripts.run.smores.native import task_goal
from cooke.runtime.run_spec import ROOT
from cooke.tasks.smores import mat_layout as ml
from cooke.tasks.smores.scene import load_scene_config

EXP = ROOT / "configs/tasks/smores"
SCENE = ROOT / "configs/tasks/smores/scene.yaml"
TASK_DIR = ROOT / "configs/tasks/smores/engine"


def resolved(**overrides):
    return load_scene_config(SCENE, "flat", overrides or None)["resolved"]


class Layout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.L = ml.load("ingredient_mats")
        cls.cfg = load_scene_config(SCENE, "flat", dict(mat_layout="ingredient_mats"))
        cls.r = cls.cfg["resolved"]

    def test_pinned_candidate(self):
        self.assertEqual(self.L["candidate_id"], "ingredient-mats")
        self.assertEqual(self.L["assembly"]["smores_total"], 3)
        self.assertIs(self.L["assembly"]["top_cracker"], False)
        self.assertEqual((self.cfg["heater_overlay"], self.cfg["cracker_variant"]), ("grill_rim", "round"))
        self.assertEqual(self.r["mat_layout"]["id"], "ingredient_mats")

    def test_counts(self):
        counts = self.r["counts"]
        self.assertEqual((counts["target"], counts["supply_per_side"], counts["rack_slots"]), (3, 3, 4))
        self.assertEqual(self.r["ingredient_inventory_per_side"]["cracker"], 3)
        self.assertEqual(self.r["ingredient_inventory_per_side"]["chocolate"], 3)

    def test_foods_lie_on_their_mat_at_the_config_xy(self):
        prefix = self.r["prefix"]
        sources = {prefix + s["name"]: s for s in self.r["sources"]}
        self.assertEqual(sorted(sources), sorted(f["body"] for f in self.L["foods"]))
        self.assertEqual(self.r["food"]["cracker_size_xyz_m"], [0.047, 0.047, 0.006])
        for food in self.L["foods"]:
            s = sources[food["body"]]
            self.assertEqual((s["source_side"], s["kind"]), (food["side"], food["kind"]))
            self.assertEqual(s["source_container"], food["side"] + "_ingredient_mat")
            self.assertEqual(s["center_xyz_m"][:2], food["xy_m"])
            self.assertAlmostEqual(s["center_xyz_m"][2], 0.001 + s["size_xyz_m"][2] / 2, places=9)
            self.assertEqual(s["quat_wxyz"], [1.0, 0.0, 0.0, 0.0])

    def test_mats_follow_the_config_and_replace_the_dishes(self):
        self.assertEqual(self.r["ingredient_dishes"], [])
        mats = {m["source_side"]: m for m in self.r["ingredient_mats"]}
        for mat in self.L["mats"]:
            got = mats[mat["side"]]
            self.assertEqual(got["center_xyz_m"][:2], mat["center_xy_m"])
            self.assertEqual(got["size_xyz_m"][:2], mat["size_xy_m"])
            self.assertEqual(got["layout_body"], mat["body"])

    def test_skewer_boards_and_rods(self):
        hs = self.L["human_stock"]
        boards = {b["name"]: b for b in self.r["skewer_boards"]}
        self.assertEqual(boards["human_supply_board"]["center_xyz_m"][:2], hs["new_center_xy_m"])
        self.assertEqual(boards["robot_supply_board"]["center_xyz_m"][:2], self.L["robot_stock"]["board_center_xy_m"])
        human = [s["skewer_center_xyz_m"][:2] for s in self.r["sides"]["human"]["holder"]["slots"]]
        robot = [s["skewer_center_xyz_m"][:2] for s in self.r["sides"]["robot"]["holder"]["slots"]]
        for got, want in zip(human, [[0.405, -0.51], [0.405, -0.42], [0.405, -0.33]]):
            self.assertTrue(all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(got, want)), human)
        for got, want in zip(robot, [[0.704, 0.22], [0.704, 0.31], [0.704, 0.40]]):
            self.assertTrue(all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(got, want)), robot)
        table_x0 = self.L["table_xy_m"][0][0]
        for slot in self.r["sides"]["human"]["holder"]["slots"]:
            self.assertGreaterEqual(slot["handle_end_xyz_m"][0], table_x0)
            self.assertAlmostEqual(slot["grasp_xyz_m"][0], 0.24, places=6)

    def test_plating_lanes_and_put_down(self):
        asm = self.L["assembly"]
        lanes = [s["mount_xyz_m"][:2] for s in self.r["plating_slots"]]
        self.assertEqual(len(lanes), 3)
        for got, y in zip(lanes, asm["target_lanes_y_m"]):
            self.assertAlmostEqual(got[0], asm["board_center_xy_m"][0], places=6)
            self.assertAlmostEqual(got[1], y, places=6)
        tips = max(s["tip_xyz_m"][0] for s in self.r["sides"]["human"]["holder"]["slots"])
        human = self.r["putdown_zones"]["human"]
        marsh = self.r["marshmallow"]["size_m"][1] / 2
        self.assertGreater(min(human["lanes_x_m"]) - marsh - tips, 0.015)

    def test_default_dish_scene_unchanged(self):
        r = resolved()
        self.assertEqual(r["counts"]["target"], 4)
        self.assertEqual(len(r["ingredient_dishes"]), 6)
        self.assertNotIn("ingredient_mats", r)
        self.assertNotIn("mat_layout", r)

    def test_conflicting_overlay_rejected(self):
        with self.assertRaisesRegex(ValueError, "needs cracker_variant"):
            resolved(mat_layout="ingredient_mats", cracker_variant="square_v0")
        with self.assertRaisesRegex(ValueError, "unsupported mat_layout"):
            resolved(mat_layout="mat_v9")


class Experiment(unittest.TestCase):

    def test_own_qualified_horizon_variant(self):
        """The ingredient-mat variant's own horizon is qualified in this pipeline (2 x the median one-human reference time)."""
        with patch.dict(os.environ, {"HRC_PHYSICS": "fixed-0.5ms"}):
            spec = launch.experiment_spec(EXP / "solo.yaml")
            record = common_horizon.require_qualified(spec)
        horizon = spec["smores_horizon"]
        self.assertEqual((horizon["variant"], horizon["status"], horizon["provisional"]), ("ingredient_mats", "qualified", False))
        registry = json.loads((ROOT / "configs/tasks/smores/horizons.json").read_text())
        self.assertEqual(spec["sim_cap_s"], registry["simulation_s"])
        self.assertAlmostEqual(spec["sim_cap_s"], 2 * horizon["solo_s"], places=6)
        self.assertFalse(record["provisional"])
        self.assertEqual(spec["smores_recipe_options"], dict(top_cracker=False))


class Scene(unittest.TestCase):
    """The native ingredient-mat Solo scene: mats, N = 3, recipe, Robot-side ownership."""

    @classmethod
    def setUpClass(cls):
        try:
            cls._set_up_scene()
        except BaseException:
            if getattr(cls, "env", None) is not None:
                cls.env.stop()
            raise

    @classmethod
    def _set_up_scene(cls):
        from scripts.run.smores.native import setup

        cls.env = patch.dict(os.environ, COOKE_TASK="smores",
                             COOKE_TASK_DIR="configs/tasks/smores/engine")
        cls.env.start()
        cls.tmp = tempfile.TemporaryDirectory()
        try:
            cls.c = setup(Path(cls.tmp.name), launch.experiment_spec(EXP / "solo.yaml"), "solo")
        except (FileNotFoundError, OSError) as error:
            cls.tmp.cleanup()
            cls.env.stop()
            raise unittest.SkipTest(f"native scene assets unavailable: {error}")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        cls.env.stop()

    def test_native_scene(self):
        import mujoco

        c = self.c
        rt, m, d = c.runtime, c.model, c.data
        self.assertEqual(rt.N, 3)
        self.assertEqual(len(rt.sandwiches), 3)
        self.assertEqual(sum(1 for it in rt.items.values() if it["side"] == "human"), 3)
        self.assertNotIn("PlaceTopCracker", c.executor.tasks)
        ok, detail = rt.materials_feasible()
        self.assertTrue(ok, detail)
        self.assertEqual(detail["need"]["cracker"], 3)
        surface = c.resolved["worktop_world_z_m"]
        for side in ("human", "robot"):
            body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{rt.prefix}{side}_ingredient_mat")
            self.assertGreaterEqual(body, 0)
            geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body]
            self.assertTrue(geoms and all(m.geom_contype[g] and m.geom_conaffinity[g] for g in geoms))
        for name, src in rt.materials.items():
            bottom = d.xpos[rt.body(name)][2] - src["size_xyz_m"][2] / 2 - surface
            self.assertAlmostEqual(bottom, 0.001, delta=2e-6, msg=name)
        text = task_goal(rt)
        self.assertIn("make three s'mores", text)
        self.assertIn("lamp bar", text)

    def test_robot_mat_items_are_robot_side(self):
        rt = self.c.runtime
        robot = [n for n, s in rt.materials.items() if s["source_container"] == "robot_ingredient_mat"]
        self.assertEqual(len(robot), 6)
        for name in robot:
            self.assertEqual(rt.materials[name]["source_side"], "robot")
            self.assertTrue(rt.material_in_supply(name), name)
            self.assertTrue(rt.partner_supply_withheld(name, "human"), name)
        for name in (n for n, s in rt.materials.items() if s["source_container"] == "human_ingredient_mat"):
            self.assertFalse(rt.partner_supply_withheld(name, "human"), name)


if __name__ == "__main__":
    unittest.main()
