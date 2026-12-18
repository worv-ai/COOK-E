"""Integrated H+H on the ingredient-mat layout (scripts/run/smores/pair.py, native.setup(condition="pair")).

Two authored Humans share one world: actor 0 on the Human side, actor 1 replacing the Robot rig at the Robot's side.
Each takes raw skewers, crackers and chocolate from its own side (no dialogue in this policy). No physics episode, no model.
"""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.run.smores import launch

EXP = Path(__file__).resolve().parents[1] / "configs/tasks/smores"


class PairExperiment(unittest.TestCase):
    def test_hh_yaml_matches_solo_task_settings(self):
        solo = launch.experiment_spec(EXP / "solo.yaml")
        pair = launch.experiment_spec(EXP / "pair.yaml")
        for key in ("scenario", "scene_layout", "scene_overlay", "cracker_variant", "smores_top_cracker",
                    "sim_cap_s", "success_hold_s"):
            self.assertEqual(solo.get(key), pair.get(key), key)


class PairScene(unittest.TestCase):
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
            cls.c = setup(Path(cls.tmp.name), launch.experiment_spec(EXP / "pair.yaml"), "pair")
        except (FileNotFoundError, OSError) as error:
            cls.tmp.cleanup()
            cls.env.stop()
            raise unittest.SkipTest(f"native scene assets unavailable: {error}")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        cls.env.stop()

    def test_two_human_actors_replace_the_robot(self):
        c = self.c
        self.assertEqual([(a["id"], a["side"], a["kind"]) for a in c.actors],
                         [("0", "human", "human"), ("1", "robot", "human")])
        names = {c.model.body(b).name for b in range(c.model.nbody)}
        self.assertNotIn("robot_rig", names)
        self.assertIn("other__base", names)
        self.assertFalse(c.actors[0]["human"].integrated_pair_grasp_compliance)
        self.assertTrue(c.actors[1]["human"].integrated_pair_grasp_compliance)
        for actor in c.actors:
            self.assertTrue(actor["human"].leg_names)
            self.assertFalse([n for n in actor["human"].leg_names if n.startswith("other__")])
        own = [set(int(i) for i in a["human"].leg_adr) for a in c.actors]
        self.assertFalse(own[0] & own[1])

    def test_v3b_scene_counts_and_kept_worktop(self):
        c = self.c
        rt = c.runtime
        self.assertEqual(rt.N, 3)
        self.assertEqual(sorted({it["side"] for it in rt.items.values()}), ["human", "robot"])
        layout = json.loads((Path(self.tmp.name) / "scene" / "pair-layout.json").read_text())
        self.assertLessEqual(layout["task_object_far_x_m"], layout["preparation_edge_x_m"])
        self.assertGreater(layout["second_base_x_m"], layout["preparation_edge_x_m"])
        self.assertAlmostEqual(layout["second_yaw_rad"], np.pi)

    def test_each_person_uses_its_own_side_materials(self):
        rt = self.c.runtime
        for name, src in rt.materials.items():
            other = "robot" if src["source_side"] == "human" else "human"
            self.assertTrue(rt.partner_supply_withheld(name, other), name)
            self.assertFalse(rt.partner_supply_withheld(name, src["source_side"]), name)
        rules = self.c.rules
        for actor in self.c.actors:
            base = dict(actor=actor["id"], side=actor["side"], task="TakeLoadedSkewer")
            self.assertEqual(rules.rack_place_reach(actor["id"]), {1, 2, 3, 4})
            rows = rules.binders["TakeLoadedSkewer"](actor["id"], base, set(), None)
            self.assertTrue(rows)
            self.assertEqual({rt.items[row["item"]]["side"] for row in rows}, {actor["side"]})


if __name__ == "__main__":
    unittest.main()
