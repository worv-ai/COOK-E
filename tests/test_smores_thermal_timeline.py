"""Toasting timeline of smores_flat (pure Python, no MuJoCo scene).

Dose = seconds the marshmallow centre spent in the heat zone. Light browning shows from 30 s, the whole top face is
brown at 40 s (success, ready to retrieve), the colour keeps darkening and the marshmallow falls at 70 s.
"""

import copy
from pathlib import Path
import unittest

import yaml

from cooke.tasks.smores import deadline_policy as zp
from cooke.tasks.smores import heat as zh
from cooke.tasks.smores.common import HeatSessionTracker
from cooke.tasks.smores.task import flat_params
from cooke.tasks.smores.rules import thermal_window

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "configs/tasks/smores/engine"


class ThermalTimeline(unittest.TestCase):
    def setUp(self):
        self.p = flat_params()
        self.raw = yaml.safe_load((TASK / "thermal.yaml").read_text())
        self.policy = yaml.safe_load((TASK / "runtime.yaml").read_text())["policy"]

    def test_user_stage_times_and_provenance(self):
        s = self.p.stages
        self.assertEqual((s.browning_visible_start_s, s.success_start_s, s.deep_brown_s, s.droop_start_s, s.fall_s),
                         (30, 40, 60, 60, 70))
        st = self.raw["stages"]
        for key in ("browning_visible_start_s", "success_start_s", "fall_s"):
            self.assertEqual(st[key]["provenance"], "user", key)
        self.assertTrue(st["droop_start_s"]["visual_only"])
        self.assertEqual([s.stage(d) for d in (29.9, 30, 39.9, 40, 59.9, 60, 69.9, 70)],
                         ["raw", "browning", "browning", "browning", "browning", "deep_brown", "deep_brown",
                          "melt_fall"])
        self.assertEqual(thermal_window({}), thermal_window(self.raw))

    def test_roast_window_and_retrieval_policy_follow_the_thermal_file(self):
        s = self.p.stages
        sessions = HeatSessionTracker(["a", "b"], s.success_start_s, s.fall_s)
        for key, dose in (("a", 39.9), ("b", 40.1)):
            sessions.update(0., {key: True}, {key: dose - .01}, .01)
            sessions.update(1., {key: False}, {key: dose}, .01)
        self.assertFalse(sessions.roast_ok_at_exit("a", False))
        self.assertTrue(sessions.roast_ok_at_exit("b", False))
        self.assertEqual(self.policy["retrieve_from_dose_s"], s.success_start_s)
        margin = float(self.policy["retrieval_margin_s"])
        self.assertEqual(margin, 10.)
        latest_exit = s.fall_s - margin
        self.assertEqual(latest_exit, 60.)
        item = zp.HeatedItem("01", dose=0., rate=1.)

        def admitted(exit_at):
            return zp.project(0., [item], [zp.ActorPlan("0", exit_at - 5.)], fall_s=s.fall_s,
                              remove_exit_s={"0": 5.}, after_remove_s={"0": 0.}, margin_s=margin).ok

        self.assertTrue(admitted(latest_exit))
        self.assertFalse(admitted(latest_exit + .1))

    def test_top_raw_then_light_then_whole_face_brown_at_success_then_darker(self):
        p, gold = self.p, self.p.brown.golden_stop
        L, W, _ = p.item.size_m
        s = p.stages
        self.assertEqual(zh.center_intensity(29.9, p), 0.)
        self.assertEqual(zh.base_intensity(29.9, p), 0.)
        self.assertEqual(zh.front_radius(29.9, p), 0.)
        light = zh.center_intensity(32., p)
        self.assertTrue(0. < light < .5 * gold, light)
        self.assertLess(zh.base_intensity(32., p), .05)
        self.assertGreater(zh.front_radius(32., p), 0.)
        self.assertAlmostEqual(zh.front_radius(s.success_start_s, p), W / 2)
        self.assertGreaterEqual(zh.base_intensity(s.success_start_s, p), gold)
        self.assertGreaterEqual(zh.pattern_intensity(L / 2, W / 2, s.success_start_s, p), gold)
        self.assertGreater(zh.center_intensity(s.success_start_s, p), gold)
        state = zh.visual_state_from_dose(s.success_start_s, p)
        self.assertTrue(all(spec.rgba[3] == 1. for _, spec in state.tops))
        doses = [s.success_start_s + k for k in range(int(s.fall_s - s.success_start_s))]
        centre = [zh.center_intensity(d, p) for d in doses]
        base = [zh.base_intensity(d, p) for d in doses]
        self.assertEqual(centre, sorted(centre))
        self.assertEqual(base, sorted(base))
        self.assertEqual(zh.center_intensity(s.deep_brown_s, p), 1.)
        self.assertGreater(zh.base_intensity(s.deep_brown_s, p), zh.base_intensity(s.success_start_s, p) + .1)
        self.assertTrue(zh.visual_state_from_dose(s.fall_s, p).fallen)

    def test_new_browning_keys_default_to_the_historical_mapping(self):
        raw = copy.deepcopy(self.raw)
        for key in ("front_full_stage", "base_start_stage", "base_full_stage"):
            raw["visual"]["browning"].pop(key)
        old = zh.params_from_mapping(raw)
        s = old.stages
        self.assertEqual((old.brown.front_full_stage, old.brown.base_start_stage, old.brown.base_full_stage),
                         ("deep_brown", "success", "deep_brown"))
        mid = (s.browning_visible_start_s + s.deep_brown_s) / 2
        self.assertAlmostEqual(zh.browning_progress(mid, old), .5)
        self.assertEqual(zh.base_intensity(s.success_start_s, old), 0.)
        bad = copy.deepcopy(self.raw)
        bad["visual"]["browning"]["front_full_stage"] = "fall"
        with self.assertRaises(ValueError):
            zh.params_from_mapping(bad)

    def test_public_recipe_says_when_to_take_a_marshmallow_off(self):
        """Shared Human/Robot recipe (both heaters, both recipe options) carries the visible retrieval cue."""
        from types import SimpleNamespace as NS
        from scripts.run.smores.native import task_goal
        from cooke.tasks.smores.runtime import load_package

        package = load_package(TASK)
        cue = "Take a marshmallow off the heater once its whole top surface has turned brown, before it droops and falls."
        for heater in ({}, {"heater_overlay": {"name": "grill_rim"}}):
            for top in (True, False):
                with self.subTest(heater=heater, top=top):
                    text = task_goal(NS(package=package, top_cracker_enabled=top, resolved=heater))
                    self.assertEqual(text.count(cue), 1)


if __name__ == "__main__":
    unittest.main()
