"""Recipe disclosure and the communication channel resolve independently."""

import tempfile
import unittest
from pathlib import Path
from cooke.runtime.run_spec import benchmark_setting, load_experiment, task_paths
from cooke.runtime.talk_channel import TalkChannel


class BenchmarkSettingsTest(unittest.TestCase):
    def test_canonical_prepared_tomato(self):
        from cooke.tasks.state_base import load_script, scene_facts, script_facts
        from cooke.human.human_policy import public_recipe, skill_names
        from cooke.tasks.sandwich.state import script_facts_v8

        scene, recipe = task_paths()
        script = load_script(recipe)
        import yaml

        objects = yaml.safe_load(scene.read_text())["objects"]
        self.assertFalse(any("custom/jalapeno/" in spec.get("asset", "") for spec in objects.values()))
        self.assertEqual(sum(spec.get("asset", "").startswith("custom/egg_slice/") for spec in objects.values()), 4)
        self.assertEqual(objects["cheese_bowl1_1"]["asset"], "custom/cheese/slice_yellow")
        self.assertEqual(objects["swiss_bowl2_1"]["asset"], "custom/cheese/swiss_yellow")
        self.assertTrue(
            {"tomato", "tomato_slice", "block", "knife", "knife_2", "butter_knife", "spreader"}.isdisjoint(objects)
        )
        toasters = [s for s in objects.values() if s.get("kind") == "fixture" and "toaster/" in s.get("asset", "")]
        self.assertEqual(len(toasters), 2)
        self.assertTrue(all("toaster_3_wide_30mm_easy" in s["asset"] for s in toasters))
        for utensil in ("spoon", "fork"):
            self.assertIn(utensil, objects)
            self.assertNotIn("pose", objects[utensil])
        self.assertEqual(script["layout"], str(scene.relative_to(scene.parents[2])))
        self.assertEqual(script["profile"]["fillings"], {"pickle": 2, "tomato": 1})
        self.assertEqual(script["profile"]["preparation"], {"tomato": "sliced"})
        for facts in (scene_facts(script), script_facts(script), script_facts_v8(script)):
            self.assertIn("cheddar: the solid yellow slice without holes", facts)
            self.assertIn("swiss: the yellow slice with holes", facts)
            self.assertNotIn("orange-yellow", facts)
        self.assertIn("1 prepared tomato slice", public_recipe(script["profile"]))
        self.assertEqual(skill_names("PlaceFilling_tomato"), "PlacePreparedTomatoSliceOnSandwich")
        self.assertEqual(skill_names("PlacePreparedTomatoSliceOnSandwich", reverse=True), "PlaceFilling_tomato")
        root = scene.parents[2]
        for preset in (root / "configs/tasks/sandwich/solo.yaml", root / "configs/tasks/sandwich/pair.yaml"):
            settings = load_experiment(preset)
            if "scenario" in settings:
                self.assertEqual(Path(settings["scenario"]), scene, preset.name)
                self.assertEqual(Path(settings["script"]), recipe, preset.name)

    def test_two_settings(self):
        self.assertEqual(benchmark_setting(), ("shared", "public-recipe", True))
        self.assertEqual(benchmark_setting("private"), ("private", "private-recipe", True))
        self.assertEqual(benchmark_setting("shared"), ("shared", "public-recipe", True))
        with self.assertRaises(ValueError):
            benchmark_setting("legacy-preference")

    def test_disabled_channel_drops_both_directions(self):
        channel = TalkChannel(active=False)
        channel.say("person", "secret", 1)
        channel.say("robot", "question", 2)
        self.assertEqual(channel.since(0, "person"), ([], 0))
        self.assertEqual(channel.since(0, "robot"), ([], 0))
        channel.active = True
        channel.say("person", "answer", 3)
        self.assertEqual(len(channel.log()), 1)

    def test_public_dialogue_comparison(self):
        from scripts.run.sandwich.launch import sandwich_command as command

        with tempfile.TemporaryDirectory() as directory:
            spec = Path(directory) / "experiment.yaml"
            for enabled in (True, False):
                spec.write_text(
                    "version: 1\ntask:\n  information: public-recipe\nbenchmark:\n  dialogue: "
                    + str(enabled).lower()
                    + "\n"
                )
                settings = load_experiment(spec)
                self.assertEqual(
                    benchmark_setting(information=settings["task_information"], dialogue=settings["dialogue_enabled"]),
                    ("shared", "public-recipe", enabled),
                )
                argv, _, meta = command("collab", None, Path(directory), experiment=spec)
                self.assertIn("--experiment", argv)
                self.assertEqual(meta["communication"], "on" if enabled else "off")

    def test_yaml_and_launcher(self):
        from scripts.run.sandwich.launch import sandwich_command as command

        with tempfile.TemporaryDirectory() as directory:
            spec = Path(directory) / "experiment.yaml"
            spec.write_text("version: 1\nbenchmark:\n  setting: shared\n")
            self.assertEqual(load_experiment(spec), {"benchmark_setting": "shared"})
            argv, env, meta = command("collab", None, Path(directory), experiment=spec)
            self.assertEqual(meta["communication"], "on")
            self.assertEqual(meta["benchmark_setting"], "shared")
            argv, env, meta = command("collab", None, Path(directory), experiment=spec, setting="private")
            self.assertEqual(argv[-2:], ["--benchmark-setting", "private"])
            self.assertEqual(meta["communication"], "on")


    def test_human_no_speech_instruction(self):
        from cooke.human.human_policy import QwenHuman

        policy = QwenHuman.__new__(QwenHuman)
        policy.turns, policy.mode, policy.dialogue_enabled = [], "candidates", False
        prompt = policy.user_text({})
        self.assertIn("Set partner_message to null", prompt)
        self.assertNotIn("NEW PARTNER MESSAGES TO ANSWER", prompt)
