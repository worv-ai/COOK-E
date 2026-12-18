"""Sandwich's launch adapter (scripts/run/sandwich/launch.py) on the shared task interface.

``fixtures/sandwich_launch/commands.json`` holds the episode commands (argv, environment, metadata) that
benchmark_run.command() built for fixed inputs before Sandwich moved onto its adapter; the adapter must build the same.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from cooke.runtime import run_spec
from scripts.run.sandwich import launch

FIXTURE = Path(__file__).resolve().parent / "fixtures/sandwich_launch/commands.json"


def normalize(value, folder):
    if isinstance(value, dict):
        return {str(k): normalize(v, folder) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize(v, folder) for v in value]
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str):
        return value.replace(str(folder), "<EXP>").replace(sys.executable, "<PY>").replace(str(ROOT), "<ROOT>")
    return value


def experiment_path(experiment, name, folder):
    if experiment is None:
        return None
    if experiment[0] == "file":
        return ROOT / experiment[1]
    if experiment[0] == "text":
        path = folder / f"{name}.yaml"
        path.write_text(experiment[1])
        return path
    return run_spec.write_evaluation("sandwich", experiment[1], experiment[2], folder)


class Parity(unittest.TestCase):
    def test_the_adapter_builds_the_commands_of_the_former_launcher(self):
        fixture = json.loads(FIXTURE.read_text())
        self.assertGreater(len(fixture["cases"]), 30)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder).resolve()
            for case in fixture["cases"]:
                with self.subTest(case=case["name"]):
                    kwargs = case["kwargs"]
                    path = experiment_path(case["experiment"], case["name"], folder)
                    with mock.patch.dict(os.environ, {**fixture["base_env"], **case["env_extra"]}, clear=True):
                        try:
                            argv, env, meta = launch.sandwich_command(
                                case["condition"],
                                kwargs.get("layout"),
                                Path(fixture["out"]),
                                kwargs.get("validate", False),
                                kwargs.get("pnp_fallback", False),
                                kwargs.get("seed"),
                                path,
                                kwargs.get("setting"),
                            )
                            got = dict(argv=argv, env=env, meta=meta)
                        except ValueError as error:
                            got = dict(error=str(error))
                    expected = {k: case[k] for k in ("argv", "env", "meta", "error") if k in case}
                    self.assertEqual(normalize(got, folder), expected)

    def test_the_command_hook_passes_every_cli_setting(self):
        args = SimpleNamespace(condition="solo", layout="long", out=Path("/runs/x"), validate=True, pnp_fallback=True,
                               seed=9, experiment=ROOT / "configs/tasks/sandwich/solo.yaml", setting=None)
        with mock.patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=True):
            self.assertEqual(launch.command(args), launch.sandwich_command("solo", "long", Path("/runs/x"), True, True, 9,
                                                                           args.experiment, None))


class Interface(unittest.TestCase):
    def test_sandwich_is_a_registered_task_adapter(self):
        self.assertIs(run_spec.task_module("sandwich"), launch)
        self.assertEqual(run_spec.task_names()[0], "sandwich")
        self.assertEqual(launch.CONDITIONS, ("pair-qwen",))
        self.assertEqual(launch.EVAL_CONDITIONS, ("pair-qwen",))

    def test_only_sandwich_sends_its_model_calls_through_the_queue(self):
        self.assertEqual(launch.QUEUE_CONDITIONS, ("collab", "pair-qwen"))
        for task in run_spec.task_names():
            if task != "sandwich":
                with self.subTest(task=task):
                    self.assertEqual(getattr(run_spec.task_module(task), "QUEUE_CONDITIONS", ()), ())

    def test_the_setup_command_builds_the_condiments(self):
        self.assertEqual(launch.SETUP_COMMAND, ("scripts/tools/make_sandwich_condiments.py", "yellow_cheese", "eggs"))
        self.assertTrue((ROOT / launch.SETUP_COMMAND[0]).is_file())
        for task in run_spec.task_names():
            if task != "sandwich":
                with self.subTest(task=task):
                    self.assertIsNone(getattr(run_spec.task_module(task), "SETUP_COMMAND", None))

    def test_campaign_hooks_add_nothing(self):
        args = SimpleNamespace(experiment=ROOT / "configs/tasks/sandwich/solo.yaml", variants=None)
        parser = argparse.ArgumentParser()
        context = launch.campaign_prepare(args, parser)
        self.assertEqual(context, {})
        env = {"A": "1"}
        launch.campaign_env(args, context, env)
        self.assertEqual(env, {"A": "1"})
        self.assertEqual(launch.campaign_args(args, context), [])
        self.assertEqual(launch.campaign_record(args, context, Path("/x")), {})
        self.assertIsNone(launch.campaign_finish(args, context, Path("/x")))

    def test_campaigns_need_an_openrouter_person(self):
        with tempfile.TemporaryDirectory() as folder:
            local = Path(folder) / "local.yaml"
            local.write_text("version: 1\nagents:\n  human:\n    endpoint: local\n")
            parser = argparse.ArgumentParser()
            for args in (SimpleNamespace(experiment=local, variants=None),
                         SimpleNamespace(experiment=None, variants=[local])):
                with self.subTest(args=args), mock.patch.object(parser, "error", side_effect=SystemExit(2)) as error:
                    with self.assertRaises(SystemExit):
                        launch.campaign_prepare(args, parser)
                    error.assert_called_once_with("API campaigns require an OpenRouter human endpoint")
            self.assertEqual(launch.campaign_prepare(SimpleNamespace(experiment=None, variants=None), parser), {})


class BeforeEpisode(unittest.TestCase):
    def test_state_engine_conditions_record_their_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            for condition in ("solo", "pair"):
                out = Path(folder) / condition
                args = SimpleNamespace(condition=condition, layout=None, out=out, validate=False, pnp_fallback=False,
                                       seed=204, experiment=ROOT / f"configs/tasks/sandwich/{condition}.yaml",
                                       setting=None)
                with mock.patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=True):
                    _, env, meta = launch.command(args)
                launch.before_episode(args, env, meta)
                settings = yaml.safe_load((out / "resolved.yaml").read_text())["settings"]
                self.assertEqual((settings["condition"], settings["seed"], settings["layout"]), (condition, 204, "short"))
                self.assertEqual(settings["sim_cap_s"], 150.0)
                self.assertEqual(settings["state_hz"], 10.0)
                self.assertEqual(settings["preview_hz"], 0.5)
                self.assertTrue(settings["human_recipe_engine"])
                self.assertTrue((out / "usage.json").is_file())

    def test_model_conditions_leave_it_to_their_runner(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            args = SimpleNamespace(condition="collab", out=out)
            launch.before_episode(args, {}, {})
            self.assertEqual(list(out.iterdir()), [])


class Launchers(unittest.TestCase):
    def run_script(self, *argv):
        return subprocess.run([sys.executable, *argv], cwd=ROOT, capture_output=True, text=True,
                              env=dict(os.environ, PYTHONPATH=f"{ROOT}{os.pathsep}{ROOT / 'scripts/run'}"))

    def test_every_launch_names_its_task(self):
        for script in ("scripts/run/benchmark_run.py", "scripts/run/campaign_run.py"):
            with self.subTest(script=script):
                result = self.run_script(script, "--condition", "solo", "--out", "/tmp/unused")
                self.assertEqual(result.returncode, 2)
                self.assertIn("--task", result.stderr)

    def test_sandwich_builds_its_episode_through_the_shared_launcher(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.run_script("scripts/run/benchmark_run.py", "--task", "sandwich", "--condition", "pair",
                                     "--seed", "204", "--out", folder, "--print-command",
                                     "--experiment", "configs/tasks/sandwich/pair.yaml")
            self.assertEqual(result.returncode, 0, result.stderr)
            meta = json.loads(result.stdout)
            self.assertEqual(meta["task"], "sandwich")
            self.assertTrue(meta["argv"][1].endswith("scripts/run/two_human/pair_run.py"))
            self.assertEqual((meta["seed"], meta["layout"], meta["condition"]), (204, "short", "pair"))
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_the_reference_commands_name_the_task(self):
        for line in (ROOT / "scripts/verify_refs/tasks.tsv").read_text().splitlines():
            if line and not line.startswith("#"):
                task, _, _, _, solo, pair = line.split("\t")
                with self.subTest(task=task):
                    self.assertTrue(solo.startswith(f"--task {task} --condition solo "))
                    self.assertTrue(pair.startswith(f"--task {task} --condition pair "))


if __name__ == "__main__":
    unittest.main()
