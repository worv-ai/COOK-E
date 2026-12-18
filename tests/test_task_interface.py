"""The shared task interface: Sandwich stays the default task data, and every task, Sandwich included, plugs in through
data and one launch adapter."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from cooke.runtime import run_spec
from cooke.evaluation import run_metrics
from cooke.tasks import state_rules
from scripts.run.sandwich import launch as sandwich_launch


class TaskSelection(unittest.TestCase):
    def test_sandwich_is_the_only_default(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("COOKE_TASK", None)
            scene, recipe = run_spec.task_paths()
        self.assertEqual(scene.as_posix().split("configs/")[-1], "tasks/sandwich/scene.yaml")
        self.assertEqual(recipe.as_posix().split("configs/")[-1], "tasks/sandwich/recipe.yaml")
        self.assertEqual(run_spec.task_names()[0], "sandwich")

    def test_each_task_resolves_its_authored_scene_and_recipe(self):
        for task in run_spec.task_names():
            folder = ROOT / "configs/tasks" / task
            with self.subTest(task=task), mock.patch.dict(os.environ, COOKE_TASK=task):
                paths = run_spec.task_paths(task)
                self.assertEqual(paths, run_spec.task_paths())
                self.assertEqual(paths[0], folder / "scene.yaml")
                self.assertEqual(paths[1], folder / ("engine/task.yaml" if task in ("cleanup", "smores") else "recipe.yaml"))
                self.assertTrue(all(path.is_file() for path in paths))

    def test_sandwich_commands_ignore_inherited_task_selection(self):
        with mock.patch.dict(os.environ, COOKE_TASK="other", COOKE_TASK_DIR="/elsewhere"):
            _, env, _ = sandwich_launch.sandwich_command("solo", None, Path("/out"), seed=0)
        self.assertNotIn("COOKE_TASK", env)
        self.assertNotIn("COOKE_TASK_DIR", env)

    def test_unknown_arguments_stay_errors_for_sandwich(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/run/benchmark_run.py"), "--task", "sandwich", "--print-command",
             "--not-a-flag"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("--not-a-flag", result.stderr)

    def test_tasks_load_their_launch_adapter(self):
        self.assertIs(run_spec.task_module("sandwich"), sandwich_launch)
        for task in run_spec.task_names():
            with self.subTest(task=task):
                adapter = run_spec.task_module(task)
                for hook in ("add_arguments", "command", "campaign_prepare", "campaign_env", "campaign_args",
                             "campaign_record", "campaign_finish"):
                    self.assertTrue(callable(getattr(adapter, hook)), hook)

    def test_a_task_builds_its_episode_through_the_launcher(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts/run/benchmark_run.py"), "--task", "cleanup"]
            + ["--condition", "solo", "--print-command", "--out", "/tmp/unused", "--seed", "3"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["task"], "cleanup")


class TaskDocuments(unittest.TestCase):
    def documents(self, folder, **task):
        folder = Path(folder)
        (folder / "task.yaml").write_text(json.dumps(task))
        (folder / "atomics.yaml").write_text(json.dumps({"version": 2, "atomics": {}}))
        return folder

    def test_default_documents_are_sandwich(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("COOKE_TASK_DIR", None)
            self.assertEqual(state_rules.task_dir(), state_rules.TASK_DIR)
            self.assertEqual(state_rules.family(), "sandwich")

    def test_selected_documents_switch_without_stale_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            selected = self.documents(folder, name="other", family="other")
            with mock.patch.dict(os.environ, COOKE_TASK_DIR=str(selected)):
                self.assertEqual(state_rules.family(), "other")
        self.assertEqual(state_rules.family(), "sandwich")

    def test_family_rule_overrides_only_its_family(self):
        module = types.ModuleType("cooke.tasks.fake_rules")
        module.goal_recipe = lambda version="v7": "family rule"
        original = state_rules.goal_recipe("v7")
        with tempfile.TemporaryDirectory() as folder:
            selected = self.documents(folder, name="other", family="other")
            with (
                mock.patch.dict(state_rules.FAMILY_RULES, other="cooke.tasks.fake_rules"),
                mock.patch.dict(sys.modules, {module.__name__: module}),
            ):
                self.assertEqual(state_rules.goal_recipe("v7").goal, original.goal)
                with mock.patch.dict(os.environ, COOKE_TASK_DIR=str(selected)):
                    self.assertEqual(state_rules.goal_recipe("v7"), "family rule")

    def test_rules_a_family_omits_stay_shared(self):
        module = types.ModuleType("cooke.tasks.fake_rules")
        with tempfile.TemporaryDirectory() as folder:
            selected = self.documents(folder, name="other", family="other")
            with (
                mock.patch.dict(state_rules.FAMILY_RULES, other="cooke.tasks.fake_rules"),
                mock.patch.dict(sys.modules, {module.__name__: module}),
                mock.patch.dict(os.environ, COOKE_TASK_DIR=str(selected)),
            ):
                shared = state_rules.manipulated_items.__wrapped__({"item": "a"})
                self.assertEqual(state_rules.manipulated_items({"item": "a"}), shared)


class HumanAdapter(unittest.TestCase):
    """The executor reaches task behaviour only through its adapter."""

    def executor(self, adapter=None):
        from cooke.human import human_skills as sk

        executor = sk.HumanTaskExecutor.__new__(sk.HumanTaskExecutor)
        executor.adapter = sk.SandwichAdapter() if adapter is None else adapter
        executor.scene = types.SimpleNamespace()
        executor.human = types.SimpleNamespace(grab_points={}, group={})
        executor.tasks = {"Sweep_a": "sweep"}
        return executor

    def test_available_uses_the_adapter(self):
        class Adapter:
            def plan(self, task, scene, human, arg=None):
                return [dict(name="reach")], dict(item="a")

            def details(self, scene, info, task, phases):
                return dict(item=info["item"], phases=len(phases))

        executor = self.executor(Adapter())
        self.assertEqual(executor.available(), {"Sweep_a": ""})
        self.assertEqual(executor.available_details["Sweep_a"], dict(item="a", phases=1))

    def test_sandwich_adapter_is_the_module_functions(self):
        from cooke.human import human_skills as sk
        from cooke.tasks.sandwich import skills as sandwich_skills

        adapter = sk.SandwichAdapter()
        with mock.patch.object(sandwich_skills, "plan", return_value=("phases", "info")) as plan:
            self.assertEqual(adapter.plan("Task", "scene", "human", "arg"), ("phases", "info"))
        plan.assert_called_once_with("Task", "scene", "human", "arg")
        with mock.patch.object(sandwich_skills, "catalogue", return_value={"Task": "text"}):
            self.assertEqual(adapter.catalogue("scene"), {"Task": "text"})


class CleanupScoring(unittest.TestCase):
    def episode(self, folder):
        (folder / "benchmark.json").write_text(json.dumps({"task": "cleanup"}))
        (folder / "episode.json").write_text(json.dumps({"M1_success": True, "M3_time": {"sim_s": 12.5}}))

    def test_a_cleanup_episode_reports_why_it_has_no_reference(self):
        from scripts.run.cleanup import cleanup_score

        with tempfile.TemporaryDirectory() as name, mock.patch.dict(os.environ):
            os.environ.pop("CLEANUP_SCORE_REF_SOLO", None)
            folder = Path(name)
            self.episode(folder)
            with mock.patch.object(cleanup_score, "score_folder", return_value={"metrics": {"AUC": None}}):
                report = run_metrics.write_metrics(folder)
            self.assertTrue((folder / "metrics.json").is_file())
            self.assertTrue((folder / "score.json").is_file())
        self.assertEqual(report["status"], "unavailable: no Cleanup reference")
        self.assertIs(report["runs"][0]["success"], True)
        self.assertEqual(report["runs"][0]["observed_s"], 12.5)
        self.assertIn("CLEANUP_SCORE_REF_SOLO", report["runs"][0]["score_reason"])

    def test_scores_come_from_the_task_scorer(self):
        from scripts.run.cleanup import cleanup_score

        with tempfile.TemporaryDirectory() as name, mock.patch.dict(os.environ, CLEANUP_SCORE_REF_SOLO="/solo"):
            folder = Path(name)
            self.episode(folder)
            with (
                mock.patch.object(cleanup_score, "make_ref", return_value="reference"),
                mock.patch.object(
                    cleanup_score, "score_folder", return_value={"metrics": {"AUC": 0.5, "S": 1.0, "B": float("nan")}}
                ) as score,
            ):
                report = run_metrics.write_metrics(folder)
        self.assertEqual(score.call_args.args[1], "reference")
        self.assertEqual((report["runs"][0]["AUC"], report["runs"][0]["S"]), (0.5, 1.0))
        self.assertIsNone(report["runs"][0]["B"])


class TaskScoring(unittest.TestCase):
    def test_runs_without_a_task_record_are_sandwich(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(run_metrics.run_task(Path(folder)), "sandwich")

    def test_recorded_task_selects_its_scorer(self):
        module = types.ModuleType("cooke.evaluation.fake_metrics")
        module.score_run = lambda folder, calibration=None, committed=False: {"scored_by": "fake"}
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "run-1"
            run.mkdir()
            (Path(folder) / "benchmark.json").write_text(json.dumps({"task": "fake"}))
            with (
                mock.patch.dict(run_metrics.TASK_SCORERS, fake="fake_metrics"),
                mock.patch.dict(sys.modules, {module.__name__: module}),
            ):
                self.assertEqual(run_metrics.score_run(run), {"scored_by": "fake"})


if __name__ == "__main__":
    unittest.main()
