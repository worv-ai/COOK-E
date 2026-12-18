"""Every task starts the same way: no one-time setup by hand (Fruit's launcher and time limit, Sandwich's models)."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run")]

from scripts.run.fruit_skewer import campaign as fruit_campaign, launch as fruit_launch


def fruit_args(out, **kw):
    base = dict(
        out=out, condition="solo", detached_launcher=None, case_timeout_s=None, fruit_profile=None,
        fruit_kinds=None, fruit_serving_halves=None, fruit_pieces=None, fruit_video=False, stop_at=None,
        setting=None, layout=None, pnp_fallback=False, validate_only=False,
    )  # fmt: skip
    base.update(kw)
    return argparse.Namespace(**base)


class FruitDefaults(unittest.TestCase):
    def test_a_run_makes_its_own_launcher_in_the_output_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            args = fruit_args(Path(folder) / "runs")
            with mock.patch.object(fruit_campaign, "fruit_local_benchmark", return_value=0) as run:
                self.assertEqual(fruit_launch.campaign_route(args, None, {}), 0)
            launcher = Path(folder).resolve() / "runs/state/detached/run_detached.sh"
            self.assertEqual(run.call_args.args[0].detached_launcher, launcher)
            self.assertEqual(launcher.read_bytes(), (ROOT / "scripts/run/run_detached.sh").read_bytes())
            self.assertTrue(os.access(launcher, os.X_OK))
            self.assertEqual(args.case_timeout_s, fruit_launch.RUN_TIMEOUT_S)

    def test_the_run_time_limit_is_the_one_the_tools_pass(self):
        limit = str(fruit_launch.RUN_TIMEOUT_S)
        self.assertIn(f"--case-timeout-s {limit}", (ROOT / "scripts/verify_refs/ref_run.sh").read_text())
        self.assertIn(f'"--case-timeout-s", "{limit}"', (ROOT / "cooke/submission/evaluate.py").read_text())

    def test_a_given_launcher_and_limit_are_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            args = fruit_args(Path(folder), detached_launcher=Path("/launcher"), case_timeout_s=600)
            with mock.patch.object(fruit_campaign, "fruit_local_benchmark", return_value=0) as run:
                fruit_launch.campaign_route(args, None, {})
            self.assertEqual(run.call_args.args[0].detached_launcher, Path("/launcher"))
            self.assertEqual(args.case_timeout_s, 600)
            self.assertFalse((Path(folder) / "state").exists())

    def test_coverage_keeps_its_short_limit(self):
        args = fruit_args(Path("/unused"), condition="fruit-coverage")
        with mock.patch.object(fruit_campaign, "fruit_coverage", return_value=0):
            fruit_launch.campaign_route(args, None, {})
        self.assertEqual(args.case_timeout_s, fruit_launch.COVERAGE_TIMEOUT_S)

    def test_the_launcher_copy_is_not_read_as_a_budget_hit(self):
        """The launcher's own text names its markers (no-memory); a run that ran out of memory still counts."""
        sys.path.insert(0, str(ROOT / "scripts/verify_refs"))
        import refdigest

        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "fr-solo"
            launcher = run / "state/detached/run_detached.sh"
            launcher.parent.mkdir(parents=True)
            launcher.write_bytes((ROOT / "scripts/run/run_detached.sh").read_bytes())
            self.assertIn(b"no-memory", launcher.read_bytes())
            self.assertEqual(refdigest.digest_tar(run, "fr-solo", 7)["budget_hits"], {})
            (run / "state/detached/seed-7.log").write_text("no-memory\n")
            self.assertEqual(list(refdigest.digest_tar(run, "fr-solo", 7)["budget_hits"]),
                             ["fr-solo/state/detached/seed-7.log"])

    def test_the_machine_floors_match_the_tools(self):
        self.assertIn("RESERVE_GB=${RESERVE_GB:-0}", (ROOT / "scripts/run/run_detached.sh").read_text())
        self.assertIn('"COOKE_DISK_FLOOR_GIB", "15"', (ROOT / "scripts/run/fruit_skewer/campaign.py").read_text())


class SandwichModels(unittest.TestCase):
    def test_the_scene_models_are_in_the_repository(self):
        for name in ("slice_yellow", "swiss_yellow"):
            with self.subTest(name=name):
                folder = ROOT / "assets/custom_objects/cheese" / name
                for part in ("meta.json", "model.xml", "visual/cheese.png", "visual/visual_0.obj"):
                    self.assertTrue((folder / part).is_file(), part)
                meta = json.loads((folder / "meta.json").read_text())
                self.assertEqual(meta["made_by"], "scripts/tools/make_sandwich_condiments.py")


class DefaultExperiment(unittest.TestCase):
    def test_every_task_has_its_solo_and_pair_settings(self):
        from cooke.runtime.run_spec import task_names

        for task in task_names():
            for condition in ("solo", "pair"):
                with self.subTest(task=task, condition=condition):
                    self.assertTrue((ROOT / "configs/tasks" / task / f"{condition}.yaml").is_file())


if __name__ == "__main__":
    unittest.main()
