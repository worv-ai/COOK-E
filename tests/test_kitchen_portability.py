"""Portable dependency resolution and download recovery without local machine paths."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts.tools.download_kitchen_assets import download_asset
from scripts.tools.setup_kitchen import checkout
from cooke.kitchen import kitchen_dependencies as deps

ROOT = Path(__file__).resolve().parents[1]


class KitchenPortabilityTests(unittest.TestCase):
    def test_new_checkout_defaults_and_explicit_overrides(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {}, clear=True):
            root = Path(temp) / "checkout"
            with patch.object(deps, "ROOT", root):
                self.assertEqual(deps.robocasa_root(), root / "third_party/robocasa")
                self.assertEqual(deps.panda_model(), root / "third_party/mujoco_menagerie/franka_emika_panda/panda.xml")
                legacy = root / "robocasa/robocasa/environments"
                legacy.mkdir(parents=True)
                self.assertEqual(deps.robocasa_root(), root / "robocasa")
                managed = root / "third_party/robocasa/robocasa/environments"
                managed.mkdir(parents=True)
                self.assertEqual(deps.robocasa_root(), root / "third_party/robocasa")
                self.assertEqual(deps.kitchen_python(), Path(sys.executable))
                with patch.dict(
                    os.environ,
                    {
                        "ROBOCASA_ROOT": str(root / "custom"),
                        "COOKE_KITCHEN_PYTHON": "/custom/python",
                        "MUJOCO_MENAGERIE": str(root / "models"),
                    },
                ):
                    self.assertEqual(deps.robocasa_root(), root / "custom")
                    self.assertEqual(deps.kitchen_python(), Path("/custom/python"))
                    self.assertEqual(deps.kitchen_python(Path("/explicit/python")), Path("/explicit/python"))
                    self.assertEqual(deps.panda_model(), root / "models/franka_emika_panda/panda.xml")

    def test_kitchen_python_name_and_its_fallback(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {}, clear=True):
            with patch.object(deps, "ROOT", Path(temp)):
                with patch.dict(os.environ, {"ROBOCASA_PYTHON": "/old/python"}):
                    self.assertEqual(deps.kitchen_python(), Path("/old/python"))
                with patch.dict(os.environ, {"ROBOCASA_PYTHON": "/old/python", "COOKE_KITCHEN_PYTHON": "/new/python"}):
                    self.assertEqual(deps.kitchen_python(), Path("/new/python"))

    def test_the_kitchen_python_is_a_machine_setting_kept_by_replays(self):
        from cooke.runtime.run_env import MACHINE_SETTINGS, caller_overrides
        from cooke.submission import replay_check

        self.assertIn("COOKE_KITCHEN_PYTHON", MACHINE_SETTINGS)
        self.assertEqual(caller_overrides({"COOKE_KITCHEN_PYTHON": "/new/python"}), [])
        self.assertTrue("COOKE_KITCHEN_PYTHON".startswith(replay_check.DROPPED_PREFIXES))
        source = Path(replay_check.__file__).read_text()
        self.assertIn('if k == "COOKE_KITCHEN_PYTHON"', source)

    def test_one_environment_builds_the_kitchens(self):
        """The benchmark's own Python builds the kitchens (no .venv-kitchen, nothing to set); an explicit
        COOKE_KITCHEN_PYTHON still reaches S'mores, which clears other inherited COOKE_ settings."""
        from cooke.runtime.run_source import source_environment
        from scripts.run.smores import launch

        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {}, clear=True):
            root = Path(temp)
            (root / ".venv-kitchen/bin").mkdir(parents=True)
            (root / ".venv-kitchen/bin/python").touch()
            with patch.object(deps, "ROOT", root):
                self.assertEqual(deps.kitchen_python(), Path(sys.executable))
            self.assertNotIn("COOKE_KITCHEN_PYTHON", source_environment({}, root, root))
        env = {"COOKE_KITCHEN_PYTHON": "/kitchen/python", "COOKE_OTHER_TASK": "1"}
        self.assertEqual(launch.without_foreign(env), {"COOKE_KITCHEN_PYTHON": "/kitchen/python"})
        self.assertFalse((ROOT / "requirements/kitchen.txt").exists())

    def test_archive_merge_marker_and_repeat(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache, assets = root / "cache", root / "assets"
            cache.mkdir()
            (assets / "fixtures").mkdir(parents=True)
            preserved = assets / "fixtures/custom.xml"
            preserved.write_text("preserve")
            archive = cache / "fixtures.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("fixtures/stove/model.xml", "fixture")
            with patch("scripts.tools.download_kitchen_assets.subprocess.run") as download:
                download_asset("fixtures", "https://example.test/fixtures.zip", assets, cache)
                download_asset("fixtures", "https://example.test/fixtures.zip", assets, cache)
                download.assert_not_called()
            self.assertEqual(preserved.read_text(), "preserve")
            self.assertEqual((assets / "fixtures/stove/model.xml").read_text(), "fixture")
            marker = json.loads((cache / "fixtures.complete.json").read_text())
            self.assertEqual(len(marker["sha256"]), 64)

    def test_bad_archive_does_not_get_completion_marker(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with zipfile.ZipFile(root / "fixtures.zip", "w") as z:
                z.writestr("../outside.txt", "bad")
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                download_asset("fixtures", "https://example.test/file.zip", root / "assets", root)
            self.assertFalse((root / "fixtures.complete.json").exists())
            self.assertFalse((root / "outside.txt").exists())

    def test_setup_refuses_to_reset_existing_directory(self):
        from scripts.tools import setup_kitchen

        with tempfile.TemporaryDirectory() as temp, patch.object(setup_kitchen, "ROOT", Path(temp)):
            target = Path(temp) / "third_party/robocasa"
            target.mkdir(parents=True)
            (target / "my-work.txt").write_text("preserve")
            with self.assertRaisesRegex(RuntimeError, "not modified"):
                checkout("robocasa", {"url": "unused", "commit": "0" * 40})
            self.assertEqual((target / "my-work.txt").read_text(), "preserve")

    def test_setup_accepts_vendored_copy_at_the_pinned_commit(self):
        from scripts.tools import setup_kitchen

        with tempfile.TemporaryDirectory() as temp, patch.object(setup_kitchen, "ROOT", Path(temp)):
            target = Path(temp) / "third_party/robocasa"
            target.mkdir(parents=True)
            manifest = target.parent / "VENDORED.json"
            manifest.write_text(json.dumps({"robocasa": {"url": "unused", "commit": "1" * 40}}))
            checkout("robocasa", {"url": "unused", "commit": "1" * 40})
            self.assertFalse((target / ".git").exists())
            with self.assertRaisesRegex(RuntimeError, "not modified"):
                checkout("robocasa", {"url": "unused", "commit": "2" * 40})


if __name__ == "__main__":
    unittest.main()
