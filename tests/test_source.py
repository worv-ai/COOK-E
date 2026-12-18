"""Late imports and saved experiment inputs stay on one campaign source."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from cooke.runtime.run_source import dependency_root, freeze_source, source_environment
from cooke.runtime.run_spec import save_resolved


class CampaignSourceTest(unittest.TestCase):
    def test_tracked_shared_changes_reach_preflight_and_capture(self):
        from cooke.submission.common import code_state

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "checkout"
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            paths = [root / "assets/fruit.obj", root / "third_party/model.xml"]
            for path in paths:
                path.parent.mkdir()
                path.write_text("original")
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                            "commit", "-qm", "assets"], cwd=root, check=True)
            self.assertFalse(code_state(root)["dirty"])
            paths[0].write_text("modified")
            subprocess.run(["git", "add", "assets"], cwd=root, check=True)
            paths[1].unlink()
            self.assertTrue(code_state(root)["dirty"])
            snapshot = freeze_source(root, Path(directory) / "source")
            record = json.loads((snapshot / "source.json").read_text())
            self.assertEqual(record["changed_shared_files"], ["assets/fruit.obj", "third_party/model.xml"])

    def test_late_import_and_config_ignore_live_edits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "code"
            root.mkdir()
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            scripts = root / "scripts/run"
            scripts.mkdir(parents=True)
            module = scripts / "delayed.py"
            module.write_text("VALUE = 'original'\n")
            config = root / "configs/task.yaml"
            config.parent.mkdir()
            config.write_text("recipe: original\n")
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(
                ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "source"],
                cwd=root,
                check=True,
            )
            module.write_text("VALUE = 'captured'\n")
            (scripts / "extra.py").write_text("VALUE = 'untracked'\n")
            assets = Path(directory) / "assets"
            assets.mkdir()
            (root / "assets").symlink_to(assets)
            experiment = Path(directory) / "experiment.yaml"
            experiment.write_text(yaml.safe_dump(dict(version=1, task=dict(scene=str(config), recipe=str(config)))))
            snapshot = freeze_source(root, Path(directory) / "source", experiment)
            self.assertEqual(dependency_root(snapshot), root)
            self.assertEqual(dependency_root(root), root)
            env = source_environment({**os.environ, "PYTHONPATH": str(root)}, root, snapshot)
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import json; print('ready', flush=True); input(); "
                    "import delayed, extra; "
                    "print(json.dumps([delayed.VALUE, extra.VALUE, open('configs/task.yaml').read()]))",
                ],
                cwd=snapshot,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                self.assertEqual(child.stdout.readline().strip(), "ready")
                module.write_text("VALUE = 'changed while running'\n")
                config.write_text("recipe: changed\n")
                output, error = child.communicate("continue\n", timeout=10)
                self.assertEqual(child.returncode, 0, error)
                self.assertEqual(json.loads(output), ["captured", "untracked", "recipe: original\n"])
            finally:
                if child.poll() is None:
                    child.kill()
                    child.communicate()
            captured = yaml.safe_load((snapshot / "experiment.yaml").read_text())
            self.assertEqual(captured["task"]["scene"], "configs/task.yaml")
            self.assertEqual((snapshot / "assets").resolve(), assets)
            out = Path(directory) / "episode"
            with patch("cooke.runtime.run_spec.ROOT", snapshot):
                save_resolved(
                    out,
                    SimpleNamespace(
                        scenario=str(snapshot / "configs/task.yaml"), script=str(snapshot / "configs/task.yaml")
                    ),
                    {"human": "original prompt"},
                    {},
                )
            resolved = yaml.safe_load((out / "resolved.yaml").read_text())
            self.assertEqual(resolved["source_manifest"], str(snapshot / "source.json"))
            self.assertTrue(resolved["tracked_dirty"])
            self.assertIn("scripts/run/extra.py", resolved["untracked_source_sha256"])
            self.assertNotIn("changed while running", (out / "source.patch").read_text())


if __name__ == "__main__":
    unittest.main()
