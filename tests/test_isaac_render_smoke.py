"""Real Isaac Sim render of a tiny states episode (two frames, two cameras, 64x64). Slow (Isaac start); runs only
with XR_ISAAC_TESTS=1 and Isaac Sim installed ($ISAAC_PY or ~/isaacsim/python.sh):

    XR_ISAAC_TESTS=1 PYTHONPATH=. MUJOCO_GL=egl python -m unittest tests.test_isaac_render_smoke
"""

import json
import os
import unittest

import numpy as np

from tests import test_isaac_episode_export as base
from cooke.runtime.isaac_episode_export import isaac_python


@unittest.skipUnless(
    os.environ.get("XR_ISAAC_TESTS") == "1" and os.access(isaac_python(), os.X_OK), "set XR_ISAAC_TESTS=1 (Isaac Sim)"
)
class IsaacRenderSmokeTest(unittest.TestCase):
    setUp = base.IsaacEpisodeExportTests.setUp
    record = base.IsaacEpisodeExportTests.record

    def test_two_frames_two_cameras(self):
        from PIL import Image

        from unittest.mock import patch

        from cooke.runtime import isaac_episode_export
        from cooke.runtime.isaac_episode_export import render_episodes

        episode = self.record(ticks=6)
        out = self.root / "rgb_isaac"
        jobs = patch.object(isaac_episode_export, "DEFAULT_JOB_ROOT", self.root / "jobs")
        self.addCleanup(jobs.stop)
        jobs.start()
        results = render_episodes(
            [episode], width=64, height=64, frames=(0, 2), rgb_dir=str(out), warmup=5, progress=False,
            log_path=self.root / "isaac.log",
        )  # fmt: skip
        self.assertEqual(results[0]["status"], "partial", (self.root / "isaac.log").read_text()[-3000:])
        records = [json.loads(line) for line in (out / "frames.jsonl").read_text().splitlines()]
        self.assertEqual([bool(r["paths"]) for r in records], [True, False, True])
        for name in ("third_person", "gr1_head"):
            for index in (0, 2):
                image = np.asarray(Image.open(out / name / f"{index:06d}.png"))
                self.assertEqual(image.shape, (64, 64, 3))
                self.assertGreater(image.std(), 1.0, f"{name} frame {index} is uniform")
        self.assertEqual(json.loads((episode / "manifest.json").read_text())["render_status"], "pending")


if __name__ == "__main__":
    unittest.main()
