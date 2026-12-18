"""Cleanup H+R: when MuJoCo resets a diverged physics state (its clock goes back to 0), the episode ends at the last
good state (stop "infra_error_physics", physics_guard; formerly a tick checkpoint with stop "physics_unstable")
instead of raising "Activity time moved backwards" and scoring the reset scene.

Seen in a final Cleanup run (latency-free, silent, Astra; seed 403) and in a VLA run:
"WARNING: Nan, Inf or huge value in QACC ... Time = 202.2665", then the recorder's ValueError.
"""
import sys
import unittest
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/run"), str(ROOT / "scripts/run/cleanup")]

XML = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <body name="box" pos="0 0 0.5">
      <freejoint name="box_free"/>
      <geom type="box" size="0.05 0.05 0.05" mass="0.2"/>
    </body>
    <geom type="plane" size="2 2 0.1"/>
  </worldbody>
</mujoco>
"""


class PhysicsGuardCleanupTest(unittest.TestCase):
    def test_divergence_restores_last_good_state(self):
        import cleanup_common as cc

        model = mujoco.MjModel.from_xml_string(XML)
        data = mujoco.MjData(model)
        guard = cc.PhysicsGuard(model, data, time_origin_s=0.0)
        guard.step(50)
        good_qpos, good_time = data.qpos.copy(), float(data.time)
        data.qfrc_applied[:] = 1e300
        with self.assertRaises(cc.PhysicsFailure) as caught:
            guard.step()
        record = caught.exception.record
        self.assertEqual(float(data.time), good_time)
        np.testing.assert_array_equal(data.qpos, good_qpos)
        self.assertEqual(record["kind"], "BADQACC")
        self.assertGreaterEqual(record["warnings"]["BADQACC"], 1)
        self.assertEqual(record["sim_time_s"], round(good_time, 6))
        self.assertEqual(record["joint"], "box_free")
        self.assertEqual(caught.exception.stop, "infra_error_physics")

    def test_the_runners_end_with_the_physics_stop(self):
        from unittest.mock import Mock, patch

        import cleanup_collab
        import cleanup_common as cc
        import cleanup_pair_qwen

        record = {"message": "physics failure"}
        for runner, class_name in ((cleanup_collab, "Collab"), (cleanup_pair_qwen, "PairQwen")):
            episode = Mock()
            episode.loop.side_effect = cc.PhysicsFailure(record)
            with self.subTest(runner=runner.__name__), patch.object(runner, class_name, return_value=episode):
                self.assertEqual(runner.run(Mock()), 1)
                self.assertEqual(episode.stop, cc.PhysicsFailure.stop)
                self.assertEqual(episode.error, record["message"])
                self.assertIs(episode.physics_failure, record)
                episode.finish.assert_called_once_with()
            text = Path(runner.__file__).read_text()
            self.assertIn('episode["physics_failure"] = self.physics_failure', text)
            self.assertNotIn("PhysicsCheckpoint(", text)


if __name__ == "__main__":
    unittest.main()
