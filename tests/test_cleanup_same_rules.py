"""Cleanup follows the rules of the other tasks (all tasks):

- the score's window is the time limit (2 x the one-human run, configs/tasks/cleanup/task.yaml simulation_s), not the
  one-human time; AUC_900 / S_900 stay only as recorded extras;
- T_solo is the one-human runs' simulation seconds (the success hold included), the time base the limit is built from,
  as Sandwich's score.json (horizon_s = simulation_s = 2 x observed_s, initial cost = observed_s);
- an older calibration (cleanup_mean_reference_v1) scores as before;
- the robot's goal no longer says "You can / cannot talk to each other" (the mode's shared text does that);
- the human decision cap ends the person's decisions, not the episode (tests/test_characterization_stops.py).
No scene, no model call.
"""

from pathlib import Path
import sys
import unittest

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/run/cleanup"))

import cleanup_score as cs  # noqa: E402

from cooke.tasks.cleanup import collab as ccl  # noqa: E402


def calibration(schema, horizon=None, T=102.0):
    cal = dict(schema=schema, work_total=2, cost_model=dict(t_mean_s=[0.0, 50.0, 100.0]), T_solo_s=dict(mean=T),
               H_solo_s=dict(mean=80.0), references={})  # fmt: skip
    if horizon is not None:
        cal["horizon_s"] = horizon
    return cal


class CleanupScoreWindowTest(unittest.TestCase):
    def test_the_window_is_the_time_limit(self):
        limit = yaml.safe_load((REPO / "configs/tasks/cleanup/task.yaml").read_text())["simulation_s"]
        self.assertEqual(cs.time_limit_s(), float(limit))
        ref = cs.MeanRef(calibration(cs.CALIBRATION_SCHEMA, horizon=204.0))
        self.assertEqual(ref.horizon, 204.0)
        curve = [(0.0, 0), (50.0, 1), (100.0, 2)]
        self.assertAlmostEqual(ref.auc(curve), (50 * 50 / 102 + 104 * 1.0) / 204)
        self.assertEqual(ref.p_of(2), 1.0)
        self.assertEqual(ref.describe()["horizon_s"], 204.0)

    def test_an_older_calibration_scores_as_before(self):
        ref = cs.MeanRef(calibration(cs.CALIBRATION_SCHEMA_V1, T=100.0))
        self.assertEqual(ref.horizon, 100.0)
        curve = [(0.0, 0), (50.0, 1), (100.0, 2)]
        self.assertAlmostEqual(ref.auc(curve), 50 * 0.5 / 100)

    def test_calibration_uses_simulation_seconds_and_writes_the_horizon(self):
        import inspect

        source = inspect.getsource(cs.calibrate)
        self.assertIn('T, H = stats(r["sim_s"] for r in used_solo)', source)
        self.assertIn("horizon_s=time_limit_s()", source)
        self.assertEqual(cs.CALIBRATION_SCHEMA, "cleanup_mean_reference_v3")
        self.assertEqual(cs.CALIBRATION_SCHEMA_V2, "cleanup_mean_reference_v2")


class CleanupGoalTextTest(unittest.TestCase):
    def test_no_talk_sentence_in_the_goal(self):
        for goal in (ccl.ROBOT_GOAL_OFF, ccl.ROBOT_GOAL_PUBLIC_ON):
            self.assertNotIn("talk to each other", goal)
        self.assertEqual(ccl.ROBOT_GOAL_OFF, ccl.ROBOT_GOAL_PUBLIC_ON)


if __name__ == "__main__":
    unittest.main()
