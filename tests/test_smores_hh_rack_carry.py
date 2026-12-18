"""H+H second person's PlaceOnRack carry on ingredient-mat: continuous native waypoint fits, no in-hand turn.

The robot-side rack grip lies ~0.4 m inside that person's table edge; from the folded carry posture the unbounded
waypoint fit jumped ~1 rad and the speed-capped interpolation turned the held rod's wrist 30 deg away and back.
skills.rack_carry_waypoint_trust_rad_by_side bounds each carry waypoint fit to one joint step for the
robot band only. No physics episode, no model call.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import numpy as np
import yaml

from cooke.human import human_retarget as hr
from cooke.tasks.smores.motion import continuous_waypoint_solve
from cooke.tasks.smores.task import FlatSkills

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = yaml.safe_load((ROOT / "configs/tasks/smores/engine/runtime.yaml").read_text())


class ContinuousWaypointSolveTest(unittest.TestCase):
    def test_zero_trust_keeps_the_native_solver(self):
        native = hr.least_squares
        with continuous_waypoint_solve(0.0):
            self.assertIs(hr.least_squares, native)
        self.assertIs(hr.least_squares, native)

    def test_fit_stays_within_one_step_of_its_start_and_ranges(self):
        native = hr.least_squares
        goal = np.array([1.0, -1.0, 0.02])

        def residual(q):
            return q - goal

        x0 = np.zeros(3)
        lo, hi = np.array([-2.0, -0.05, -2.0]), np.array([2.0, 2.0, 2.0])
        free = native(residual, x0, bounds=(lo, hi))
        self.assertGreater(np.max(np.abs(free.x - x0)), 0.9)
        with continuous_waypoint_solve(0.1):
            fit = hr.least_squares(residual, x0, bounds=(lo, hi))
        np.testing.assert_allclose(fit.x, [0.1, -0.05, 0.02], atol=1e-6)
        self.assertIs(hr.least_squares, native)

    def test_native_solver_is_restored_after_an_exception(self):
        native = hr.least_squares
        with self.assertRaises(RuntimeError):
            with continuous_waypoint_solve(0.1):
                raise RuntimeError("rejected plan")
        self.assertIs(hr.least_squares, native)


class RackCarryConfigTest(unittest.TestCase):
    def test_trust_region_only_for_the_robot_band(self):
        trust = RUNTIME["skills"]["rack_carry_waypoint_trust_rad_by_side"]
        self.assertEqual(trust, {"robot": 0.1})

    def test_second_person_places_again(self):
        place = RUNTIME["rack"].get("place_by_side") or {}
        self.assertNotEqual(place.get("robot"), [])

    def test_retained_grasp_bounds_unchanged(self):
        cfg = RUNTIME["skills"]["pair_rack_grasp_compliance"]
        self.assertEqual((cfg["max_reference_grasp_shift_m"], cfg["max_reference_rotation_deg"]), (0.035, 20.0))

    def test_pose_step_marks_only_requested_waypoints(self):
        hand = {"r": dict(x=0.0, y=0.0, z=0.0)}

        def object_to(skewer, target, object_rotation=None):
            return lambda h: {k: dict(v) for k, v in hand.items()}

        stub = NS(object_to=object_to)
        fn = lambda h: (np.zeros(3), np.eye(3))  # noqa: E731
        plain = FlatSkills.pose_step(stub, "robot_skewer_01", fn)(None)
        bounded = FlatSkills.pose_step(stub, "robot_skewer_01", fn, trust_rad=0.1)(None)
        self.assertNotIn("waypoint_trust_rad", plain["r"])
        self.assertEqual(bounded["r"]["waypoint_trust_rad"], 0.1)


if __name__ == "__main__":
    unittest.main()
