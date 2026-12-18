"""A sauce wrist target must orient the bottle for its measured attachment."""

import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from cooke.human.human_skills import bottle_axis_steps


class SauceOrientationTest(unittest.TestCase):
    def test_upright_and_fallen_grasps_reach_requested_bottle_axis(self):
        world_to_human = Rotation.from_euler("z", 37, degrees=True).as_matrix()
        goal = np.array([0.0, -0.5, -np.sqrt(0.75)])
        for angles in ([0, 0, 25], [0, -90, 0], [90, 0, 0]):
            with self.subTest(bottle_euler=angles):
                bottle = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
                wrist = Rotation.from_euler("xyz", [23, 41, -17], degrees=True).as_matrix()
                relative = wrist.T @ bottle
                h = SimpleNamespace(
                    holding=lambda _: "l",
                    attached={"bottle": ("l", np.zeros(3), relative)},
                    _hand_pose=lambda _: (np.zeros(3), wrist),
                    wrist_rotation={"l": None},
                    frame=SimpleNamespace(
                        rotation=lambda r: world_to_human @ r,
                        world_rotation=lambda r: world_to_human.T @ r,
                        world_point=lambda p: world_to_human.T @ p,
                        point=lambda p: world_to_human @ p,
                    ),
                    body=SimpleNamespace(pinch=lambda _: np.array([0.4, 0.1, 1.1])),
                    natural=SimpleNamespace(grasp_frame=lambda side, point: (world_to_human, np.zeros(3))),
                )
                for direction in (goal, np.array([0.0, 0.0, 1.0])):
                    for step in bottle_axis_steps("bottle", direction):
                        command = step(h)["l"]
                        np.testing.assert_allclose(list(command.values()), [0.4, 0.1, 1.1])
                        wrist = world_to_human.T @ h.wrist_rotation["l"]
                    np.testing.assert_allclose((wrist @ relative)[:, 2], direction, atol=1e-12)

                h.wrist_rotation["l"] = None
                self.assertIsNone(bottle_axis_steps("bottle", goal, enough=lambda _: True)[0](h))
                np.testing.assert_allclose(h.wrist_rotation["l"], world_to_human @ wrist)


if __name__ == "__main__":
    unittest.main()
