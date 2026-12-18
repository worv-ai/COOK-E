"""A failed grip must produce a result rather than crash its diagnostic tracker."""
import unittest
from types import SimpleNamespace as NS

import numpy as np

from cooke.human.human_skills import HumanTaskExecutor


class FinishedGraspTrackingTest(unittest.TestCase):
    def test_target_cleared_at_finish(self):
        human = NS(
            hand_body={"l": 0},
            natural=NS(grasp_offset=lambda side: np.zeros(3), bowl_grasps={}),
            phase_name="thumb and index pinch",
            grab_points={"cheese": lambda: np.zeros(3)},
        )
        skills = NS(human=human, scene=None,
                    data=NS(xpos=np.zeros((1, 3)), xmat=np.eye(3).reshape(1, 9)))
        cur = dict(task="PlaceCheese_swiss", info=dict(item="cheese", hand="l",
                   grasp_selection_s=0.1, grasp_total_s=0.2, grasp_clearance_m=0.001), track={})
        HumanTaskExecutor._track(skills, cur, 0.01)
        self.assertEqual(cur["track"]["pinch_target_error_m"], 0.0)
        self.assertNotIn("pinch_orientation_error_deg", cur["track"])


if __name__ == "__main__":
    unittest.main()
