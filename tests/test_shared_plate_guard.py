"""The observed failure was contact with a parked arm, not a busy executor."""

import unittest
from types import SimpleNamespace as NS
import numpy as np
from cooke.human.shared_plate_guard import SharedPlateGuard


class SharedPlateGuardTest(unittest.TestCase):
    def test_parked_link_blocks_plate_but_not_independent_work(self):
        model = NS(ngeom=1, geom_bodyid=[0], geom_contype=[1], geom_conaffinity=[1], geom_rbound=[0.04])
        data = NS(geom_xpos=np.array([[0, 0, 0.1]]))
        executor = NS(model=model, data=data, busy=False, tracker=NS(body_arm=[0]))
        skills = NS(current=None, scene=NS(plate="plate", box=lambda _: ([-0.1, -0.1, 0], [0.1, 0.1, 0.02])))
        guard = SharedPlateGuard(skills, executor)
        self.assertIsNotNone(guard.human_reason("PlaceCheese_swiss"))
        self.assertIsNone(guard.human_reason("CutTomato"))
        self.assertIsNone(guard.robot_reason(data))
        skills.current = {"task": "PlaceCheese_swiss"}
        self.assertIsNotNone(guard.robot_reason(data))
        data.geom_xpos[:] = [1, 0, 0.1]
        executor.busy = True
        self.assertIsNone(guard.human_reason("PlaceCheese_swiss"))
        self.assertIsNone(guard.robot_reason(data))
