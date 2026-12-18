"""Retract-first Human put-down options (an H+R run, sim 147.79 s).

The recovered rod pointed across the plating board toward the Robot; both
authored options side-stepped with that heading and swept the Robot arm. The
search now also offers bounded retract-first routes: withdraw toward the own
body, turn level to the lane heading, then step and lower in the same lanes.
"""
from types import SimpleNamespace as NS
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from cooke.tasks.smores.discard_motion import (
    Box, CANDIDATE_GENERATION, DiscardMotion, RETRACT_CARRY_M, RETRACT_MAX_M,
)

ZONE = dict(center_xy_m=[.2775, -.49], size_xyz_m=[.145, .1, 0.], rod_axis_xy=[0., 1.],
            lanes_xy_m=[[.2475, -.49], [.3075, -.49]], rod_end_past_table_y_m=.11)
BASE = np.array([0., .008, 0.])
START = np.array([.668, .009, .113])
CURRENT = Rotation.from_euler("z", np.arctan2(.645, .761)).as_matrix()
ALONG_Y = Rotation.from_euler("z", np.pi/2).as_matrix()


def motion(occupied=()):
    m = DiscardMotion.__new__(DiscardMotion)
    m.used, m.temporary, m.drop_clearance_m, m.hand, m.task = set(), None, .012, "r", "ParkHeldSkewer"
    m.soft_wrist_goal = True
    m.grasp = ("r", np.array([.165, 0., 0.]), np.eye(3))
    m.binding = dict(actor="0")
    payload = [Box("rod", np.zeros(3), np.eye(3), np.array([.2, .0015, .0015]), "rod", 1),
               Box("food", np.zeros(3), np.eye(3), np.array([.01, .01, .01]), "food", 2)]

    def obstacle(pose, data=None, include_self=False, allow_support_contact=False):
        hit = any(np.linalg.norm(pose[0][:2]-np.asarray(xy)) < 1e-6 for xy in occupied)
        return "rod intersects parked rod" if hit else None
    m.scene = NS(payload=payload, last_blocker=None, obstacle=obstacle, landing=lambda pose: None, external=[])
    m.snapshot = lambda: (START.copy(), CURRENT.copy())
    m.zone = lambda: ZONE
    m.authored_rotation = lambda: ALONG_Y.copy()
    far = NS(rot=np.eye(3), half=np.array([.05, .05, .05]), local=lambda p: np.asarray(p)-[5., 5., 5.])
    human = NS(frame=NS(point=lambda p: np.asarray(p, float)),
               natural=NS(stance=lambda: np.array([0., .008, 0., 1.])))
    m.s = NS(data=NS(xpos=np.array([np.zeros(3), BASE]), qpos=np.zeros(4)),
             model=NS(body=lambda name: NS(id=1)), heat_zone=lambda: far, surface=0., human=human,
             lateral=lambda h, point: float(point[1]),
             stance_beside_home=lambda h, lateral: np.array([0., lateral, 0., 1.]), runtime=NS())
    return m


class RetractFirstPutdown(unittest.TestCase):
    def test_authored_options_first_then_retract_first_options(self):
        ids = [identifier for identifier, _ in motion().candidates()]
        self.assertEqual(ids[:2], ["procedure/0", "procedure/1"])
        derived = round(float(np.clip(np.linalg.norm(START[:2]-BASE[:2])-RETRACT_CARRY_M, .12, RETRACT_MAX_M)), 3)
        self.assertEqual(ids[2], f"retract/0/{derived:.3f}/authored")
        self.assertTrue(all(i.startswith(("procedure/", "retract/")) for i in ids))
        self.assertEqual(len(ids), len(set(ids)))

    def test_retract_turns_level_before_any_side_step_and_stays_bounded(self):
        for identifier, route in motion().candidates(families=("retract", "retract_wide")):
            withdraw = float(identifier.split("/")[2])
            self.assertLessEqual(withdraw, RETRACT_MAX_M+1e-9)
            step = next(k for k, action in enumerate(route) if "stance_goal" in action)
            turn = next(k for k, action in enumerate(route)
                        if "pose" in action and not np.allclose(action["pose"][1], CURRENT))
            self.assertLess(turn, step, identifier)
            point = route[turn]["pose"][0]
            self.assertAlmostEqual(float(np.linalg.norm(START[:2]-point[:2])), withdraw, places=6)
            self.assertLess(np.linalg.norm(point[:2]-BASE[:2]), np.linalg.norm(START[:2]-BASE[:2]))
            lay = route[-1]["pose"][0]
            self.assertTrue(route[-1].get("lower"))
            self.assertTrue(any(np.allclose(lay[:2], lane) for lane in ZONE["lanes_xy_m"]), identifier)

    def test_occupied_lane_is_skipped_without_a_preview(self):
        ids = [i for i, _ in motion(occupied=[ZONE["lanes_xy_m"][0]]).candidates()]
        self.assertFalse([i for i in ids if i.startswith("retract/0/")])
        self.assertTrue([i for i in ids if i.startswith("retract/1/")])
        self.assertEqual(ids[:2], ["procedure/0", "procedure/1"])

    def test_families_split_derived_and_wide_withdrawals(self):
        m = motion()
        derived = {i.split("/")[2] for i, _ in m.candidates(families=("retract",))}
        wide = {i.split("/")[2] for i, _ in m.candidates(families=("retract_wide",))}
        self.assertEqual(len(derived), 1)
        self.assertTrue(wide and not derived & wide)
        self.assertFalse([i for i, _ in m.candidates(families=("retract",), lane_limit=1) if "/1/" in i[:10]])

    def test_exhausted_scene_cache_key_carries_the_candidate_generation(self):
        m = motion()
        self.assertGreaterEqual(CANDIDATE_GENERATION, 2)
        self.assertIn(("candidates", CANDIDATE_GENERATION), m.signature())


if __name__ == "__main__":
    unittest.main()
