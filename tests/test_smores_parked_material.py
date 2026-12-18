"""S'mores take-off / park loop (from review of H-R and VLA runs): a robot chocolate or cracker the person
parked on his own mat is out of its supply tray, so misplaced_exposed_materials kept offering TakeOffSmoresLayer
("physical_obstruction") for it and an idle person lifted and parked it again, up to 9 times. Rules under test
(smores.repair.remember_parked_material / parked_here): after his ParkHeldMaterial it is not offered as an obstruction
from that very pose; once it moves 1 cm it is judged afresh; other offers (native pose defects) are unchanged."""

from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from cooke.tasks.smores import repair as sr  # noqa: E402

OBSTRUCTION = dict(item="robot_chocolate_03", recovery_role="physical_obstruction")


def runtime(xyz=(0.2, -0.3, 0.8)):
    where = {"robot_chocolate_03": np.array(xyz, float)}
    return NS(pos=lambda name: where[name].copy()), where


class ParkedMaterial(unittest.TestCase):
    def test_nothing_parked_nothing_changes(self):
        rt, _ = runtime()
        self.assertFalse(sr.parked_here(rt, "robot_chocolate_03", OBSTRUCTION))

    def test_parked_piece_is_not_offered_again_from_that_pose(self):
        rt, _ = runtime()
        sr.remember_parked_material(rt, "robot_chocolate_03")
        self.assertTrue(sr.parked_here(rt, "robot_chocolate_03", OBSTRUCTION))
        self.assertTrue(sr.parked_here(rt, "robot_chocolate_03", OBSTRUCTION))

    def test_a_small_settle_keeps_it_parked(self):
        rt, where = runtime()
        sr.remember_parked_material(rt, "robot_chocolate_03")
        where["robot_chocolate_03"] += [0.004, 0.0, -0.002]
        self.assertTrue(sr.parked_here(rt, "robot_chocolate_03", OBSTRUCTION))

    def test_once_it_moves_it_is_judged_afresh(self):
        rt, where = runtime()
        sr.remember_parked_material(rt, "robot_chocolate_03")
        where["robot_chocolate_03"] += [0.03, 0.0, 0.0]
        self.assertFalse(sr.parked_here(rt, "robot_chocolate_03", OBSTRUCTION))
        self.assertNotIn("robot_chocolate_03", rt.parked_material_poses)
        where["robot_chocolate_03"] -= [0.03, 0.0, 0.0]
        self.assertFalse(sr.parked_here(rt, "robot_chocolate_03", OBSTRUCTION))

    def test_other_take_off_offers_are_unchanged(self):
        rt, _ = runtime()
        sr.remember_parked_material(rt, "robot_chocolate_03")
        defect = dict(item="robot_chocolate_03", recovery_role="native_pose_defect")
        self.assertFalse(sr.parked_here(rt, "robot_chocolate_03", defect))
        self.assertTrue(sr.parked_here(rt, "robot_chocolate_03", OBSTRUCTION))

    def test_complete_records_an_ordinary_park_only(self):
        """RepairRuntime.complete calls remember_parked_material for an ordinary ParkHeldMaterial and keeps
        lift_refused_poses for a let-go in place (checked in the source, as complete needs the full runtime)."""
        import inspect

        src = inspect.getsource(sr.RepairRuntime.complete)
        branch = src[src.index('elif task in ("TakeOffSmoresLayer", "ParkHeldMaterial")'):]
        branch = branch[: branch.index('elif binding.get("release_in_place")')]
        self.assertIn('if task == "ParkHeldMaterial"', branch)
        self.assertLess(branch.index("lift_refused_poses"), branch.index("remember_parked_material(self, name)"))
        self.assertIn("else:\n                    remember_parked_material(self, name)", branch)


if __name__ == "__main__":
    unittest.main()
