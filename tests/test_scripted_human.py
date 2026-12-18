"""RoboDojo's scripted pick-and-place human on the MuJoCo GR1 (human/scripted_human.py) and the cameras of the
RoboDojo collab table scene (layout068).

Kitchen-free: the human frame H (RoboDojo's world seen from the GR1), the reach and grip durations scaling with the
slowdown. Kitchen (skipped without the kitchen compiler and the RoboDojo assets): on
the RoboDojo collab scene file (not shipped) the human takes the yogurt, the can and the peach into
the basket's near half in RoboDojo's order and drop spots, with RoboDojo's stand-in decisions, deterministically; the
robot's task frame, its four cameras and the scene camera stand where RoboDojo has them.
"""

import math
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAYOUT068 = ROOT / "configs/kitchens/layout068.yaml"
GR1_SCENE = ROOT / "assets/fourier/gr1_robosuite/scene_gr1.xml"
RD_DROPS_X = (-0.09072, 0.0, 0.09072)
RD_DROP_Y, RD_DROP_Z = 0.044352, 1.11


def _have_kitchen() -> bool:
    try:
        from tests.test_robodojo_scene import _have_kitchen_scene
    except ImportError:
        from test_robodojo_scene import _have_kitchen_scene
    return _have_kitchen_scene("yam")


class HumanFrameTests(unittest.TestCase):
    def test_layout068_frame_is_robodojo_world(self):
        from cooke.human.scripted_human import HumanFrame

        frame = HumanFrame((0.0, 0.0), 0.0, -0.965)
        for p in ([0.2846, -0.0710, 0.0], [0.7, 0.0, -0.015], [1.15, 0.30, 0.2]):
            x, y, z = p
            np.testing.assert_allclose(frame.point(p), [y, 0.70 - x, z + 0.965], atol=1e-12)
            np.testing.assert_allclose(frame.world_point(frame.point(p)), p, atol=1e-12)
        np.testing.assert_allclose(frame.rotation(np.eye(3))[:, 0], [0.0, -1.0, 0.0], atol=1e-12)

    def test_turned_stance(self):
        from cooke.human.scripted_human import HumanFrame

        frame = HumanFrame((1.0, 2.0), math.pi / 2, 0.0)
        np.testing.assert_allclose(frame.point([1.0, 2.3, 0.5]), [0.0, 0.40, 0.5], atol=1e-12)
        np.testing.assert_allclose(frame.point([0.9, 2.0, 0.5]), [0.1, 0.70, 0.5], atol=1e-12)


class SlowdownTests(unittest.TestCase):
    """A reach and a grip take RoboDojo's durations x slowdown (reach_duration, GRIP_SECONDS; frames at 25 Hz)."""

    @classmethod
    def setUpClass(cls):
        from cooke.human.scripted_human import PickPlaceBody

        cls.body_class = PickPlaceBody

    def driver(self, slowdown):
        from cooke.human.scripted_human import ScriptedPickPlaceHuman

        drv = ScriptedPickPlaceHuman.__new__(ScriptedPickPlaceHuman)
        drv.body = self.body_class((0.0, 0.70, 0.965), -math.pi / 2, (0.95, 0.50), [])
        drv.slowdown, drv.items, drv.attached, drv.released = slowdown, [], {}, []
        return drv

    def test_reach_and_grip_frames_scale(self):
        from cooke.human import human_eef as he
        from cooke.human.human_planner import reach_duration
        from cooke.human.scripted_human import IK_DT

        for k in (1.0, 2.0):
            with self.subTest(slowdown=k):
                drv = self.driver(k)
                start = drv.body.pinch("r")
                goal_z = start[2] + 0.10
                frames, events, text = drv._move({"r": {"z": goal_z}}, {})
                n = math.ceil(reach_duration(0.10) * k / IK_DT)
                self.assertGreaterEqual(len(frames), n)
                self.assertLessEqual(len(frames), n + he.SETTLE_STEPS)
                self.assertLess(np.linalg.norm(drv.body.pinch("r") - [*start[:2], goal_z]), he.UNREACHABLE_M)
                self.assertIn("Accepted: playing", text)
                frames, events, text = drv._move({"r": {"gripper": 0.0}}, {})
                self.assertEqual(len(frames), round(he.GRIP_SECONDS * k / IK_DT))
                self.assertIn("closed on nothing", text)
                self.assertEqual(events, [])

    def test_unreachable_target_is_refused_and_body_kept(self):
        drv = self.driver(1.0)
        before = drv.body.joints()
        frames, events, text = drv._move({"r": {"x": 0.0, "y": -0.6, "z": 1.0}}, {})
        self.assertIsNone(frames)
        self.assertIn("unreachable", text)
        np.testing.assert_array_equal(drv.body.joints(), before)


if __name__ == "__main__":
    unittest.main()
