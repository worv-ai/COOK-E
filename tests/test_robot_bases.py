"""Robot start bases (``robots: {gr1: {base: {xy, yaw}}}``, robot_bases.py) and the layout editor's robot items."""

from pathlib import Path
import threading
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "assets/fourier/gr1_robosuite/scene_gr1.xml"


class FileTests(unittest.TestCase):
    def test_robots_section_takes_a_base_pose(self):
        from cooke.kitchen.scene_layout import robot_start_pose

        pose = robot_start_pose({"gr1": {"base": {"xy": [0, 0.9]}, "l_elbow_pitch": -0.5}}, "robots")
        self.assertEqual(pose, {"gr1": {"base": {"xy": [0.0, 0.9]}, "l_elbow_pitch": -0.5}})
        for bad in (
            {"ur5": {}},
            {"gr1": {"base": {"xy": [0, 0.9], "z": 1}}},
            {"gr1": {"base": {"yaw": 1}}},
            {"gr1": {"base": {"xy": [0]}}},
            {"gr1": {"l_elbow_pitch": "x"}},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                robot_start_pose(bad, "robots")


class _Controller:
    def __init__(self, model, data):
        self.mj_model, self.mj_data, self.episodes, self._stop_event = model, data, None, threading.Event()


if __name__ == "__main__":
    unittest.main()
