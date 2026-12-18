"""Opt-in fixed threading station and the practical contact verdict for the scripted fruit person."""

import os
import unittest
from unittest import mock

from scripts.run.fruit_skewer.piece_coverage import (PRACTICAL_DEPTH_MM, practical_class, serving_skewer_numbers,
                                                         share_models)
from cooke.tasks.fruit_skewer import skills as fs


class StationModeTests(unittest.TestCase):
    def test_station_is_opt_in(self):
        if os.environ.get("FRUIT_PERSON_THREAD_STATION") is None:
            self.assertFalse(fs.THREAD_STATION)

    def test_station_pose_default_and_override(self):
        with mock.patch.dict(os.environ, {"FRUIT_PERSON_STATION_POSE": ""}):
            self.assertEqual(fs.station_pose(), fs.STATION_POSE_DEFAULT)
        with mock.patch.dict(os.environ, {"FRUIT_PERSON_STATION_POSE": "0.4,0.1,0.2,-110,6"}):
            self.assertEqual(fs.station_pose(), (0.4, 0.1, 0.2, -110.0, 6.0))
            info = fs.station_info()
            self.assertEqual(info["stick_yaw_deg"], -110.0)
            self.assertEqual(info["handle_xy_home"], [0.4, 0.1])
        with mock.patch.dict(os.environ, {"FRUIT_PERSON_STATION_POSE": "bad,1"}):
            self.assertEqual(fs.station_pose(), fs.STATION_POSE_DEFAULT)

    def test_push_window_is_a_line_angle(self):
        with mock.patch.dict(os.environ, {"FRUIT_PERSON_STATION_PUSH_WINDOW": "-35,90"}):
            self.assertTrue(fs.station_push_ok(0.0))
            self.assertTrue(fs.station_push_ok(85.0))
            self.assertTrue(fs.station_push_ok(85.0 + 180.0))
            self.assertFalse(fs.station_push_ok(-78.0))
            self.assertFalse(fs.station_push_ok(-78.0 - 180.0))
        with mock.patch.dict(os.environ, {"FRUIT_PERSON_STATION_PUSH_WINDOW": "-20,20"}):
            self.assertFalse(fs.station_push_ok(45.0))
            self.assertTrue(fs.station_push_ok(-190.0))


    def test_park_offset_is_opt_in_and_body_relative(self):
        import numpy as np
        from types import SimpleNamespace

        frame = SimpleNamespace(world_rotation=lambda r: r)
        human = SimpleNamespace(natural=SimpleNamespace(home=(0.0, 0.0, 0.0)), frame=frame)
        with mock.patch.dict(os.environ, {"FRUIT_PERSON_STATION_PARK": ""}):
            self.assertIsNone(fs.station_park())
            np.testing.assert_allclose(fs.park_vector(human), np.zeros(3))
        with mock.patch.dict(os.environ, {"FRUIT_PERSON_STATION_PARK": "0.05,0,0.10"}):
            self.assertEqual(fs.station_park(), (0.05, 0.0, 0.10))
            np.testing.assert_allclose(fs.park_vector(human), [-0.05, 0.0, 0.10], atol=1e-12)
            human.natural.home = (0.0, 0.0, np.pi / 2)
            np.testing.assert_allclose(fs.park_vector(human), [0.0, -0.05, 0.10], atol=1e-12)
        with mock.patch.dict(os.environ, {"FRUIT_PERSON_STATION_PARK": "1,0,0"}):
            self.assertEqual(fs.station_park()[0], 0.15)

    def test_stick_turns_are_bounded(self):
        with mock.patch.dict(os.environ, {"FRUIT_PERSON_STATION_TURN_MAX_DEG": "0"}):
            self.assertEqual(fs.station_turns(), (0.0,))
        with mock.patch.dict(os.environ, {"FRUIT_PERSON_STATION_TURN_MAX_DEG": "15", "FRUIT_PERSON_STATION_PUSH_WINDOW": "-35,90"}):
            self.assertEqual(fs.station_turns(), (0.0, -15.0, 15.0))
            self.assertTrue(fs.station_push_ok_any(100.0))
            self.assertFalse(fs.station_push_ok_any(-60.0))


    def test_graze_allowance_covers_only_bowls_and_loose_fruit(self):
        from types import SimpleNamespace

        scene = SimpleNamespace(pieces={"kiwi_2": "kiwi"})
        prefix = fs.PREFIX
        self.assertTrue(fs.graze_allowed_body(scene, prefix + "bowl_kiwi"))
        self.assertTrue(fs.graze_allowed_body(scene, prefix + "kiwi_2"))
        for name in ("skewer_1", "holder_shared", "plate"):
            self.assertFalse(fs.graze_allowed_body(scene, prefix + name))
        self.assertFalse(fs.graze_allowed_body(scene, "yam_left_tip_left_pad"))
        self.assertFalse(fs.graze_allowed_body(scene, None))

    def test_bowl_gap_default_keeps_three_millimetres(self):
        with mock.patch.dict(os.environ, {"FRUIT_PERSON_STATION_BOWL_GAP_MM": "3"}):
            self.assertAlmostEqual(fs.station_bowl_gap_m(), .003)
        with mock.patch.dict(os.environ, {"FRUIT_PERSON_STATION_BOWL_GAP_MM": "-5"}):
            self.assertAlmostEqual(fs.station_bowl_gap_m(), -.001)


class ServingSkewerTests(unittest.TestCase):
    def test_default_and_opt_in_holder_skewers(self):
        with mock.patch.dict(os.environ, {"FRUIT_SERVING_SKEWERS": ""}):
            self.assertEqual(serving_skewer_numbers(), [1, 2, 3, 4])
        with mock.patch.dict(os.environ, {"FRUIT_SERVING_SKEWERS": "3,5,6,7"}):
            self.assertEqual(serving_skewer_numbers(), [3, 5, 6, 7])
        for bad in ("3,3,5,6", "1,2,3", "0,1,2,3", "1,2,3,9"):
            with mock.patch.dict(os.environ, {"FRUIT_SERVING_SKEWERS": bad}):
                with self.assertRaises(ValueError):
                    serving_skewer_numbers()


class SharedModelTests(unittest.TestCase):
    def test_identical_models_become_one_file(self):
        import tempfile
        from pathlib import Path

        root = Path(tempfile.mkdtemp())
        first, second = root / "a/states", root / "b/states"
        first.mkdir(parents=True)
        second.mkdir(parents=True)
        (first / "physics.mjb").write_bytes(b"model")
        (second / "physics.mjb").write_bytes(b"model")
        (second / "render.mjb").write_bytes(b"other")
        share_models(first, root / "shared")
        share_models(second, root / "shared")
        self.assertEqual(os.stat(first / "physics.mjb").st_ino, os.stat(second / "physics.mjb").st_ino)
        self.assertEqual((second / "render.mjb").read_bytes(), b"other")
        self.assertEqual(len(list((root / "shared").iterdir())), 2)


class PracticalContactTests(unittest.TestCase):
    def row(self, **kw):
        base = dict(human="R_index_tip", obstacle="prop_bowl_grape_green_ring_py", phase="GRIPPING", depth_mm=0.5,
                    robot_contact=False, hand_geom=True, object=None, carried=False, anatomical=False)
        base.update(kw)
        return base

    def test_robot_contact_is_always_a_violation(self):
        self.assertEqual(practical_class(self.row(robot_contact=True, depth_mm=0.01)), "violation:robot_contact")

    def test_deep_penetration_is_a_violation(self):
        self.assertEqual(practical_class(self.row(depth_mm=PRACTICAL_DEPTH_MM + .01)), "violation:deeper_than_3mm")
        self.assertTrue(practical_class(self.row(depth_mm=PRACTICAL_DEPTH_MM)).startswith("ignored"))

    def test_shallow_classes_are_ignored(self):
        self.assertEqual(practical_class(self.row()), "ignored:hand_graze_bowl_or_piece")
        self.assertEqual(practical_class(self.row(obstacle="prop_kiwi_2_plug", object="kiwi_2")),
                         "ignored:hand_graze_bowl_or_piece")
        self.assertEqual(practical_class(self.row(human="left_eef", obstacle="l_hand_yaw", anatomical=True)),
                         "ignored:same_hand_anatomical")
        self.assertEqual(practical_class(self.row(human="r_lower_arm_pitch", obstacle="prop_skewer_3_stick",
                                                  hand_geom=False, carried=True, depth_mm=2.0)),
                         "ignored:held_skewer_or_fruit_brush")
        self.assertEqual(practical_class(self.row(human="l_foot", obstacle="r_foot", hand_geom=False)),
                         "ignored:shallow_other")

    def test_own_skewer_deeper_than_threshold_still_fails(self):
        self.assertEqual(practical_class(self.row(hand_geom=False, carried=True, depth_mm=10.0)),
                         "violation:deeper_than_3mm")


if __name__ == "__main__":
    unittest.main()
