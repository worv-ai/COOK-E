"""The experimental posture bounds must stay local to fruit motion scopes."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cooke.tasks.fruit_skewer import grasp_search
from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import motion_settings
from cooke.human.scripted_human import HumanFrame


class PalmApproachScopeTests(unittest.TestCase):
    def test_final_descent_refines_yaw_without_relaxing_reach_tolerance(self):
        self.check_descent_refinement(True)

    def test_final_descent_keeps_refusing_when_search_is_disabled(self):
        self.check_descent_refinement(False)

    def check_descent_refinement(self, enabled):
        h = SimpleNamespace(attached={"skewer_3": ("l",)}, grab_points={},
                            frame=SimpleNamespace(point=lambda p: p))
        scene = SimpleNamespace(pieces={"banana_4": "banana"}, skewers={"skewer_3"},
                                on=lambda name: [], body=lambda name: 0,
                                data=SimpleNamespace(xmat=np.eye(3).reshape(1, 9), xpos=np.zeros((1, 3))))
        info = {}

        def choose(*args, **kwargs):
            yaw = args[6][0]
            return np.array([yaw, 0., 0.]), np.eye(3), .5, .005, yaw

        def probe(h, side, point, rotation, closure, *, arm_out, **kwargs):
            arm_out.update(wrist_rotation=np.eye(3), pinch=point.copy(), joints={})
            return (.012 if point[0] == 0. else .002), 0.

        query = SimpleNamespace(gap=lambda *a, **k: .005, carried_body_gap=lambda *a, **k: .005)
        with patch.multiple(motion_settings, NATURAL_SELF_CLEARANCE=True, DESCENT_SEARCH=enabled), \
                patch.multiple(grasp_search, choose_pinch=choose, ik_probe=probe, set_grasp=lambda *a: None), \
                patch("cooke.tasks.fruit_skewer.grasp_clearance.PinchClearance", return_value=query), \
                patch("cooke.tasks.fruit_skewer.grasp_search.tracked_target", side_effect=lambda h, side, p: p):
            phases = fs.top_pick(scene, "banana_4", "r", info, pad_above=.006, yaws=(0.,), absolute=True)
            down = next(p["steps"][0] for p in phases if p.get("name", "").endswith(": straight down"))
            if enabled:
                down(h)
                self.assertEqual(info["execution_grasp_yaw_deg"], -5.)
                self.assertEqual(len(info["descent_probe"]["checks"]), 10)
                self.assertEqual(info["descent_probe"]["checks"][-1]["miss_mm"], 2.)
            else:
                with self.assertRaisesRegex(fs.sk.SkillError, "no reachable"):
                    down(h)
                self.assertEqual(len(info["descent_probe"]["checks"]), 9)

    def test_hybrid_pace_excludes_contact_phases_and_loaded_hands(self):
        h = SimpleNamespace(phase_name="pinch: directly above", natural_motion_pace=True,
                            precision_reach=False, body=SimpleNamespace(held={"l": "skewer_3", "r": None}))
        with patch.object(motion_settings, "HYBRID_PACE", True):
            self.assertTrue(fs.hybrid_transit(h, {"r": {"x": .2}}))
            self.assertFalse(fs.hybrid_transit(h, {"l": {"x": .2}}))
            h.precision_reach = True
            self.assertFalse(fs.hybrid_transit(h, {"r": {"x": .2}}))
            h.precision_reach = False
            for phase in ("pinch: straight down", "pinch: straight up", "turn toward the skewer", "align above"):
                h.phase_name = phase
                self.assertFalse(fs.hybrid_transit(h, {"r": {"x": .2}}))
        h.phase_name = "pinch: directly above"
        with patch.object(motion_settings, "HYBRID_PACE", False):
            self.assertFalse(fs.hybrid_transit(h, {"r": {"x": .2}}))

    def human(self):
        def limits(names):
            return np.full(len(names), -2.0), np.full(len(names), 2.0)

        return SimpleNamespace(body=SimpleNamespace(ik=SimpleNamespace(_limits=limits)), pose_relaxed=True)

    def test_bounds_cover_intermediate_backbend_and_sidebend(self):
        h = self.human()
        with patch.object(motion_settings, "PALM_APPROACH", True), fs._Pose(h):
            lo, hi = h.body.ik._limits(["torso_waist_pitch", "torso_waist_roll", "l_elbow_pitch"])
            np.testing.assert_allclose(lo[:2], np.radians([-8, -15]))
            np.testing.assert_allclose(hi[:2], np.radians([26, 15]))
            self.assertEqual((lo[2], hi[2]), (-2, 2))

    def test_nested_scope_and_exception_restore_original_solver(self):
        h = self.human()
        original = h.body.ik._limits
        with patch.object(motion_settings, "PALM_APPROACH", True):
            with self.assertRaisesRegex(RuntimeError, "trial"):
                with fs._Pose(h):
                    outer = h.body.ik._limits
                    with fs._Pose(h):
                        self.assertIsNot(h.body.ik._limits, outer)
                    self.assertIs(h.body.ik._limits, outer)
                    raise RuntimeError("trial")
        self.assertIs(h.body.ik._limits, original)

    def test_arm_bounds_remain_when_normal_pose_caps_are_relaxed(self):
        h = self.human()
        with patch.object(motion_settings, "PALM_APPROACH", True), fs._Pose(h):
            lo, hi = h.body.ik._limits(["l_shoulder_roll", "r_shoulder_roll", "l_wrist_pitch"])
            np.testing.assert_allclose(np.degrees(lo), [0, -40, -35])
            np.testing.assert_allclose(np.degrees(hi), [40, 0, 35])

    def test_disabled_flag_preserves_other_motion(self):
        h = self.human()
        original = h.body.ik._limits
        with patch.object(motion_settings, "PALM_APPROACH", False), fs._Pose(h):
            self.assertIs(h.body.ik._limits, original)

    def test_closer_stance_setting_restores_after_exception(self):
        from cooke.human import natural_human as nh
        old = nh.EDGE_GAP
        for gap in (.15, .10):
            with patch.object(motion_settings, "NATURAL_CLOSE_STANCE", True), patch.object(motion_settings, "CLOSE_STANCE_GAP_M", gap):
                with self.assertRaises(RuntimeError):
                    with fs._Pose(self.human()):
                        self.assertEqual(nh.EDGE_GAP, gap)
                        raise RuntimeError("failed candidate")
            self.assertEqual(nh.EDGE_GAP, old)

    def test_move_speed_limit_is_used_and_restored_after_failure(self):
        h = object.__new__(fs.FruitHuman)
        h.body = SimpleNamespace(ik=SimpleNamespace(max_step=2.0))
        h.smooth_grasp_motion, h.slow_approach = True, True

        def move(by, objects):
            self.assertAlmostEqual(h.body.ik.max_step, 0.8 * fs.sk.sh.IK_DT)
            raise RuntimeError("unreachable")

        with patch.object(h, "_move_skewer", move):
            with self.assertRaisesRegex(RuntimeError, "unreachable"):
                h._move({}, {})
        self.assertEqual(h.body.ik.max_step, 2.0)

    def test_unselected_motion_keeps_its_existing_speed(self):
        h = object.__new__(fs.FruitHuman)
        h.body = SimpleNamespace(ik=SimpleNamespace(max_step=2.0))
        h.smooth_grasp_motion = False
        with patch.object(h, "_move_skewer", lambda by, objects: h.body.ik.max_step):
            self.assertEqual(h._move({}, {}), 2.0)

    def test_faster_transit_keeps_precise_descent_cap(self):
        h = object.__new__(fs.FruitHuman)
        h.body = SimpleNamespace(ik=SimpleNamespace(max_step=2.0))
        h.smooth_grasp_motion = h.slow_approach = h.natural_motion_pace = True
        with patch.object(h, "_move_skewer", lambda by, objects: h.body.ik.max_step):
            h.precision_reach = False
            self.assertAlmostEqual(h._move({}, {}), 1.0 * fs.sk.sh.IK_DT)
            h.precision_reach = True
            self.assertAlmostEqual(h._move({}, {}), .8 * fs.sk.sh.IK_DT)
        self.assertEqual(h.body.ik.max_step, 2.0)


class WorkingPointTests(unittest.TestCase):
    def test_forward_waiting_point_turns_with_the_body_and_stays_at_modest_height(self):
        body_pose = np.eye(4)
        body_pose[:3, :3] = fs.yaw_rotation(90)
        h = SimpleNamespace(
            frame=SimpleNamespace(world_point=lambda p: np.asarray(p), world_rotation=lambda r: r),
            body=SimpleNamespace(T=body_pose, pinch=lambda side: np.array([1., 2., .9])),
            data=SimpleNamespace(xpos=np.array([[1., 2., .8]])),
            model=SimpleNamespace(body=lambda name: SimpleNamespace(id=0)),
        )
        scene = SimpleNamespace(worktop_z=lambda: .8)
        with patch.object(motion_settings, "NATURAL_PLAN", True):
            p = fs.ready_point(scene, "r", ahead_m=.30)(h)
        np.testing.assert_allclose(p, [1.26, 2.30, .8 + fs.hold_above()])

    def test_low_transit_shortens_fruit_path_but_preserves_holder_and_tall_items(self):
        scene = SimpleNamespace(pieces={"kiwi", "tall"}, worktop_z=lambda: .8,
                                top=lambda item: {"kiwi": .827, "tall": .96}[item])
        with patch.object(motion_settings, "NATURAL_LOW_TRANSIT", True):
            self.assertAlmostEqual(fs.fruit_transit_height(scene, "kiwi", 1.073), .92)
            self.assertAlmostEqual(fs.fruit_transit_height(scene, "tall", 1.073), 1.03)
            self.assertEqual(fs.fruit_transit_height(scene, "skewer_3", 1.073), 1.073)
        with patch.object(motion_settings, "NATURAL_LOW_TRANSIT", False):
            self.assertEqual(fs.fruit_transit_height(scene, "kiwi", 1.073), 1.073)
        with patch.object(motion_settings, "NATURAL_LOW_TRANSIT", True), patch.object(motion_settings, "TRANSIT_ABOVE_TABLE_M", .10):
            self.assertAlmostEqual(fs.fruit_transit_height(scene, "kiwi", 1.073), .90)
            self.assertAlmostEqual(fs.fruit_transit_height(scene, "tall", 1.073), 1.03)

    def test_working_point_follows_translation_and_turn_in_world(self):
        frame = HumanFrame((0.1, -0.2), 0.3, -0.9)
        home = np.array([0.0, 0.7, -np.pi / 2])
        current = home + [0.4, 0.06, np.pi / 2]
        h = SimpleNamespace(frame=frame, natural=SimpleNamespace(home=home, stance=lambda: current))
        point = frame.world_point([0.1, 0.4, 1.1])
        actual = fs.stance_relative_point(h, point)
        expected = frame.world_point([0.7, 0.86, 1.1])
        np.testing.assert_allclose(actual, expected)

    def test_home_stance_preserves_working_point(self):
        frame = HumanFrame((0.1, -0.2), 0.3, -0.9)
        home = np.array([0.0, 0.7, -np.pi / 2])
        h = SimpleNamespace(frame=frame, natural=SimpleNamespace(home=home, stance=lambda: home))
        p = np.array([0.4, 0.2, 0.1])
        np.testing.assert_allclose(fs.stance_relative_point(h, p), p)
        np.testing.assert_array_equal(p, [0.4, 0.2, 0.1])


if __name__ == "__main__":
    unittest.main()
