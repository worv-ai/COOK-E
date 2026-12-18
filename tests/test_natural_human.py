"""The opt-in natural scripted human (human/natural_human.py, ``human_style: natural``).

Kitchen-free: the style switch, the arm choice, the grasp kind per item shape, the hand frames (thumb never down),
the stance-step planner's bounds and speed. Kitchen (skipped without the kitchen compiler and RoboDojo assets): on
RoboDojo's collab table the natural human still puts all its items in the basket, uses both arms, steps (with
footsteps) and comes back to its stance; the default human is untouched (``natural`` stays None).
"""

import math
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from cooke.human import natural_human as nh


HOME = np.array([0.0, 0.70, -math.pi / 2])


class FootSwingClearanceTests(unittest.TestCase):
    def test_only_swinging_foot_moves_outward_in_its_heading(self):
        from cooke.human.human_retarget import STEP_LIFT

        feet = {s: np.array([[0., 0., z, -math.pi/2] for z in [0., STEP_LIFT, 0.]]) for s in "lr"}
        original = {s: p.copy() for s, p in feet.items()}
        result = nh.outward_foot_swing(feet, .02)
        for side, sign in (("l", 1.), ("r", -1.)):
            np.testing.assert_array_equal(result[side][[0, 2]], original[side][[0, 2]])
            np.testing.assert_allclose(result[side][1, :2], [sign*.02, 0.], atol=1e-12)
            np.testing.assert_array_equal(result[side][:, 2:], original[side][:, 2:])
            np.testing.assert_array_equal(feet[side], original[side])

    def test_zero_clearance_preserves_entire_path(self):
        feet = {s: np.array([[.1, .2, z, 0.] for z in [0., .01, 0.]]) for s in "lr"}
        for side, result in nh.outward_foot_swing(feet, 0.).items():
            np.testing.assert_array_equal(result, feet[side])


class StyleTests(unittest.TestCase):
    def test_default_and_sections(self):
        with mock.patch.dict(os.environ, {nh.ENV_STYLE: ""}):
            self.assertEqual(nh.style_of({}), "default")
            self.assertEqual(nh.style_of({"task": {"kind": "habit"}}), "default")
            self.assertEqual(nh.style_of({"task": {"human_style": "natural"}}), "natural")
            self.assertEqual(nh.style_of({"task": {}, "probe": {"human_style": "natural"}}), "natural")
            with self.assertRaises(ValueError):
                nh.style_of({"task": {"human_style": "wobbly"}})

    def test_environment_overrides(self):
        with mock.patch.dict(os.environ, {nh.ENV_STYLE: "natural"}):
            self.assertEqual(nh.style_of({"task": {}}), "natural")
        with mock.patch.dict(os.environ, {nh.ENV_STYLE: "default"}):
            self.assertEqual(nh.style_of({"task": {"human_style": "natural"}}), "default")

    def test_apply_style_sets_only_the_style(self):
        class Driver:
            style, natural = "default", None

        with mock.patch.dict(os.environ, {nh.ENV_STYLE: ""}):
            d = nh.apply_style(Driver(), {"task": {}})
            self.assertEqual((d.style, d.natural), ("default", None))
            d = nh.apply_style(Driver(), {"task": {"human_style": "natural"}})
            self.assertEqual((d.style, d.natural), ("natural", None))

    def test_scripted_human_default_hooks_are_off(self):
        from cooke.human.scripted_human import PickPlaceBody, ScriptedPickPlaceHuman

        self.assertEqual(ScriptedPickPlaceHuman.style, "default")
        self.assertIsNone(ScriptedPickPlaceHuman.natural)
        body = PickPlaceBody((0.0, 0.70, 0.965), -math.pi / 2, (0.95, 0.50), [])
        self.assertIsNone(body.grasp_frame)
        self.assertIsNone(body.finger_pose)
        self.assertIsNone(body.grasp_offset)
        self.assertEqual(body._fingers("r"), body.closure["r"])


class ArmChoiceTests(unittest.TestCase):
    def test_item_side(self):
        self.assertEqual(nh.choose_side(0.25), "l")
        self.assertEqual(nh.choose_side(-0.25), "r")
        self.assertEqual(nh.choose_side(0.25, container_lateral=-0.3), "l")

    def test_midline_goes_to_the_container_side_then_the_previous_hand(self):
        self.assertEqual(nh.choose_side(0.0, container_lateral=0.2), "l")
        self.assertEqual(nh.choose_side(0.03, container_lateral=-0.2), "r")
        self.assertEqual(nh.choose_side(0.0, container_lateral=0.0, previous="l"), "l")
        self.assertEqual(nh.choose_side(0.0), "r")


class GraspTests(unittest.TestCase):
    def test_top_descent_retains_object_xy_after_hover_residual(self):
        target = np.array([0.43, 0.02, 1.04])
        motion = SimpleNamespace(
            body=SimpleNamespace(held={"l": None}, pinch=lambda side: target + [0.018, 0, 0.08]),
            kind={"l": "top"},
            classify=lambda *args, **kwargs: None,
        )
        command = nh.NaturalMotion._targets_for(motion, "l", "left", "item", {"item": target}, [])
        self.assertEqual(command, dict(left_x=0.43, left_y=0.02, left_z=1.04))

    def test_kinds(self):
        self.assertEqual(nh.grasp_kind((0.10, 0.10, 0.008)), "flat")
        self.assertEqual(nh.grasp_kind((0.066, 0.066, 0.12)), "side")
        self.assertEqual(nh.grasp_kind((0.07, 0.07, 0.07)), "top")
        self.assertEqual(nh.grasp_kind((0.089, 0.087, 0.09), "can obj/can_01"), "side")
        self.assertEqual(nh.grasp_kind((0.089, 0.087, 0.09), "scanner"), "top")
        self.assertEqual(nh.grasp_kind((0.20, 0.20, 0.25), "big cup"), "top")

    def test_top_pinch_palm_down_thumb_inner_not_down(self):
        for side in ("l", "r"):
            for reach in ([0.0, -1.0], [0.4, -1.0], [-0.4, -1.0]):
                with self.subTest(side=side, reach=reach):
                    R = nh.top_frame(side, reach)
                    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9)
                    self.assertAlmostEqual(np.linalg.det(R), 1.0, places=9)
                    palm, fingers = -R[:, 0], -R[:, 2]
                    thumb = R[:, 1] if side == "r" else -R[:, 1]
                    self.assertLess(palm[2], -0.5)
                    self.assertLess(fingers[2], -0.5)
                    self.assertGreater(float(fingers[:2] @ np.asarray(reach) / np.linalg.norm(reach)), 0.5)
                    medial = nh.left_of(reach) * (1.0 if side == "r" else -1.0)
                    self.assertGreater(float(thumb @ medial), 0.8)
                    self.assertGreaterEqual(thumb[2], 0.0)

    def test_side_grasp_thumb_up_palm_toward_item(self):
        t = math.radians(40.0)
        for side, mirror in (("l", 1.0), ("r", -1.0)):
            handle = np.array([0.0, mirror * math.cos(t), math.sin(t)])
            for reach in ([0.0, -1.0], [0.5, -1.0]):
                with self.subTest(side=side, reach=reach):
                    R = nh.side_frame(side, reach, handle)
                    self.assertAlmostEqual(np.linalg.det(R), 1.0, places=9)
                    np.testing.assert_allclose(R @ handle, [0.0, 0.0, -1.0], atol=1e-9)
                    thumb = R[:, 1] if side == "r" else -R[:, 1]
                    self.assertGreater(thumb[2], 0.5)
                    palm = -R[:, 0]
                    np.testing.assert_allclose(palm, nh.side_palm(side, reach), atol=1e-9)
                    self.assertGreater(float(palm[:2] @ np.asarray(reach) / np.linalg.norm(reach)), 0.5)


class StanceTests(unittest.TestCase):
    def test_central_target_needs_no_step(self):
        self.assertIsNone(nh.plan_stance([-0.12, 0.30, 1.0], "r", HOME, HOME))
        self.assertIsNone(nh.plan_stance([0.13, 0.35, 1.0], "l", HOME, HOME))

    def test_far_side_target_steps_toward_it_within_bounds(self):
        for side, x in (("r", -0.45), ("l", 0.45), ("r", -1.5), ("l", 1.5)):
            with self.subTest(side=side, x=x):
                stance = nh.plan_stance([x, 0.10, 1.0], side, HOME, HOME)
                self.assertIsNotNone(stance)
                self.assertEqual(np.sign(stance[0]), np.sign(x))
                self.assertLessEqual(abs(stance[0] - HOME[0]), nh.MAX_STEP + 1e-9)
                self.assertGreaterEqual(stance[1], HOME[1] - 1e-9)
                self.assertLessEqual(abs(stance[2] - HOME[2]), nh.MAX_TURN + 1e-9)
                self.assertGreater((stance[2] - HOME[2]) * np.sign(x), 0.0)

    def test_steps_back_home_and_no_fidget(self):
        stepped = np.array([-0.15, 0.70, HOME[2]])
        back = nh.plan_stance([-0.12, 0.30, 1.0], "r", HOME, stepped)
        np.testing.assert_allclose(back[:2], HOME[:2], atol=1e-9)
        tiny = np.array([-0.01, 0.70, HOME[2]])
        self.assertIsNone(nh.plan_stance([-0.12, 0.30, 1.0], "r", HOME, tiny))

    def test_blocked_stance_is_shrunk_or_refused(self):
        free = nh.plan_stance([-0.45, 0.10, 1.0], "r", HOME, HOME)
        half = nh.plan_stance([-0.45, 0.10, 1.0], "r", HOME, HOME, ok=lambda s: s[0] > -0.15)
        self.assertGreater(half[0], -0.15)
        self.assertLess(abs(half[0]), abs(free[0]))
        self.assertIsNone(nh.plan_stance([-0.45, 0.10, 1.0], "r", HOME, HOME, ok=lambda s: False))

    def test_step_speed_is_human(self):
        for distance in (0.03, 0.10, 0.20, 0.30):
            for slowdown in (1.0, 2.0):
                n = nh.step_frames(distance, 0.1, slowdown, 0.04)
                s = nh.min_jerk(n + 1)
                peak = float(np.max(np.diff(s))) * distance / 0.04
                self.assertLessEqual(peak, nh.MAX_SPEED / slowdown + 1e-6)
                self.assertGreaterEqual(n * 0.04, nh.MIN_STEP_S * slowdown - 1e-9)

    def test_failed_reach_replans_same_goal_and_rolls_back_rejected_poses(self):
        for accepted in (True, False):
            with self.subTest(accepted=accepted):
                motion = object.__new__(nh.NaturalMotion)
                motion.body = mock.Mock()
                motion.body.save.return_value = "original body"
                motion.stance = lambda: HOME.copy()
                motion.set_stance = mock.Mock()
                motion.d = SimpleNamespace(stance_goal=None, _emit=mock.Mock())
                motion.kind = {"l": "side"}
                motion.pending = None
                motion.reach_stances = mock.Mock(return_value=[HOME + np.array([0.1, 0, 0])])
                command = {"l": {"x": 0.4, "y": 0.1, "z": 1.0}}
                calls = []

                def plan(by_hand, objects, *, stance_override=None):
                    self.assertEqual(by_hand, command)
                    self.assertEqual(motion.kind, {"l": "side"})
                    calls.append(stance_override)
                    motion.kind["l"] = "top"
                    motion.reach_failure = {"targets": {"l": [0.4, 0.1, 1.0]}}
                    if stance_override is not None and accepted:
                        motion.pending = "valid footsteps"
                        return ["valid joints"], [], "accepted"
                    motion.pending = "rejected footsteps"
                    return None, None, "unreachable"

                motion._move = plan
                with mock.patch.object(nh.mujoco, "mj_kinematics"):
                    result = motion.move(command, {})
                self.assertEqual(len(calls), 2)
                motion.body.restore.assert_called_with("original body")
                if accepted:
                    self.assertEqual(result[0], ["valid joints"])
                    self.assertEqual(motion.pending, "valid footsteps")
                    self.assertIsNone(motion.reach_failure)
                else:
                    self.assertIsNone(result[0])
                    self.assertIsNone(motion.pending)
                    self.assertEqual(motion.kind, {"l": "side"})
                    self.assertEqual(motion.reach_failure["attempts"], 2)

    def test_home_anchor_does_not_change_with_task_step_size(self):
        motion = object.__new__(nh.NaturalMotion)
        motion.home = HOME.copy()
        for step in (0.15, 0.20, 0.35):
            with self.subTest(step=step), mock.patch.object(nh, "MAX_STEP", step):
                self.assertTrue(motion.near_home(HOME + [0.212, 0.0, 0.0]))
                self.assertFalse(motion.near_home(HOME + [0.30, 0.0, 0.0]))

    def test_failed_reach_can_search_from_a_distant_stance(self):
        motion = object.__new__(nh.NaturalMotion)
        motion.home = np.r_[HOME, 0.965]
        motion.body = SimpleNamespace(pinch=lambda _side: np.array([0.6, 0.5, 1.1]))
        motion.stance_ok = lambda _pose: True
        start = motion.home + np.array([0.63, 0.0, 0.0, 0.0])
        self.assertFalse(motion.near_home(start))
        candidates = motion.reach_stances({"l": np.array([0.0, 0.1, 1.1])}, start)
        self.assertTrue(candidates)
        for candidate in candidates:
            self.assertLessEqual(np.linalg.norm(candidate[:2] - start[:2]), 2 * nh.MAX_STEP + 1e-9)


class ReturnTests(unittest.TestCase):
    def test_withdraw_only_uncleared_empty_hand(self):
        from cooke.human.scripted_human import ScriptedPickPlaceHuman, EDGE_CLEARANCE

        human = ScriptedPickPlaceHuman.__new__(ScriptedPickPlaceHuman)
        human.body = SimpleNamespace(
            table=(0.95, 0.50),
            held={"l": "bread", "r": None},
            engaged={"l": np.zeros(3), "r": np.zeros(3)},
            pinch=lambda side: np.array([0.2, 0.4, 1.2]),
        )
        human.objects_h = lambda: {}
        human.hold_stance = False
        human.stance_goal = "previous goal"
        human._emit = mock.Mock()
        calls = []
        points = {s: np.array([0.2, 0.4, 1.2]) for s in "lr"}
        human.body.pinch = lambda side: points[side].copy()

        def move(goals, objects):
            self.assertFalse(human.hold_stance)
            self.assertIsNone(human.stance_goal)
            calls.append(goals)
            for side, goal in goals.items():
                points[side] = np.array([goal[k] for k in "xyz"])
            return ["checked frame"], [], "accepted"

        human._move = move
        self.assertEqual(human._retract_frames(), ["checked frame"])
        self.assertEqual(
            calls,
            [
                {
                    "r": {
                        "x": 0.2,
                        "y": 0.50 + EDGE_CLEARANCE + 0.02,
                        "z": 1.2,
                        "clearance": (0.50 + EDGE_CLEARANCE + 0.02, 0.95 + EDGE_CLEARANCE + 0.02),
                    },
                    "l": {"x": 0.2, "y": 0.4, "z": 1.2},
                }
            ],
        )
        self.assertIsNone(human.body.engaged["r"])
        self.assertEqual(human.body.held["l"], "bread")
        self.assertFalse(human.hold_stance)
        self.assertEqual(human.stance_goal, "previous goal")
        self.assertEqual(human._retract_frames(), [])
        self.assertEqual(len(calls), 1)

    def test_withdrawal_preserves_the_already_clear_other_empty_hand(self):
        from cooke.human.scripted_human import ScriptedPickPlaceHuman

        human = ScriptedPickPlaceHuman.__new__(ScriptedPickPlaceHuman)
        points = {"l": np.array([0.15, 0.7, 0.75]), "r": np.array([-0.15, 0.4, 1.1])}
        human.body = SimpleNamespace(
            table=(0.95, 0.50),
            held={"l": None, "r": None},
            engaged={"l": None, "r": np.zeros(3)},
            pinch=lambda side: points[side].copy(),
        )
        human.objects_h = lambda: {}
        human._emit = mock.Mock()
        human._move = mock.Mock(return_value=(["checked frame"], [], "accepted"))
        self.assertEqual(human._retract_frames(), ["checked frame"])
        goals = human._move.call_args[0][0]
        self.assertIn("clearance", goals["r"])
        self.assertNotIn("clearance", goals["l"])
        np.testing.assert_array_equal([goals["l"][k] for k in "xyz"], points["l"])

    def test_rejected_withdrawal_is_distinct_from_already_clear(self):
        from cooke.human.scripted_human import ScriptedPickPlaceHuman

        human = ScriptedPickPlaceHuman.__new__(ScriptedPickPlaceHuman)
        human.body = SimpleNamespace(
            table=(0.95, 0.50),
            held={"l": None, "r": None},
            engaged={"l": None, "r": np.zeros(3)},
            pinch=lambda side: np.array([0.2, 0.8, 1.0]),
        )
        human._move = mock.Mock(return_value=(None, None, "blocked"))
        self.assertEqual(human._retract_frames(), [])
        human._move.assert_not_called()
        human.body.engaged["r"] = np.zeros(3)
        human.body.pinch = lambda side: np.array([0.2, 0.4, 1.0])
        human.objects_h = lambda: {}
        human._emit = mock.Mock()
        self.assertIsNone(human._retract_frames())
        human._emit.assert_called_once_with("withdraw_blocked", reason="blocked")
        with mock.patch.object(ScriptedPickPlaceHuman, "block") as block:
            human._play(1.0, None, [], "returning")
        block.assert_called_once_with(human, "empty-hand withdrawal could not be planned", 1.0)
        self.assertEqual(human.failed, "empty-hand withdrawal could not be planned")

    def test_block_cleared_engagement_does_not_hide_extended_empty_hand(self):
        from cooke.human.scripted_human import ScriptedPickPlaceHuman, EDGE_CLEARANCE

        human = ScriptedPickPlaceHuman.__new__(ScriptedPickPlaceHuman)
        human.body = SimpleNamespace(
            table=(0.95, 0.50),
            held={"l": None, "r": None},
            engaged={"l": None, "r": None},
            pinch=lambda side: np.array([0.2, 0.1 if side == "l" else 0.8, 1.1]),
        )
        self.assertEqual(
            human.withdraw_targets(),
            {
                "l": {
                    "x": 0.2,
                    "y": 0.50 + EDGE_CLEARANCE + 0.02,
                    "z": 1.1,
                    "clearance": (0.50 + EDGE_CLEARANCE + 0.02, 0.95 + EDGE_CLEARANCE + 0.02),
                }
            },
        )

    def test_clearance_accepts_free_lateral_and_height_but_not_inside_table(self):
        from cooke.human.scripted_human import position_error

        goal = np.array([0.2, 0.63, 1.3])
        axes = dict(clearance=(0.63, 1.08))
        self.assertEqual(position_error(np.array([0.0, 0.7, 1.1]), goal, axes), 0.0)
        self.assertAlmostEqual(position_error(np.array([0.0, 0.5, 1.1]), goal, axes), 0.13)
        self.assertGreater(position_error(np.array([0.0, 0.7, 1.0]), goal, axes), 0.07)
        self.assertGreater(position_error(np.array([0.0, 0.7, 1.1]), goal, {}), 0.2)

    def test_return_waits_for_measured_clearance_and_reports_tracking_failure(self):
        from cooke.human.scripted_human import ScriptedPickPlaceHuman, IK_DT

        human = ScriptedPickPlaceHuman.__new__(ScriptedPickPlaceHuman)
        human.frames, human.events, human.play_t0 = [np.zeros(1)], [], 0.0
        human.state = "returning"
        human.withdraw_targets = mock.Mock(return_value={"r": {}})
        human._emit = mock.Mock()
        human._advance(IK_DT)
        self.assertEqual(human.state, "returning")
        self.assertTrue(human.frames)
        human.withdraw_targets.return_value = {}
        human._advance(2 * IK_DT)
        self.assertEqual(human.state, "done")
        human.frames, human.state = [np.zeros(1)], "returning"
        human.withdraw_targets.return_value = {"r": {}}
        with mock.patch.object(ScriptedPickPlaceHuman, "block") as block:
            human._advance(2.0)
        block.assert_called_once()
        self.assertIn("did not clear", human.failed)

    def test_withdraw_failure_preserves_achieved_task_and_does_not_repeat_pnp(self):
        from cooke.state_engine.core.engine import EvaluationResult
        from cooke.human.human_skills import HumanTaskExecutor

        executor = HumanTaskExecutor.__new__(HumanTaskExecutor)
        executor.current = dict(task="ToastBread_brown", info={}, t_start=0.0)
        executor.human = SimpleNamespace(
            skill_recovery=None,
            blocked_reason="empty-hand withdrawal could not be planned",
            failed="empty-hand withdrawal could not be planned",
            attached={},
        )
        executor.engine = SimpleNamespace(task_evaluation=mock.Mock(return_value=EvaluationResult(True, "live")))
        executor.data = SimpleNamespace(time=1.0)
        executor.results, executor.pnp_replay = [], None
        executor.recovery_status = mock.Mock(return_value={})
        executor._reach_assistance = mock.Mock()
        with mock.patch.dict(os.environ, COOKE_PNP_ROUTE="fallback", COOKE_ORIGINAL_PNP_OUTPUT="unused"):
            row = executor._blocked_result()
        self.assertTrue(row["ok"])
        self.assertTrue(row["task_satisfied"])
        self.assertFalse(row["motion_ok"])
        self.assertNotIn("fallback_pending", row)
        self.assertIn("withdrawal", row["motion_error"])

    def test_skill_finishes_by_checking_pose_even_without_engagement(self):
        from cooke.human.human_skills import HumanMotionController

        human = HumanMotionController.__new__(HumanMotionController)
        human.natural = SimpleNamespace(bowl_grasps={})
        human.body = SimpleNamespace(engaged={"l": None, "r": None}, held={"l": None, "r": None})
        human.extra_rot = {"l": None, "r": None}
        human.wrist_rotation = {"l": None, "r": None}
        human.retract, human.attached = True, {}
        human.sync_pose = mock.Mock()
        human._retract_frames = mock.Mock(return_value=["return frame"])
        human._play = mock.Mock()
        human._finish(1.0)
        human.sync_pose.assert_called_once()
        human._play.assert_called_once_with(1.0, ["return frame"], [], "returning")

    def test_low_withdrawal_measured_check_allows_the_reach_budget(self):
        """withdraw_low: a hand the servo left within the reach-error budget of the boundary has withdrawn (take_fix3
        514/517/520: 0.3-0.6 cm past the 0.5 cm tolerance); without the opt-in the tolerance is unchanged."""
        from cooke.human import human_eef as he
        from cooke.human.scripted_human import (
            CLEARANCE_TOLERANCE_M, EDGE_CLEARANCE, ScriptedPickPlaceHuman)  # fmt: skip

        y = 0.50 + EDGE_CLEARANCE - CLEARANCE_TOLERANCE_M - 0.006
        assert CLEARANCE_TOLERANCE_M + 0.006 < he.UNREACHABLE_M
        for low, left in ((True, {}), (False, {"r"})):
            with self.subTest(withdraw_low=low):
                human = ScriptedPickPlaceHuman.__new__(ScriptedPickPlaceHuman)
                human.body = SimpleNamespace(table=(0.95, 0.50), held={"l": "plate", "r": None},
                                             engaged={"l": None, "r": None}, pinch=lambda side: np.zeros(3))  # fmt: skip
                human.frame = SimpleNamespace(point=lambda p: np.asarray(p, float))
                human.measured_pinch = lambda side: np.array([-0.2, y, 1.05])
                human.withdraw_low = low
                self.assertEqual(set(human.withdraw_targets(measured=True)), set(left))

    def test_resting_hand_below_table_needs_no_withdrawal(self):
        from cooke.human.scripted_human import ScriptedPickPlaceHuman, EDGE_CLEARANCE

        human = ScriptedPickPlaceHuman.__new__(ScriptedPickPlaceHuman)
        human.body = SimpleNamespace(
            table=(0.95, 0.50),
            held={"l": None, "r": None},
            engaged={"l": None, "r": None},
            pinch=lambda side: np.array([0.2, 0.50, 0.95 - EDGE_CLEARANCE - 0.01]),
        )
        self.assertEqual(human.withdraw_targets(), {})


class DepthStepTests(unittest.TestCase):
    """The opt-in depth steps (the driver's ``depth_steps``): a reach that bends the trunk either way is tried a little
    nearer the worktop or back from it, nearest the planned depth first, and goes back home when no longer needed."""

    DEPTH = dict(lean_ok=12.0, grid=(-0.08, -0.04, 0.0, 0.04, 0.08), edge_gap=0.14, gain=3.0)

    def search(self, base_lean, lean_at, now=0.0, travel=0.2, far_at=()):
        motion = mock.Mock(home=HOME, stance_ok=lambda stance: True)
        tried = []

        def attempt(stance):
            depth = round(float(HOME[1] - stance[1]), 3)
            tried.append(depth)
            return dict(target=stance, lean=lean_at(depth), far=["r"] if depth in far_at else [])

        start = np.array([HOME[0], HOME[1] - now, HOME[2]])
        base = dict(target=None, lean=base_lean, far=[])
        kept = nh.NaturalMotion.depth_search(motion, base, attempt, None, start, travel, self.DEPTH)
        kept_depth = None if kept["target"] is None else round(float(HOME[1] - kept["target"][1]), 3)
        return kept_depth, kept["lean"], tried

    def test_a_far_reach_steps_in(self):
        depth, lean, tried = self.search(20.0, lambda d: 20.0 - 120.0 * d)
        self.assertEqual(tried, [-0.04, 0.04, -0.08, 0.08])
        self.assertEqual(depth, 0.08)
        self.assertLessEqual(lean, self.DEPTH["lean_ok"])

    def test_a_near_low_reach_steps_back_and_back_bends_count(self):
        leans = {-0.04: 15.0, 0.04: 26.0, -0.08: -2.0, 0.08: -10.0}
        self.assertEqual(self.search(26.0, leans.get)[:2], (-0.08, -2.0))
        leans = {-0.04: -22.0, 0.04: 5.0}
        self.assertEqual(self.search(-20.0, leans.get)[:2], (0.04, 5.0))

    def test_least_bent_kept_only_when_it_gains(self):
        depth, lean, _ = self.search(20.0, lambda d: 16.0 if d == 0.08 else 18.5)
        self.assertEqual((depth, lean), (0.08, 16.0))
        depth, lean, _ = self.search(20.0, lambda d: 18.0)
        self.assertEqual((depth, lean), (None, 20.0))
        depth, _, _ = self.search(20.0, lambda d: 10.0, far_at=(-0.04, 0.04))
        self.assertEqual(depth, -0.08)

    def test_back_home_only_when_not_needed(self):
        self.assertEqual(self.search(5.0, lambda d: 8.0, now=0.08)[0], 0.0)
        self.assertEqual(self.search(5.0, lambda d: 15.0, now=0.08)[0], None)
        self.assertEqual(self.search(5.0, lambda d: 8.0, now=0.08, travel=0.02)[2], [])
        self.assertEqual(self.search(5.0, lambda d: 0.0)[2], [])

    def test_edge_rule(self):
        """With depth steps the pelvis stays edge_gap behind the worktop edge (checked before the measured body
        geometry); without them there is no edge rule: the body/fixture geometry alone decides (stance_ok)."""
        edge_y = 0.50
        stance = lambda ahead: np.array([0.0, HOME[1] - ahead, HOME[2]])  # noqa: E731
        ik = mock.Mock(d=mock.Mock(geom_xmat=np.zeros((0, 9)), geom_xpos=np.zeros((0, 3))),
                       m=mock.Mock(geom_aabb=np.zeros((0, 6))))  # fmt: skip
        motion = mock.Mock(home=HOME, home_T=np.eye(4), fixtures=[], stance_geoms=np.zeros(0, int), kept_margin=None,
                           body=mock.Mock(ik=ik), d=mock.Mock(table=(0.9, edge_y), depth_steps=self.DEPTH),
                           pelvis_transform=lambda stance, pitch=None: np.eye(4))  # fmt: skip
        self.assertTrue(nh.NaturalMotion.stance_ok(motion, stance(0.05)))
        self.assertFalse(nh.NaturalMotion.stance_ok(motion, stance(0.07)))
        motion.d.depth_steps = None
        self.assertTrue(nh.NaturalMotion.stance_ok(motion, stance(0.07)))


class MarginKeptTests(unittest.TestCase):
    """A move that starts inside the fixture margin keeps the clearance it has there (margin_kept). Canapé H+R Argon
    seed 1 stood 1.0 mm from the worktop after tracking drift; reach_stances checked its own start as the
    first corridor point, so every standing pose was refused and the person never moved again."""

    GOALS = {"r": np.array([-0.06, -0.04, 1.075])}

    def motion(self, gap, ahead=0.05):
        """Standing ``ahead`` m in front of home, the body (one 10 cm box) ``gap`` m behind a worktop slab."""
        motion = object.__new__(nh.NaturalMotion)
        ik = SimpleNamespace(
            m=SimpleNamespace(geom_aabb=np.array([[0.0, 0.0, 0.0, 0.05, 0.05, 0.05]]), geom_bodyid=np.array([0]),
                              body=lambda _: SimpleNamespace(name="r_thigh_yaw")),
            d=SimpleNamespace(geom_xpos=np.array([[0.0, 0.0, -0.1]]), geom_xmat=np.eye(3).reshape(1, 9)),
            set_base=lambda T: None,
        )  # fmt: skip
        motion.home = np.r_[HOME, 0.965]
        motion.body = SimpleNamespace(ik=ik, T=np.eye(4), pinch=lambda side: np.array([0.0, 0.45, 1.0]),
                                      save=lambda: None, restore=lambda saved: None)  # fmt: skip
        motion.stance_geoms = np.array([0])
        motion.skin_bounds = (np.zeros(0, int), [])
        motion.d = SimpleNamespace(depth_steps=None, reach_profile=SimpleNamespace(), stance_goal=None,
                                   _emit=mock.Mock())  # fmt: skip
        motion.set_stance(motion.home + np.array([0.0, -ahead, 0.0, 0.0]))
        edge = motion.stance()[1] - 0.05 - gap
        motion.fixtures = [(np.array([-1.0, edge - 0.5, 0.80]), np.array([1.0, edge, 0.95]))]
        return motion

    def test_a_start_inside_the_margin_can_step_out_but_not_nearer(self):
        motion = self.motion(0.001)
        start = motion.stance()
        self.assertAlmostEqual(motion.clearance(start), 0.001, places=9)
        self.assertFalse(motion.stance_ok(start))
        self.assertEqual(motion.reach_stances(self.GOALS, start), [])
        room = motion.forward_room()
        with motion.margin_kept():
            self.assertAlmostEqual(motion.kept_margin, 0.001, places=5)
            self.assertTrue(motion.stance_ok(start))
            self.assertFalse(motion.stance_ok(start + np.array([0.0, -0.0005, 0.0, 0.0])))
            self.assertTrue(motion.stance_ok(start + np.array([0.0, 0.01, 0.0, 0.0])))
            self.assertEqual(motion.forward_room(), room)
            candidates = motion.reach_stances(self.GOALS, start)
            self.assertTrue(candidates)
            for pose in candidates:
                self.assertGreaterEqual(motion.clearance(pose), motion.kept_margin)
        self.assertIsNone(motion.kept_margin)
        self.assertFalse(motion.stance_ok(start))
        self.assertEqual(motion.d._emit.call_args.args[0], "stance_margin_kept")

    def test_a_start_touching_a_fixture_keeps_its_clearance(self):
        motion = self.motion(-0.0004)
        start = motion.stance()
        self.assertAlmostEqual(motion.clearance(start), -0.0004, places=9)
        self.assertEqual(motion.reach_stances(self.GOALS, start), [])
        with motion.margin_kept():
            self.assertAlmostEqual(motion.kept_margin, -0.0004, places=5)
            self.assertTrue(motion.stance_ok(start))
            self.assertFalse(motion.stance_ok(start + np.array([0.0, -0.0005, 0.0, 0.0])))
            candidates = motion.reach_stances(self.GOALS, start)
            self.assertTrue(candidates)
            for pose in candidates:
                self.assertGreaterEqual(motion.clearance(pose), motion.kept_margin)
        self.assertIsNone(motion.kept_margin)
        self.assertEqual(motion.d._emit.call_args.args[0], "stance_margin_kept")

    def test_a_clear_start_or_one_inside_a_fixture_is_unchanged(self):
        for gap in (0.01, -0.002):
            with self.subTest(gap=gap):
                motion = self.motion(gap)
                ok = motion.stance_ok(motion.stance())
                with motion.margin_kept():
                    self.assertIsNone(motion.kept_margin)
                    self.assertEqual(motion.stance_ok(motion.stance()), ok)
                motion.d._emit.assert_not_called()

    def test_moves_and_steps_are_planned_inside_it(self):
        motion = self.motion(0.001)
        margins = []

        def plan(by_hand, objects, *, stance_override=None):
            margins.append(motion.kept_margin)
            return ["frames"], [], "accepted"

        motion._move = plan
        with mock.patch.object(nh.mujoco, "mj_kinematics"):
            self.assertEqual(motion.move({"r": {"x": -0.06, "y": -0.04, "z": 1.075}}, {})[0], ["frames"])
        self.assertAlmostEqual(margins[0], 0.001, places=5)
        self.assertIsNone(motion.kept_margin)
        self.assertTrue(hasattr(nh.NaturalMotion.stance_frames, "__wrapped__"))


class WorktopKeepOutTests(unittest.TestCase):
    """With a reach profile (Canapé) the solver's worktop keep-out is a solid counter, not the 5 cm slab: the idle
    hand was left hanging under the slab 10-25 cm inside the edge, its forearm through the slab, for 25-45% of every
    recorded Solo, Pair and H+R run (Gr1Ik._keep_idle_clear saw no sphere inside the slab box)."""

    SLAB = dict(centre=(0.0, 0.25, 0.925), half=(0.7, 0.25, 0.025))

    def keep_out(self, profile, slab=None, switch=False):
        """The solver's worktop keep-out with a reach profile or not, and the shared switch (SOLID_WORKTOP) on or off."""
        from cooke.human.human_retarget import Box
        from cooke.human import human_skills as sk

        slab = slab or self.SLAB
        h = object.__new__(sk.HumanMotionController)
        h.reach_profile = profile
        h.worktop_slabs = [Box(np.array(slab["centre"], float), np.eye(3), np.array(slab["half"], float))]
        with mock.patch.object(sk, "SOLID_WORKTOP", switch):
            return h.worktop_obstacles()

    def test_the_worktop_reaches_down_only_with_a_reach_profile(self):
        under = np.array([0.0, 0.40, 0.70])
        (slab,), (block,) = self.keep_out(None), self.keep_out(SimpleNamespace())
        self.assertGreater(slab.distance(under)[0], 0.2)
        depth, normal = block.distance(under)
        self.assertAlmostEqual(depth, -0.10)
        np.testing.assert_allclose(normal, [0.0, 1.0, 0.0])
        self.assertAlmostEqual(block.distance(np.array([0.0, 0.25, 0.97]))[0], 0.02)
        self.assertAlmostEqual(block.distance(np.array([0.0, 0.60, 0.70]))[0], 0.10)

    def test_the_idle_arm_comes_out_from_under_the_worktop(self):
        from cooke.human.human_retarget import OBSTACLE_MARGIN
        from cooke.human.scripted_human import PickPlaceBody

        def run(profile):
            body = PickPlaceBody((0.0, 0.70, 0.965), -math.pi / 2, (0.95, 0.50), [])
            ik = body.ik
            for name, value in (("l_shoulder_pitch", -0.5), ("l_elbow_pitch", -0.9)):
                ik.d.qpos[ik._qadr(name)] = value
            nh.mujoco.mj_kinematics(ik.m, ik.d)
            hand = body.pinch("l")
            edge, top = hand[1] + 0.08, hand[2] + 0.22
            ik.obstacles = self.keep_out(profile, dict(centre=(0.0, edge - 0.3, top - 0.025), half=(0.8, 0.3, 0.025)))
            for _ in range(75):
                ik._keep_idle_clear("l")
            nh.mujoco.mj_kinematics(ik.m, ik.d)
            sinks = []
            for b, offset, radius in ik.spheres["l"]:
                p = ik.R_wb @ (ik.d.xpos[b] + ik.d.xmat[b].reshape(3, 3) @ offset) + ik.t_wb
                sinks.append(radius + OBSTACLE_MARGIN - min(box.distance(p)[0] for box in ik.obstacles))
            return body.pinch("l"), edge, top, max(sinks)

        hand, edge, top, _ = run(None)
        self.assertTrue(hand[1] < edge - 0.05 and hand[2] < top - 0.15)
        hand, edge, top, sink = run(SimpleNamespace())
        self.assertGreater(hand[1], edge)
        self.assertLess(sink, 0.005)


class UnderWorktopTests(unittest.TestCase):
    """A hand under a solid worktop (Canapé's counter) is not clear of it: the retreat brings it out level behind the
    edge instead of leaving it there (or pinning it there as the other hand), and a lift starts behind the edge
    instead of going straight up through the slab. Recorded Solo/Pair runs: the idle hand 10-25 cm under the worktop
    for 9-23% of each run, up to 253 mm deep."""

    TABLE = (0.95, 0.50)

    def test_a_counter_is_left_sideways_from_under_its_slab(self):
        from cooke.human.human_retarget import Box, Counter

        centre, half = np.array([0.0, 0.20, 0.65]), np.array([0.8, 0.30, 0.30])
        box, counter = Box(centre, np.eye(3), half), Counter(centre, np.eye(3), half, slab=0.05)
        under = np.array([0.0, 0.25, 0.80])
        np.testing.assert_allclose(box.distance(under)[1], [0.0, 0.0, 1.0])
        depth, normal = counter.distance(under)
        self.assertAlmostEqual(depth, -0.25)
        np.testing.assert_allclose(normal, [0.0, 1.0, 0.0])
        in_slab = np.array([0.0, 0.25, 0.94])
        self.assertAlmostEqual(counter.distance(in_slab)[0], -0.01)
        np.testing.assert_allclose(counter.distance(in_slab)[1], [0.0, 0.0, 1.0])
        above = np.array([0.0, 0.25, 1.0])
        self.assertAlmostEqual(counter.distance(above)[0], box.distance(above)[0])
        np.testing.assert_allclose(counter.distance(above)[1], box.distance(above)[1])

    def test_the_worktop_pieces_make_one_counter(self):
        from cooke.human.human_retarget import Box
        from cooke.human.human_skills import HumanMotionController

        h = object.__new__(HumanMotionController)
        h.reach_profile = SimpleNamespace()
        half = np.array([0.25, 0.25, 0.025])
        h.worktop_slabs = [Box(np.array([x, 0.25, 0.925]), np.eye(3), half) for x in (-0.5, 0.0, 0.5)]
        (counter,) = h.worktop_obstacles()
        under_seam = np.array([0.25, 0.30, 0.80])
        depth, normal = counter.distance(under_seam)
        self.assertAlmostEqual(depth, -0.20)
        np.testing.assert_allclose(normal, [0.0, 1.0, 0.0])
        self.assertAlmostEqual(counter.distance(np.array([0.0, 0.25, 0.97]))[0], 0.02)
        self.assertAlmostEqual(counter.distance(np.array([0.9, 0.25, 0.80]))[0], 0.15)
        h.reach_profile = None
        from cooke.human import human_skills as sk

        with mock.patch.object(sk, "SOLID_WORKTOP", False):
            self.assertEqual(len(h.worktop_obstacles()), 3)
        with mock.patch.object(sk, "SOLID_WORKTOP", True):
            self.assertEqual(len(h.worktop_obstacles()), 1)

    def test_the_trunk_does_not_twist_the_free_arm_in_under_the_worktop(self):
        from cooke.human.human_planner import hand_path
        from cooke.human.human_retarget import OBSTACLE_MARGIN, Counter
        from cooke.human.scripted_human import PickPlaceBody

        def worst_free_sink(idle_keep_out, trunk=None):
            body = PickPlaceBody((0.0, 0.53, 0.965), -math.pi / 2, (0.95, 0.477), [])
            ik = body.ik
            ik.obstacles = [Counter(np.array([0.0, -0.073, 0.625]), np.eye(3), np.array([0.7, 0.55, 0.325]), slab=0.05)]
            ik.idle_keep_out, ik.trunk_keep_out = idle_keep_out, trunk
            start = np.array([-0.04, 0.03, 1.18])
            for _ in range(40):
                body.solve({"r": start})
            worst = 0.0
            for p in hand_path(start, np.array([-0.16, 0.657, 1.184]), 16, None):
                body.solve({"r": p})
                for b, offset, radius in ik.spheres["l"]:
                    q = ik.R_wb @ (ik.d.xpos[b] + ik.d.xmat[b].reshape(3, 3) @ offset) + ik.t_wb
                    worst = max(worst, radius + OBSTACLE_MARGIN - ik.obstacles[0].distance(q)[0])
            return worst

        self.assertGreater(worst_free_sink(False), 0.10)
        self.assertLess(worst_free_sink(True), 0.02)
        self.assertLess(worst_free_sink(True, trunk=True), 0.02)
        self.assertGreater(worst_free_sink(True, trunk=False), 0.10)

    def test_a_free_hand_over_the_worktop_does_not_drop_through_its_top(self):
        from cooke.human.human_retarget import Counter
        from cooke.human.scripted_human import PickPlaceBody

        def run(retreat):
            body = PickPlaceBody((0.0, 0.53, 0.965), -math.pi / 2, (0.95, 0.477), [])
            ik = body.ik
            counter = Counter(np.array([0.0, -0.073, 0.625]), np.eye(3), np.array([0.7, 0.55, 0.325]), slab=0.05)
            ik.obstacles, ik.idle_keep_out = [counter], True
            if not retreat:
                ik._enters_top = lambda before, after: False
            for _ in range(60):
                body.solve({"l": np.array([0.15, 0.20, 1.00])})
            crossed, prev = 0, None
            for _ in range(75):
                body.solve({"r": np.array([-0.20, 0.33, 1.05])})
                spheres = ik.spheres["l"][:12]
                now = [ik.R_wb @ (ik.d.xpos[b] + ik.d.xmat[b].reshape(3, 3) @ o) + ik.t_wb for b, o, _ in spheres]
                if prev is not None:
                    for (_, _, r), a, b in zip(spheres, prev, now):
                        was_over = counter.over(a) and a[2] - r > counter.top() - 0.005
                        crossed += int(was_over and counter.over(b) and b[2] + r < counter.top())
                prev = now
            return crossed, body.pinch("l")

        crossed, _ = run(retreat=False)
        self.assertGreater(crossed, 0)
        crossed, hand = run(retreat=True)
        self.assertEqual(crossed, 0)
        self.assertGreater(hand[1], 0.477)

    def test_a_free_arm_just_past_a_joint_limit_does_not_stop_the_solve(self):
        from cooke.human.human_retarget import ARM, Counter
        from cooke.human.scripted_human import PickPlaceBody

        body = PickPlaceBody((0.0, 0.53, 0.965), -math.pi / 2, (0.95, 0.477), [])
        ik = body.ik
        counter = Counter(np.array([0.0, -0.073, 0.625]), np.eye(3), np.array([0.7, 0.55, 0.325]), slab=0.05)
        ik.obstacles, ik.idle_keep_out = [counter], True
        for _ in range(60):
            body.solve({"l": np.array([0.15, 0.20, 1.00])})
        names = [f"l_{j}" for j in ARM]
        qa = np.array([ik._qadr(n) for n in names])
        lo, hi = ik._limits(names)
        placed = ik.d.qpos.copy()
        for k in range(len(qa)):
            for solve in (ik._idle_hand_around_top, ik._keep_idle_clear):
                ik.d.qpos[:] = placed
                q = ik.d.qpos[qa[k]]
                ik.d.qpos[qa[k]] = (lo[k] - 1e-4) if q - lo[k] < hi[k] - q else (hi[k] + 1e-4)
                solve("l")
                self.assertTrue(np.all(np.isfinite(ik.d.qpos[qa])))

    def test_the_idle_arm_leaves_from_under_the_worktop_behind_the_edge_not_up_through_it(self):
        from cooke.human.human_retarget import Box, Counter
        from cooke.human.scripted_human import PickPlaceBody

        def run(kind):
            body = PickPlaceBody((0.0, 0.70, 0.965), -math.pi / 2, (0.95, 0.50), [])
            ik = body.ik
            for name, value in (("l_shoulder_pitch", -0.5), ("l_elbow_pitch", -0.9)):
                ik.d.qpos[ik._qadr(name)] = value
            nh.mujoco.mj_kinematics(ik.m, ik.d)
            hand = body.pinch("l")
            edge, top = hand[1] + 0.25, hand[2] + 0.12
            centre, half = np.array([0.0, edge - 0.3, top - 0.325]), np.array([0.8, 0.3, 0.325])
            ik.obstacles = [kind(centre, np.eye(3), half)]
            for _ in range(75):
                ik._keep_idle_clear("l")
            nh.mujoco.mj_kinematics(ik.m, ik.d)
            return body.pinch("l"), edge, top

        hand, edge, top = run(Box)
        self.assertTrue(hand[1] < edge and hand[2] > top)
        hand, edge, top = run(Counter)
        self.assertTrue(hand[1] > edge and hand[2] < top)

    def human(self, points, *, solid=True, engaged=None):
        from cooke.human.scripted_human import ScriptedPickPlaceHuman

        human = ScriptedPickPlaceHuman.__new__(ScriptedPickPlaceHuman)
        human.solid_worktop = human.solid_withdraw = solid
        human.body = SimpleNamespace(
            table=self.TABLE,
            held={"l": None, "r": None},
            engaged={"l": None, "r": None, **(engaged or {})},
            pinch=lambda side: np.array(points[side], float),
        )
        return human

    def test_a_hand_under_a_solid_worktop_is_not_clear(self):
        from cooke.human import human_eef as he
        from cooke.human.scripted_human import LOW_HAND_BEHIND_M

        points = {"l": (0.15, 0.40, 0.70), "r": (-0.15, 0.62, 0.70)}
        self.assertEqual(self.human(points, solid=False).withdraw_targets(), {})
        goals = self.human(points).withdraw_targets()
        self.assertEqual(sorted(goals), ["l"])
        behind = 0.50 + LOW_HAND_BEHIND_M + he.UNREACHABLE_M
        self.assertEqual([goals["l"][k] for k in "xyz"], [0.15, behind, 0.70])
        self.assertEqual(goals["l"]["clearance"][0], behind)
        self.assertLess(goals["l"]["clearance"][1], 0.70)

    def test_a_hand_in_the_edge_band_comes_out_level_not_up_through_the_slab(self):
        from cooke.human import human_eef as he
        from cooke.human.scripted_human import EDGE_CLEARANCE

        goals = self.human({"l": (0.15, 0.45, 0.90), "r": (-0.15, 0.80, 0.70)}).withdraw_targets()
        self.assertAlmostEqual(goals["l"]["y"], 0.50 + EDGE_CLEARANCE + he.UNREACHABLE_M)
        self.assertAlmostEqual(goals["l"]["z"], 0.90)

    def test_the_measured_retreat_allows_the_drivers_arrival_tolerance(self):
        from cooke.human.scripted_human import EDGE_CLEARANCE

        points = {"l": (0.15, 0.50 + EDGE_CLEARANCE - 0.03, 1.25), "r": (-0.15, 0.80, 0.70)}
        human = self.human(points)
        human.frame = SimpleNamespace(point=lambda p: np.asarray(p, float))
        human.measured_pinch = lambda side: np.array(points[side], float)
        self.assertEqual(sorted(human.withdraw_targets(measured=True)), ["l"])
        human.measured_clearance_tolerance_m = 0.035
        self.assertEqual(human.withdraw_targets(measured=True), {})
        points["l"] = (0.15, 0.45, 0.90)
        self.assertEqual(sorted(human.withdraw_targets(measured=True)), ["l"])
        self.assertEqual(sorted(human.withdraw_targets()), ["l"])

    def test_the_retreat_does_not_pin_the_other_hand_under_the_worktop(self):
        points = {"l": (0.15, 0.40, 0.70), "r": (-0.15, 0.40, 1.10)}
        human = self.human(points, engaged={"r": np.zeros(3)})
        human.objects_h = lambda: {}
        human._emit = mock.Mock()
        human._move = mock.Mock(return_value=(["frame"], [], "accepted"))
        self.assertEqual(human._retract_frames(), ["frame"])
        goals = human._move.call_args[0][0]
        self.assertIn("clearance", goals["l"])
        self.assertGreater(goals["l"]["y"], 0.50)

    def rise(self, here, target=(0.0, 0.20, 1.0), z=1.10, solid=True):
        motion = nh.NaturalMotion.__new__(nh.NaturalMotion)
        motion.d = SimpleNamespace(table=self.TABLE, solid_worktop=solid)
        return motion, motion._rise("left", np.array(here), np.array(target), z)

    def test_a_hand_under_the_worktop_comes_out_before_it_rises(self):
        motion, labels = self.rise((0.10, 0.40, 0.70))
        self.assertTrue(motion.under_worktop(np.array((0.10, 0.40, 0.70))))
        self.assertEqual(labels, {"left_x": 0.10, "left_y": 0.50 + nh.RISE_BEHIND, "left_z": 0.70})
        self.assertEqual(self.rise((0.10, 0.40, 1.00))[1], {"left_z": 1.10})
        _, behind = self.rise((0.10, 0.70, 0.70))
        self.assertEqual((behind["left_y"], behind["left_z"]), (0.50 + nh.SOLID_RISE_BEHIND, 1.10))
        _, open_table = self.rise((0.10, 0.70, 0.70), solid=False)
        self.assertEqual(open_table["left_y"], 0.50 + nh.RISE_BEHIND)
        _, over = self.rise((0.10, 0.70, 1.00))
        self.assertEqual(over["left_y"], 0.50 + nh.RISE_BEHIND)

    def test_without_a_solid_worktop_the_rise_is_unchanged(self):
        motion, labels = self.rise((0.10, 0.40, 0.70), solid=False)
        self.assertFalse(motion.under_worktop(np.array((0.10, 0.40, 0.70))))
        self.assertEqual(labels, {"left_z": 1.10})

    def test_the_bowl_approach_first_brings_the_hand_out_from_under_the_worktop(self):
        from cooke.human.bowl_skill_motion import bowl_pick

        scene = SimpleNamespace(items={"piece": dict(kind="filling")}, centre=lambda _: np.array([0.0, 0.2, 1.0]),
                                plate="plate", top=lambda _: 0.95)
        phases = bowl_pick(scene, SimpleNamespace(natural=None), "piece", {}, hand="l")
        steps = next(p for p in phases if p.get("name") == "approach above the piece")["steps"]
        self.assertEqual(len(steps), 2)
        motion = nh.NaturalMotion.__new__(nh.NaturalMotion)
        motion.d = SimpleNamespace(table=self.TABLE, solid_worktop=True)
        here = {"p": np.array([0.10, 0.40, 0.70])}
        h = SimpleNamespace(natural=motion, body=SimpleNamespace(pinch=lambda side: here["p"].copy()))
        self.assertEqual(steps[0](h), {"l": {"x": 0.10, "y": 0.50 + nh.RISE_BEHIND, "z": 0.70}})
        here["p"] = np.array([0.10, 0.60, 0.70])
        self.assertIsNone(steps[0](h))


class ReachProfileSkinTests(unittest.TestCase):
    """A reach profile (Canapé) checks the visible skin hull too, with a small overlap budget. The skin check had been
    off for it, so only the small GR1 boxes kept the body back: the pelvis stood 5 cm behind the worktop
    edge with the avatar's thighs 7-9 cm in under the slab for 11-53% of every Solo and Pair run (body_intrusion)."""

    def skinned(self, skin_gap):
        """The 10 cm GR1 box with a 20 cm skin cube around it, the skin ``skin_gap`` m behind the slab."""
        motion = MarginKeptTests.motion(self, skin_gap + 0.05)
        motion.body.ik.d.xpos = np.array([[0.0, 0.0, -0.1]])
        motion.body.ik.d.xmat = np.eye(3).reshape(1, 9)
        corners = np.array([[x, y, z] for x in (-0.1, 0.1) for y in (-0.1, 0.1) for z in (-0.1, 0.1)])
        motion.skin_bounds = (np.array([0]), [(corners, np.eye(3), np.eye(3))])
        return motion

    def test_the_skin_may_press_the_worktop_only_by_the_budget(self):
        budget = nh.REACH_SKIN_OVERLAP_M
        for overlap, ok in ((0.004, True), (budget - 0.001, True), (budget + 0.002, False), (0.04, False)):
            with self.subTest(overlap=overlap):
                motion = self.skinned(-overlap)
                start = motion.stance()
                self.assertGreater(motion.clearance(start) + overlap, 0.0)
                self.assertEqual(motion.stance_ok(start), ok)
                self.assertAlmostEqual(motion.clearance(start), nh.STANCE_MARGIN + budget - overlap, places=6)

    def test_without_a_reach_profile_the_skin_keeps_the_full_margin(self):
        motion = self.skinned(0.004)
        motion.d.reach_profile = None
        self.assertFalse(motion.stance_ok(motion.stance()))
        self.assertTrue(self.skinned(0.004).stance_ok(self.skinned(0.004).stance()))

    def test_a_move_pressed_to_the_worktop_keeps_to_the_gr1_boxes_and_its_steps_plan_back_out(self):
        motion = self.skinned(-0.04)
        start = motion.stance()
        self.assertFalse(motion.stance_ok(start))
        room = motion.forward_room()
        with motion.margin_kept():
            self.assertIsNotNone(motion.kept_skin)
            self.assertTrue(motion.stance_ok(start))
            self.assertTrue(motion.stance_ok(start + np.array([0.0, -0.002, 0.0, 0.0])))
            self.assertEqual(motion.forward_room(), room)
        self.assertIsNone(motion.kept_skin)
        self.assertFalse(motion.stance_ok(start))

    def test_a_reach_presses_to_the_worktop_only_when_no_stance_the_skin_allows_reaches(self):
        motion = self.skinned(0.02)
        tried = []

        def failure():
            motion.reach_failure = dict(targets={"r": [-0.06, -0.04, 1.075]}, residual_m={"r": 0.05},
                                        orientation_error_deg={}, lean_deg=26.0)  # fmt: skip
            return None, None, "right hand pose unreachable (the body ends 5.0 cm from the target)."

        def plan(by_hand, objects, *, stance_override=None):
            if stance_override is None:
                return failure()
            tried.append(motion.skin_relaxed)
            return (["frames"], [], "accepted") if motion.skin_relaxed else failure()

        motion._move = plan
        motion.reach_stances = lambda goals, start: [start + np.array([0.0, -0.01 if motion.skin_relaxed else 0.01, 0, 0])]
        with mock.patch.object(nh.mujoco, "mj_kinematics"):
            self.assertEqual(motion.move({"r": {"x": -0.06, "y": -0.04, "z": 1.075}}, {})[0], ["frames"])
        self.assertEqual(tried, [False, True])
        self.assertFalse(motion.skin_relaxed)
        self.assertIn("reach_pressed_to_worktop", [c.args[0] for c in motion.d._emit.call_args_list])

    def test_an_empty_hand_coming_back_steps_back_before_pressing_to_the_worktop(self):
        motion = self.skinned(0.02)
        motion.body.held = {"l": None, "r": None}
        motion.body.pinch = lambda side: np.array([-0.06, -0.10, 1.075])
        start = motion.stance()
        back = start + np.array([0.0, 0.06, 0.0, 0.0])
        tried = []

        def failure():
            motion.reach_failure = dict(targets={"r": [-0.06, -0.04, 1.075]}, residual_m={"r": 0.05},
                                        orientation_error_deg={}, lean_deg=26.0)  # fmt: skip
            return None, None, "right hand pose unreachable (the body ends 5.0 cm from the target)."

        def plan(by_hand, objects, *, stance_override=None):
            if stance_override is None:
                return failure()
            tried.append((motion.skin_relaxed, round(float(stance_override[1] - start[1]), 3)))
            stepped_back = stance_override[1] > start[1] + 0.03
            return (["frames"], [], "accepted") if motion.skin_relaxed or stepped_back else failure()

        motion._move = plan
        motion.reach_stances = lambda goals, start: [start + np.array([0.0, -0.01, 0, 0])]
        motion._back_stances = lambda start: [back]
        with mock.patch.object(nh.mujoco, "mj_kinematics"):
            self.assertEqual(motion.move({"r": {"x": -0.06, "y": -0.04, "z": 1.075}}, {})[0], ["frames"])
        self.assertEqual(tried, [(False, -0.01), (False, 0.06)])
        self.assertNotIn("reach_pressed_to_worktop", [c.args[0] for c in motion.d._emit.call_args_list])
        motion.body.held = {"l": None, "r": "cracker_h_1"}
        self.assertFalse(motion._retreat({"r": {"x": -0.06, "y": -0.04, "z": 1.075}}))


class SolidWorktopSwitchTests(unittest.TestCase):
    """The shared switch (settings.yaml human.solid_worktop, human_skills.SOLID_WORKTOP) gives every task's person
    Canapé's solid worktop: the solver's keep-out counter, the free-arm keep-out, the low-hand rules. A
    task's own fixture boxes (S'mores' grill head and knob, kept in base_obstacles) stay in the solver's obstacles."""

    SLAB = dict(centre=(0.0, 0.25, 0.925), half=(0.7, 0.25, 0.025))

    def controller(self):
        from cooke.human.human_retarget import Box
        from cooke.human.human_skills import HumanMotionController

        h = object.__new__(HumanMotionController)
        h.reach_profile = None
        h.worktop_slabs = [Box(np.array(self.SLAB["centre"]), np.eye(3), np.array(self.SLAB["half"]))]
        return h

    def test_the_evaluation_turns_it_on(self):
        from cooke.runtime import run_spec
        from cooke.human import human_skills as sk

        self.assertIs(run_spec.shared_settings()["human"]["solid_worktop"], True)
        self.assertTrue(sk.SOLID_WORKTOP)

    def test_a_task_without_a_reach_profile_gets_the_counter_only_with_the_switch(self):
        from cooke.human.human_retarget import Counter
        from cooke.human import human_skills as sk

        h = self.controller()
        with mock.patch.object(sk, "SOLID_WORKTOP", True):
            self.assertTrue(h.solid_worktop)
            (counter,) = h.worktop_obstacles()
            self.assertIsInstance(counter, Counter)
            self.assertAlmostEqual(counter.top(), 0.95)
            self.assertAlmostEqual(counter.distance(np.array([0.0, 0.40, 0.70]))[0], -0.10)
            self.assertEqual(h.measured_clearance_tolerance_m, sk.sh.CLEARANCE_TOLERANCE_M)
            self.assertFalse(h.solid_withdraw)
            h.reach_profile = SimpleNamespace()
            self.assertTrue(h.solid_withdraw)
            h.reach_profile = None
        with mock.patch.object(sk, "SOLID_WORKTOP", False):
            self.assertFalse(h.solid_worktop)
            self.assertNotIsInstance(h.worktop_obstacles()[0], Counter)
        h.reach_profile = SimpleNamespace()
        with mock.patch.object(sk, "SOLID_WORKTOP", False):
            self.assertTrue(h.solid_worktop)

    def test_set_keep_out_keeps_a_tasks_own_fixture_boxes(self):
        from cooke.human.human_retarget import Box, Counter
        from cooke.human import human_skills as sk

        h = self.controller()
        grill = Box(np.array([0.3, 0.1, 1.0]), np.eye(3), np.array([0.05, 0.05, 0.05]))
        h.body = SimpleNamespace(ik=SimpleNamespace(obstacles=[], idle_keep_out=False))
        for switch in (True, False):
            with mock.patch.object(sk, "SOLID_WORKTOP", switch):
                h.base_obstacles = h.worktop_obstacles() + [grill]
                h.set_keep_out([])
                kinds = [type(b) for b in h.body.ik.obstacles]
                self.assertEqual(kinds, [Counter if switch else Box, Box])
                self.assertIs(h.body.ik.obstacles[-1], grill)
                self.assertIs(h.body.ik.idle_keep_out, switch)
                h.base_obstacles = list(h.worktop_slabs) + [grill]
                h.set_keep_out([])
                self.assertEqual([type(b) for b in h.body.ik.obstacles], [Counter if switch else Box, Box])

    def test_the_trunk_keep_out_holds_for_empty_hands_and_canape_carries(self):
        from cooke.human import human_skills as sk

        h = self.controller()
        h.body = SimpleNamespace(held={"l": None, "r": None})
        with mock.patch.object(sk, "SOLID_WORKTOP", True):
            self.assertTrue(h.trunk_keep_out())
            h.body.held["r"] = "tomato"
            self.assertFalse(h.trunk_keep_out())
            h.reach_profile = SimpleNamespace()
            self.assertTrue(h.trunk_keep_out())
        h.reach_profile = None
        h.body.held["r"] = None
        with mock.patch.object(sk, "SOLID_WORKTOP", False):
            self.assertFalse(h.trunk_keep_out())


if __name__ == "__main__":
    unittest.main()
