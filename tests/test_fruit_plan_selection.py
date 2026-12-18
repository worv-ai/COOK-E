"""A reachable grip must not hide a later stance that can also insert it."""

import math
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from cooke.tasks.fruit_skewer import scene_queries
from cooke.tasks.fruit_skewer import grasp_search
from cooke.tasks.fruit_skewer import pick_plans
from cooke.tasks.fruit_skewer import skills as fs
from cooke.tasks.fruit_skewer import motion_settings


class JointStanceSelectionTests(unittest.TestCase):
    def test_fruit_tilt_changes_the_frame_by_the_requested_angle(self):
        opposition = np.array([.1, .97, -.22])
        opposition /= np.linalg.norm(opposition)
        pinch = SimpleNamespace(at=lambda closure: (np.zeros(3), opposition, None))
        for yaw in (-70., 0., 95.):
            forward = fs.yaw_rotation(yaw) @ [1., 0., 0.]
            frames = []
            for tilt in (20., 35., 50.):
                frame = fs.fruit_pinch_rotation(pinch, .5, forward, tilt)
                np.testing.assert_allclose(frame @ opposition, fs.fruit_pinch_axis(forward, tilt), atol=1e-12)
                np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-12)
                self.assertAlmostEqual(np.linalg.det(frame), 1.)
                frames.append(frame)
            self.assertAlmostEqual(math.degrees(Rotation.from_matrix(frames[2] @ frames[0].T).magnitude()), 30.)

    def test_thread_rotation_preserves_grasp_and_aligns_channel(self):
        picked = Rotation.from_euler("xyz", [.23, -.48, .7]).as_matrix()
        channel = np.array([.8, .6, 0.])
        axis = np.array([.2, .96, .196])
        axis /= np.linalg.norm(axis)
        opposition = np.array([1., 0., 0.])
        offset = np.array([.006, -.004, -.022])
        with patch.object(motion_settings, "POSE", True):
            threaded, _ = fs.thread_wrist_rotation(picked, opposition, channel, axis, 30.)
        delta = threaded @ picked.T
        self.assertAlmostEqual(abs(float((delta @ channel) @ axis)), 1.)
        goal = np.array([.4, .1, .2])
        pinch_target = goal - delta @ offset
        np.testing.assert_allclose(pinch_target + delta @ offset, goal)
        turn = Rotation.from_euler("z", -.4).as_matrix()
        with patch.object(motion_settings, "POSE", True):
            future, _ = fs.thread_wrist_rotation(turn @ picked, opposition, turn @ channel,
                                                  turn @ axis, 30. - math.degrees(.4))
        np.testing.assert_allclose(future, turn @ threaded, atol=1e-12)

    def test_carried_wrist_target_stays_fixed_relative_to_body_after_turn(self):
        old_yaw = -.7
        old_body = Rotation.from_euler("z", old_yaw).as_matrix()
        wrist = Rotation.from_euler("xyz", [.2, -.4, .9]).as_matrix()
        for delta in (-.3, .3):
            new_body = Rotation.from_euler("z", old_yaw + delta).as_matrix()
            nat = SimpleNamespace(stance=lambda: [0., 0., old_yaw + delta],
                                  bowl_grasps={"l": (wrist.copy(), .6)})
            fs.carry_grasps_through_turn(nat, old_yaw)
            np.testing.assert_allclose(new_body.T @ nat.bowl_grasps["l"][0], old_body.T @ wrist, atol=1e-12)
            self.assertEqual(nat.bowl_grasps["l"][1], .6)

    def test_begin_preserves_resting_wrist_until_the_free_hand_lifts(self):
        h = object.__new__(fs.FruitHuman)
        held_grasp, resting_grasp = object(), object()
        h.natural = SimpleNamespace(bowl_grasps={"l": held_grasp, "r": resting_grasp}, carried_grasps={},
                                    kind={"l": "top", "r": "top"}, item={"l": None, "r": None}, upright={"l": False, "r": False})
        h.body = SimpleNamespace(held={"l": "skewer", "r": None}, engaged={"l": np.zeros(3), "r": np.zeros(3)})
        def clear_grasps(human, phases, now):
            human.natural.bowl_grasps.clear()
        with patch.object(fs.sk.HumanMotionController, "begin", clear_grasps), patch.object(motion_settings, "WALK", False):
            with patch.object(motion_settings, "NATURAL_SELF_CLEARANCE", True):
                h.begin([], 0.)
                self.assertIs(h.natural.bowl_grasps["r"], resting_grasp)
                self.assertIs(h.natural.bowl_grasps["l"], held_grasp)
            with patch.object(motion_settings, "NATURAL_SELF_CLEARANCE", False):
                h.begin([], 0.)
                self.assertNotIn("r", h.natural.bowl_grasps)
                self.assertIs(h.natural.bowl_grasps["l"], held_grasp)

    def test_offsets_do_not_starve_other_wrist_directions(self):
        choices = [(60., (0., 0.)), (60., (.006, 0.)), (30., (0., 0.)), (30., (.006, 0.))]
        scores = dict(zip(choices, [.01, .009, .008, .007]))
        ranked = fs.diverse_grasp_choices(choices, scores)
        self.assertEqual([yaw for yaw, _ in ranked], [60., 30., 60., 30.])
        self.assertCountEqual(ranked, choices)

    def test_rejects_first_reachable_grip_when_only_next_turn_can_thread(self):
        self.check_joint_selection()

    def test_unreachable_first_piece_does_not_consume_later_piece_budget(self):
        self.check_joint_selection(exhaust_first=True)

    def test_loaded_skewer_checks_next_slot_instead_of_first_slot(self):
        self.check_joint_selection(loaded=True)

    def test_current_stance_fit_does_not_queue_an_unplanned_walk(self):
        self.check_joint_selection(at_home=True)

    def test_pitch_search_preserves_selected_angle_for_execution(self):
        self.check_joint_selection(pitch_search=True)

    def check_joint_selection(self, exhaust_first=False, loaded=False, at_home=False, pitch_search=False):
        clock = [0.]
        scene = SimpleNamespace(
            model=None, data=None, pieces={"kiwi_2": "kiwi"},
            bowl_pieces=lambda kind: (["kiwi_1", "kiwi_2"] if exhaust_first else ["kiwi_2"]),
            bowl=lambda kind: "bowl_kiwi",
            geoms=lambda item: [0], centre=lambda item: np.zeros(3),
            on=lambda skewer: ["kiwi_1"] if loaded else [],
            stick=lambda skewer: (np.array([100., 0., 0.]), np.array([1., 0., 0.]), .1, -.1),
            plug_pose=lambda piece: (np.zeros(3), np.array([1., 0., 0.])),
        )
        human = SimpleNamespace(
            body=SimpleNamespace(held={"r": None}),
            natural=SimpleNamespace(prepare_bowl_hand=lambda side: None,
                                    index_pinches={"r": object()},
                                    stance=lambda: np.zeros(3), home=np.zeros(3),
                                    stance_ok=lambda goal: True),
            frame=SimpleNamespace(point=lambda point: point), fruit_plan_diagnostics=[],
        )
        thread_angles = []
        thread_targets = []
        execution_angles = []

        def choose(scene, h, side, item, pad, **kwargs):
            if item == "kiwi_1":
                clock[0] = 100.
            yaw = kwargs["yaws"][0]
            clearance = .05 if pitch_search and kwargs.get("fruit_tilt_deg") == 50. else .02
            return np.array([yaw, 0., 0.]), np.eye(3), .5, clearance, yaw

        def pickup(*args, **kwargs):
            execution_angles.append(kwargs["fruit_tilt_deg"])
            return [dict(kind="stance"), dict(kind="steps", name="fruit: straight up")]

        def probe(h, side, point, rotation, closure, **kwargs):
            arm = kwargs.get("arm_out")
            if arm is not None:
                arm["forearm"] = (np.zeros(3), np.ones(3))
            if point[0] > 90:
                yaw = round(math.degrees(math.atan2(rotation[1, 0], rotation[0, 0])))
                thread_angles.append(yaw)
                thread_targets.append(float(point[0]))
                return (.0 if yaw == (0 if at_home else 20) else .02), 5.
            return (.02 if point[0] == 0 and not at_home else .0), 5.

        with ExitStack() as stack:
            stack.enter_context(patch.multiple(
                motion_settings,
                NATURAL_PLAN=True,
                NATURAL_REACH=False,
                NATURAL_GRASP_SEARCH=False,
                NATURAL_CLOSE_STANCE=False,
                NATURAL_PITCH_SEARCH=pitch_search,
                NATURAL_SELF_CLEARANCE=loaded,
                NATURAL_BIMANUAL=False,
                GRASP_FIXES=False,
                PICK_FIRST_NATURAL=False,
                WALK=False,
                POSE=False,
                THREAD_LOCAL=True,
                PLAN_DEADLINE_S=45,
                FAR_STEPS_M=(.1,),
                FAR_TURNS_DEG=(10., 20.),
            ))
            stack.enter_context(patch.multiple(
                scene_queries,
                held_skewer=lambda scene, h: ("skewer_3", "l"),
            ))
            stack.enter_context(patch.multiple(
                grasp_search,
                choose_pinch=choose,
                ik_probe=probe,
                pinch_rotation=lambda pinch, closure, f: fs.yaw_rotation(math.degrees(math.atan2(f[1], f[0]))),
                neighbour_boxes=lambda scene, item: (np.empty((0, 3)), np.empty((0, 3))),
                toward_sign=lambda h, point: 1.,
                stance_goal=lambda h, turn, lateral: np.array([lateral, 0., math.radians(turn)]),
                probe_from=lambda h, side, point, rotation, stance: (point, rotation),
                natural_pose=lambda miss, lean, *args: miss < .004,
                forearm_clearance=lambda *args: math.inf,
                low_reach_clearance=lambda *args: math.inf,
                measured_pinch=lambda *args: np.zeros(3),
                walk_fore_aft=lambda scene: False,
            ))
            stack.enter_context(patch.multiple(
                pick_plans,
                slot_centre=lambda *args: .06,
                top_pick=pickup,
            ))
            stack.enter_context(patch.object(fs.time, "monotonic", side_effect=lambda: clock[0]))
            stack.enter_context(patch.object(fs.np, "arange", return_value=np.array([0.])))
            stack.enter_context(patch(
                "cooke.kitchen.props.geom_points",
                return_value=np.array([[0., 0., 0.], [.02, .02, .02]]),
            ))
            phases, info = fs.plan_skewer_piece(scene, human, "kiwi", "skewer_3", clear_min=-.002)
        if at_home:
            self.assertIsNone(info["far_stance"])
            self.assertFalse(any(phase["kind"] == "stance" for phase in phases))
        else:
            self.assertEqual(info["far_stance"]["turn_deg"], 20.)
        self.assertEqual(info["push_yaw_deg"], 0. if at_home else 20.)
        self.assertEqual(thread_angles, [0, 0] if at_home else [10, 10, 20, 20])
        np.testing.assert_allclose(thread_targets, [100.145, 100.06 if loaded else 99.98] * (1 if at_home else 2))
        self.assertEqual(human.fruit_plan_diagnostics[-1]["feasible_options"], 1)
        if pitch_search:
            self.assertEqual(info["grasp_tilt_deg"], 50.)
            self.assertEqual(execution_angles, [50.])


if __name__ == "__main__":
    unittest.main()
