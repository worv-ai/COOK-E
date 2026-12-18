"""Bowl grasp selection and strict, persistent collateral-motion checks."""

import math
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco
import numpy as np

from cooke.human.bowl_pinch import IndexPinch, rank_edges, rank_grasps, signed_box_clearance
from cooke.human import human_skills as sk
from cooke.tasks.sandwich import skills as sandwich_skills
from cooke.human import skill_geometry
from cooke.human import skill_phases


class FloorAdmissionTests(unittest.TestCase):
    def test_low_source_requires_supported_actor_and_food_motion(self):
        human = SimpleNamespace()
        scene = SimpleNamespace(
            centre=lambda _: np.array([0.1, 0.35, -0.9]),
            top=lambda _: 0.0,
            plate="plate",
            items={"piece": {"kind": "cheese"}},
        )
        with patch("cooke.human.floor_motion.floor_capable", return_value=False):
            self.assertFalse(sk.source_supported(scene, human, "piece"))
        with patch("cooke.human.floor_motion.floor_capable", return_value=True):
            self.assertTrue(sk.source_supported(scene, human, "piece"))
            scene.items["piece"]["kind"] = "sauce"
            self.assertFalse(sk.source_supported(scene, human, "piece"))
        scene.centre = lambda _: np.array([0.4, 0.0, 0.02])
        self.assertTrue(sk.source_supported(scene, human, "piece"))


class ClearanceOwnershipTests(unittest.TestCase):
    def test_carried_geometry_is_dynamic_until_released(self):
        from cooke.human.bowl_skill_motion import stationary_items

        holders = {"bottle": ["peer", "right"], "piece": ["person", "left"]}
        scene = SimpleNamespace(
            items={n: {} for n in ("bottle", "piece", "bread", "parked")},
            engine=SimpleNamespace(state={"holders": holders}),
            in_play=lambda n: n != "parked",
        )
        human = SimpleNamespace(attached={"piece": ()})
        self.assertEqual(set(stationary_items(scene, human)), {"piece", "bread"})
        del holders["bottle"]
        self.assertEqual(set(stationary_items(scene, human)), {"bottle", "piece", "bread"})


class BystanderTests(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
            <body name="prop_piece"><freejoint/><geom type="sphere" size=".01"/></body>
            <body name="prop_bowl" pos=".2 0 0"><freejoint/><geom type="sphere" size=".05"/></body>
            <body name="prop_bottle" pos=".4 0 0"><freejoint/><geom type="sphere" size=".02"/></body>
            </worldbody></mujoco>""")
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.scene = sk.SkillScene(self.model, self.data, {"piece": dict(kind="filling", ingredient="pickle")})
        self.before = sk.all_bystanders(self.scene, "piece")

    def test_bowl_outside_food_catalogue_is_watched(self):
        self.assertEqual(set(self.before), {"bowl", "bottle"})

    def test_vertical_motion_counts_and_is_latched_after_return(self):
        self.data.qpos[9] += 0.021
        mujoco.mj_forward(self.model, self.data)
        track = {}
        sk.track_bystanders(self.scene, self.before, track)
        self.assertEqual(track["knocked"], ["bowl"])
        self.data.qpos[9] -= 0.021
        mujoco.mj_forward(self.model, self.data)
        sk.track_bystanders(self.scene, self.before, track)
        self.assertEqual(track["knocked"], ["bowl"])
        self.assertAlmostEqual(track["bystander_max_move_m"], 0.021)

    def test_tip_limit_and_below_limit(self):
        track = {}
        for deg in (14, 16):
            a = math.radians(deg / 2)
            self.data.qpos[10:14] = [math.cos(a), math.sin(a), 0, 0]
            mujoco.mj_forward(self.model, self.data)
            sk.track_bystanders(self.scene, self.before, track)
            self.assertEqual(bool(track["knocked"]), deg > 15)

    def test_collateral_is_recorded_separately_from_engine_success(self):
        self.data.qpos[7] += 0.03
        mujoco.mj_forward(self.model, self.data)
        evaluation = SimpleNamespace(satisfied=True)
        self.scene.engine = SimpleNamespace(observe=Mock(), task_evaluation=Mock(return_value=evaluation))
        info, track = {"all_bystanders": self.before}, {}
        self.assertIs(sk.check("PlaceFilling_pickle", self.scene, info, None, track), evaluation)
        self.assertEqual(track["knocked"], ["bowl"])
        self.scene.engine.observe.assert_called_once_with()
        self.scene.engine.task_evaluation.assert_called_once_with("PlaceFilling_pickle", info, scope="live")


class GraspBudgetTests(unittest.TestCase):
    def test_cpu_delay_does_not_skip_posture_checks(self):
        from cooke.human import bowl_pinch as bp

        model = SimpleNamespace(ngeom=1, geom_bodyid=[0], body=lambda i: SimpleNamespace(name="prop_piece"))
        scene = SimpleNamespace(model=model, data=None, geoms=lambda item: [0], items={"piece": {"kind": "cheese"}})
        candidates = [bp.BowlGrasp(np.array([x, 0.0, 0.0]), np.eye(3), 0.5, 1.0) for x in (0.01, 0.02, 0.03)]
        body = SimpleNamespace(
            ik=SimpleNamespace(max_step=0.1),
            save=Mock(return_value=None),
            restore=Mock(),
            closure={"r": 0.0},
            hand_rotation=lambda side: np.eye(3),
            joints=lambda: np.zeros(2),
            lean_deg=lambda: 0.0,
        )
        point = np.zeros(3)

        def solve(goals):
            point[:] = goals["r"]

        body.solve = Mock(side_effect=solve)
        body.pinch = lambda side: point.copy()
        pinch = SimpleNamespace(samples=lambda c: np.zeros((1, 3)), at=lambda c: (np.zeros(3),))
        natural = SimpleNamespace(
            bowl_grasps={}, index_pinches={"r": pinch}, reach_dir=lambda s, p: np.array([1, 0, 0])
        )
        frame = SimpleNamespace(world_rotation=lambda r: r, rotation=lambda r: r, point=lambda p: p)
        human = SimpleNamespace(body=body, natural=natural, frame=frame)
        selected = []
        for elapsed in (0.01, 9.0):
            body.solve.reset_mock()
            with (
                patch.object(bp, "rank_grasps", return_value=candidates),
                patch(
                    "cooke.kitchen.props.geom_points", return_value=np.zeros((1, 3))
                ),
                patch.object(bp.time, "perf_counter", side_effect=[0.0, elapsed]),
            ):
                result = bp.select_grasp(scene, "piece", human, "r")
            self.assertEqual(body.solve.call_count, 3)
            self.assertIsNotNone(result.reach_error_m)
            selected.append(result.point)
            self.assertEqual(body.ik.max_step, 0.1)
            self.assertEqual(natural.bowl_grasps, {})
        np.testing.assert_array_equal(*selected)


class PinchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from cooke.human.scripted_human import gr1_dex_model

        cls.hand = IndexPinch(gr1_dex_model(), "r")

    def test_only_thumb_and_index_define_pinch(self):
        q = self.hand.joints(0.5)
        thumb, index = self.hand._tips(q)
        np.testing.assert_allclose(index, self.hand._tip("ffdistal"))
        for f in ("MF", "RF", "LF"):
            self.assertEqual(q[self.hand.names.index(f + "J2")], 1.2)
        self.assertGreater(np.linalg.norm(index - thumb), 0)
        self.assertGreater(self.hand.gap[0], 0.10)
        self.assertGreater(self.hand.closure_for(0.08), 0.05)

    def test_live_candidates_rank_clearance_in_under_a_second(self):
        points = np.array([[x, y, z] for x in (-0.02, 0.02) for y in (-0.015, 0.015) for z in (0, 0.004)])
        lows = np.array([[0.03, -0.1, -0.02], [-0.12, 0.045, -0.02]])
        highs = np.array([[0.06, 0.1, 0.03], [0.12, 0.07, 0.03]])
        start = time.perf_counter()
        candidates = rank_grasps(points, [1, 0, 0], self.hand, lows, highs)
        self.assertLess(time.perf_counter() - start, 1.0)
        self.assertEqual(len(candidates), 27)
        self.assertGreater(candidates[0].clearance_m, candidates[-1].clearance_m)
        for candidate in candidates:
            np.testing.assert_allclose(candidate.rotation.T @ candidate.rotation, np.eye(3), atol=1e-8)
            self.assertAlmostEqual(np.linalg.det(candidate.rotation), 1)

    def test_signed_clearance(self):
        lo, hi = np.array([[0.0, 0.0, 0.0]]), np.array([[1.0, 1.0, 1.0]])
        self.assertLess(signed_box_clearance([[0.5, 0.5, 0.5]], lo, hi), 0)
        self.assertGreater(signed_box_clearance([[2, 2, 2]], lo, hi), 0)

    def test_board_grasp_opposes_thickness_at_an_edge(self):
        points = np.array([[x, y, z] for x in (-0.15, 0.15) for y in (-0.20, 0.20) for z in (0, 0.008)])
        candidates = rank_edges(points, np.array([1.0, 0.0, 0.0]), self.hand, np.empty((0, 3)), np.empty((0, 3)))
        self.assertEqual(len(candidates), 8)
        for c in candidates:
            opposition = c.rotation @ self.hand.at(c.closure)[1]
            self.assertGreater(abs(opposition[2]), 0.999)
            self.assertAlmostEqual(c.point[2], 0.004)
            self.assertAlmostEqual(np.linalg.norm(c.approach - c.point), 0.08)
            self.assertTrue(abs(c.approach[0]) > 0.15 or abs(c.approach[1]) > 0.20)

    def test_dry_plan_chooses_hand_by_position_not_ingredient(self):
        from cooke.human.bowl_skill_motion import bowl_pick
        from cooke.human.natural_human import NaturalMotion

        natural = NaturalMotion.__new__(NaturalMotion)
        natural.home_T, natural.last_side = np.eye(4), "r"
        for ingredient in ("turkey", "lettuce", "cheddar", "swiss", "pickle"):
            for lateral, expected in ((0.3, "l"), (-0.3, "r")):
                scene = SimpleNamespace(
                    items={"piece": dict(ingredient=ingredient, kind="filling")},
                    centre=lambda _: np.array([0.5, lateral, 1.0]),
                    plate="plate",
                    top=lambda _: 0.95,
                )
                phases = bowl_pick(scene, SimpleNamespace(natural=None), "piece", {})
                human = SimpleNamespace(natural=natural, objects_h=lambda: {"piece": np.array([0.5, lateral, 1.0])})
                self.assertEqual(phases[0]["kind"], "stance")
                self.assertEqual(phases[0]["side"](human), expected)


class TrackingTests(unittest.TestCase):
    def test_equivalent_placement_poses_precede_footsteps(self):
        from cooke.human.natural_human import NaturalMotion

        motion = NaturalMotion.__new__(NaturalMotion)
        motion.body = SimpleNamespace(save=lambda: None, restore=lambda saved: None, ik=SimpleNamespace(m=None, d=None))
        motion.d = SimpleNamespace(wrist_rotation={"r": None}, _emit=lambda *args, **kwargs: None)
        motion.stance = lambda: np.zeros(3)
        motion.set_stance = lambda p: None
        motion.width = {"r": 0.05}
        motion.reach_stances = lambda *args: self.fail("equivalent pose must be tried before stepping")
        calls = []

        def attempt(command, objects):
            self.assertEqual(motion.width["r"], 0.05)
            calls.append(command)
            if len(calls) == 1:
                motion.width["r"] = 1.0
                motion.reach_failure = dict(residual_m={"r": 0.05}, orientation_error_deg={"r": 20})
                return None, None, "unreachable"
            return ["accepted frames"], [], "ok"

        motion._move = attempt
        poses = [dict(x=i, y=0, z=1, rotation=np.eye(3).tolist()) for i in (0, 1)]
        with patch("cooke.human.natural_human.mujoco.mj_kinematics"):
            result = motion.move({"r": dict(x=0, y=0, z=1, poses=poses)}, {})
        self.assertEqual(result[0], ["accepted frames"])
        self.assertEqual(calls[1]["r"]["x"], 1)

    def test_repeated_body_restore_keeps_the_saved_hand_state(self):
        from cooke.human.scripted_human import PickPlaceBody

        body = PickPlaceBody.__new__(PickPlaceBody)
        body.ik = SimpleNamespace(m=None, d=SimpleNamespace(qpos=np.array([0.1])))
        body.closure, body.gripper = {"l": 0.2}, {"l": 1.0}
        body.engaged, body.held = {"l": np.array([1.0, 2.0, 3.0])}, {"l": None}
        saved = body.save()
        body.engaged["l"][0] = 99
        with patch("cooke.human.scripted_human.mujoco.mj_kinematics"):
            for value in (0.4, 0.8):
                body.restore(saved)
                self.assertEqual(body.closure["l"], 0.2)
                np.testing.assert_array_equal(body.engaged["l"], [1, 2, 3])
                body.closure["l"] = value
                body.engaged["l"][0] = 99
                body.held["l"] = "candidate"
            body.restore(saved)
        self.assertEqual(body.closure["l"], 0.2)
        self.assertIsNone(body.held["l"])
        np.testing.assert_array_equal(saved[3]["l"], [1, 2, 3])

    def test_failed_footstep_solve_cannot_leave_a_gliding_base_move(self):
        from cooke.human.natural_human import NaturalMotion

        motion = NaturalMotion.__new__(NaturalMotion)
        motion.pending = (np.ones((2, 3)), None)
        motion.base_q = lambda stance: stance
        motion.stance = lambda: np.zeros(4)
        with patch.object(motion, "_legs", side_effect=RuntimeError("no foot pose")):
            with self.assertRaisesRegex(RuntimeError, "no foot pose"):
                motion._set_pending([[0, 0, 0, 0], [0.1, 0, 0, 0]], None, [[], []])
        self.assertIsNone(motion.pending)

    def test_pick_goal_is_independent_of_previous_motion_lag(self):
        target = np.array([0.65, 0.02, 0.04])
        human = SimpleNamespace(
            force_side="l",
            natural=None,
            frame=SimpleNamespace(point=lambda point: point),
            body=SimpleNamespace(pinch=lambda side: np.array([0.8, 0.0, -0.1])),
            measured_pinch=lambda side: np.array([0.55, -0.06, 0.24]),
        )
        phases = sk.pick_steps("piece", lambda: target.copy(), "pick")
        command = phases[0]["steps"][1](human)["l"]
        np.testing.assert_allclose([command[axis] for axis in ("x", "y", "z")], target)
        self.assertTrue(human.precise_motion)

    def test_precision_weight_is_scoped_to_bowl_moves_and_restored(self):
        from cooke.human import human_retarget as hr

        human = sk.HumanMotionController.__new__(sk.HumanMotionController)
        human.body = SimpleNamespace(ik=SimpleNamespace())
        human.natural = SimpleNamespace(bowl_grasps={})
        human.extra_rot = dict(l=None, r=None)
        human.wrist_rotation = dict(l=None, r=None)
        human.data, human.log = SimpleNamespace(time=0.0), []
        seen = []

        def moved(*args):
            seen.append(hr.IK_POSITION)
            return [], [], "ok"

        old = hr.IK_POSITION
        with patch.object(sk.sh.ScriptedPickPlaceHuman, "_move", side_effect=moved):
            human._move({"l": {"x": 0.0}}, {})
            human.natural.bowl_grasps = {"l": object()}
            human._move({"l": {"x": 0.0}}, {})
            self.assertEqual(hr.IK_POSITION, old)
            human._move({"l": {"x": float("nan")}}, {})
            self.assertEqual(hr.IK_POSITION, old)
            human.natural.bowl_grasps = {}
            human.precise_motion = True
            human._move({"l": {"x": 0.0}}, {})
            human.precise_motion = False
            human._move({"l": {"x": 0.0}}, {})
        self.assertEqual(seen, [old, 10.0, 10.0, old])
        profiles = [event for event in human.log if event["kind"] == "ik_profile"]
        self.assertEqual(profiles[0]["position_weight"], old)
        self.assertEqual(profiles[1]["position_weight"], 10.0)
        self.assertEqual(profiles[-1]["position_weight"], old)
        with patch.object(sk.sh.ScriptedPickPlaceHuman, "_move", side_effect=RuntimeError("failed solve")):
            with self.assertRaises(RuntimeError):
                human._move({"l": {"x": 0.0}}, {})
        self.assertEqual(hr.IK_POSITION, old)

    def test_precision_weight_covers_retreat_without_changing_other_skills(self):
        from cooke.human import human_retarget as hr

        human = sk.HumanMotionController.__new__(sk.HumanMotionController)
        human.natural = SimpleNamespace(bowl_grasps={})
        human.body = SimpleNamespace(ik=SimpleNamespace())
        human.data, human.log = SimpleNamespace(time=0.0), []
        old = hr.IK_POSITION
        seen = []

        def retract():
            seen.append(hr.IK_POSITION)
            return []

        with patch.object(sk.sh.ScriptedPickPlaceHuman, "_retract_frames", side_effect=retract):
            human._retract_frames()
            human.natural.bowl_grasps = {"l": object()}
            human._retract_frames()
        self.assertEqual(seen, [old, 10.0])
        self.assertEqual(hr.IK_POSITION, old)

    def test_empty_hand_restores_relaxed_shape_before_return(self):
        human = sk.HumanMotionController.__new__(sk.HumanMotionController)
        human.natural = SimpleNamespace(
            bowl_grasps={"l": object()}, kind={"l": "flat"}, item={"l": "piece"}, upright={"l": False}
        )
        human.body = SimpleNamespace(closure={"l": 0.6}, engaged={"l": None, "r": None}, held={"l": None, "r": None})
        human.extra_rot, human.wrist_rotation = {}, {}
        human.attached, human.retract = {}, False
        human._finish(1.0)
        self.assertFalse(human.natural.bowl_grasps)
        self.assertEqual(human.natural.kind["l"], "top")
        self.assertIsNone(human.natural.item["l"])
        self.assertEqual(human.body.closure["l"], 0.0)
        self.assertTrue(human.precise_motion)
        self.assertEqual(human.state, "done")


class OwnerMotionTests(unittest.TestCase):
    def test_toast_uses_close_sandwich_rack_point_with_right_hand(self):
        scene = SimpleNamespace(
            data=None,
            engine=SimpleNamespace(
                state=dict(toast_levels={"slice": 0}),
                profile=dict(toast="none"),
                assembly=lambda: {"closed": False},
            ),
            finger_touch=lambda name: False,
            toaster="toaster",
            breads=lambda colour: ["slice"],
            centre=lambda name: np.array([0.3, 0.2, 0.9]),
            top=lambda name: 1.0,
            box=lambda name: (np.array([0.25, 0.15, 0.8]), np.array([0.35, 0.25, 1.0])),
        )
        with (
            patch(
                "cooke.human.human_recovery.SkillRecovery.wrap",
                lambda self, phases: phases,
            ),
            patch.object(skill_geometry, "in_rack", return_value=True),
            patch.object(skill_phases, "away_from_bottles", return_value="slice"),
            patch.object(skill_geometry, "free_slot", return_value={"centre": np.array([0.1, 0.2, 0.9])}),
            patch.object(skill_geometry, "bottom_bread", return_value="bottom"),
            patch.object(sandwich_skills, "_lay_slice", return_value=[]) as lay,
        ):
            for colour in ("white", "brown"):
                close_h = SimpleNamespace(grab_points={})
                toast_h = SimpleNamespace(grab_points={}, force_side=None)
                sk.plan(f"CloseSandwich_{colour}", scene, close_h)
                self.assertFalse(lay.call_args.kwargs["level_before_carry"])
                phases, _ = sk.plan(f"ToastBread_{colour}", scene, toast_h)
                np.testing.assert_allclose(toast_h.grab_points["slice"](), close_h.grab_points["slice"]())
                np.testing.assert_allclose(toast_h.grab_points["slice"](), [0.3, 0.2, 0.988])
                phases[0]["fn"](toast_h)
                self.assertEqual(toast_h.force_side, "r")
                self.assertEqual(phases[1]["kind"], "stance")
                self.assertEqual(phases[1]["side"](toast_h), "r")
                prepared = []
                toast_h.frame = SimpleNamespace(point=lambda p: p)
                toast_h.body = SimpleNamespace(closure={"r": 0.0})
                toast_h.natural = SimpleNamespace(
                    classify=lambda side, item: None,
                    grasp_frame=lambda side, point: (np.eye(3), np.zeros(3)),
                    prepare_bowl_hand=prepared.append,
                    index_pinches={"r": SimpleNamespace(closure_for=lambda width: 0.6)},
                    width={"r": 0.025},
                    bowl_grasps={},
                )
                phases[2]["fn"](toast_h)
                self.assertEqual(prepared, ["r"])
                np.testing.assert_array_equal(toast_h.natural.bowl_grasps["r"][0], np.eye(3))
                self.assertAlmostEqual(toast_h.body.closure["r"], 0.52)
                np.testing.assert_allclose(toast_h.grab_points["slice"](), close_h.grab_points["slice"]())

    def test_mayonnaise_steps_before_left_hand_reach(self):
        scene = SimpleNamespace(
            data=None,
            engine=SimpleNamespace(assembly=lambda: {"closed": False}),
            of=lambda ingredient: ["mayo"],
            centre=lambda name: np.array([0.3, 0.2, 0.9]),
            box=lambda name: (np.array([0.25, 0.15, 0.8]), np.array([0.35, 0.25, 1.0])),
        )
        with (
            patch(
                "cooke.human.human_recovery.SkillRecovery.wrap",
                lambda self, phases: phases,
            ),
            patch.object(skill_geometry, "bottom_bread", return_value="bottom"),
            patch.object(skill_geometry, "carry_path", return_value=dict(out=[], back=[], bottom_z=1.2)),
            patch.object(skill_geometry, "bystanders", return_value={}),
        ):
            human = SimpleNamespace(natural=None, force_side=None)
            phases, _ = sk.plan("SqueezeSauce_mayonnaise", scene, human)
            self.assertEqual(phases[0]["kind"], "stance")
            self.assertEqual(phases[0]["side"](human), "l")
            self.assertEqual(human.force_side, "l")
            self.assertGreater(phases[0]["max_step"], 0.3)


if __name__ == "__main__":
    unittest.main()
