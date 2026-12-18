"""Geometry counterexamples and production search/native scene interfaces."""

from itertools import count
from types import SimpleNamespace as NS
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cooke.tasks.smores.discard_motion import (
    Box, Budget, MAX_CANDIDATES, MAX_PREVIEWS, Scene, destinations,
    orientations, overlaps, select_route, supported, swept_poses,
    MotionRejection, route_priority, supported_center,
)


def box(name, center, half, role="obstacle", yaw=0.):
    return Box(name, np.asarray(center, float), Rotation.from_euler("z", yaw).as_matrix(),
               np.asarray(half, float), role)


class GeometryCounterexamples(unittest.TestCase):
    def setUp(self):
        self.rod = box("rod", [0, 0, 0], [.2, .003, .003], "rod")
        self.food = box("food", [0, 0, 0], [.02, .02, .005], "food")
        self.top = box("worktop", [.61, 0, -.025], [.41, .58, .025])
        self.y = Rotation.from_euler("z", np.pi/2).as_matrix()

    def test_mid_sweep_obstacle_is_detected_when_endpoints_are_free(self):
        obstacle = box("thin post", [0, 0, .1], [.002, .03, .03])
        start, end = (np.array([-.4, 0, .1]), np.eye(3)), (np.array([.4, 0, .1]), np.eye(3))
        self.assertFalse(overlaps(self.rod.at(*start), obstacle))
        self.assertFalse(overlaps(self.rod.at(*end), obstacle))
        self.assertTrue(any(overlaps(self.rod.at(*p), obstacle) for p in swept_poses(start, end, .201)))

    def test_rotating_tip_sweep_is_sampled(self):
        start, end = (np.array([0., 0., .1]), np.eye(3)), (np.array([0., 0., .1]), self.y)
        points = list(swept_poses(start, end, .201))
        tips = [p+r[:, 0]*.2 for p, r in points]
        self.assertLessEqual(max(np.linalg.norm(b-a) for a, b in zip(tips, tips[1:])), .01+1e-8)
        post = box("tip obstacle", [.1414, .1414, .1], [.008, .008, .02])
        self.assertTrue(any(overlaps(self.rod.at(*pose), post) for pose in points))

    def test_food_hood_collision_is_not_reduced_to_rod_centerline(self):
        hood = box("hood", [0, 0, .02], [.03, .03, .01])
        pose = (np.array([0., 0., .007]), np.eye(3))
        self.assertFalse(overlaps(self.rod.at(*pose), hood))
        self.assertTrue(overlaps(self.food.at(*pose), hood))

    def test_authored_overhang_is_supported_but_other_edges_are_not(self):
        pose = (np.array([.3075, -.49, .007]), self.y)
        self.assertTrue(supported([self.rod, self.food], pose, [self.top], .11)[0])
        self.assertFalse(supported([self.rod, self.food], pose, [self.top], .05)[0])
        self.assertFalse(supported([self.rod, self.food], (pose[0], np.eye(3)), [self.top], .11)[0])
        self.assertFalse(supported([self.rod, self.food], (np.array([.3075, -.59, .007]), self.y),
                                   [self.top], .2)[0])

    def test_center_inside_does_not_certify_upright_or_food_overhang(self):
        upright = Rotation.from_euler("y", np.pi/2).as_matrix()
        self.assertFalse(supported([self.rod], (np.array([.3, -.49, .007]), upright), [self.top], .11)[0])
        far_food = box("food", [.19, 0, 0], [.02, .02, .005], "food")
        reverse = Rotation.from_euler("z", -np.pi/2).as_matrix()
        self.assertFalse(supported([self.rod, far_food], (np.array([.3, -.49, .007]), reverse),
                                   [self.top], .11)[0])

    def test_inverted_level_rod_is_not_forced_to_preserve_a_signed_up_axis(self):
        inverted = self.y @ Rotation.from_euler("x", np.pi).as_matrix()
        self.assertTrue(supported([self.rod, self.food], (np.array([.3075, -.49, .007]), inverted),
                                  [self.top], .11)[0])

    def test_achieved_long_payload_is_aligned_inward_without_relaxing_support(self):
        zone = dict(center_xy_m=[.2775, -.49], size_xyz_m=[.145, .10, 0.],
                    rod_end_past_table_y_m=.09)
        rod = box("rod", [0, 0, 0], [.18746, .003, .003], "rod")
        preferred = np.array([.25765, -.49])
        pose = (np.r_[preferred, .01], self.y)
        self.assertFalse(supported([rod, self.food], pose, [self.top], .09)[0])
        target = supported_center([rod, self.food], self.y, [self.top], zone, preferred, .035)
        self.assertGreater(target[1], preferred[1])
        self.assertTrue(supported([rod, self.food], (np.r_[target, .01], self.y), [self.top], .09)[0])
        self.assertTrue(np.all(np.abs(target-np.array(zone["center_xy_m"])) < [.0725, .05]))

    def test_support_alignment_is_translation_equivariant_and_preserves_food_footprint(self):
        zone = dict(center_xy_m=[.2775, -.49], size_xyz_m=[.145, .10, 0.],
                    rod_end_past_table_y_m=.11)
        preferred = np.array([.2475, -.49])
        original = supported_center([self.rod, self.food], self.y, [self.top], zone, preferred, .035)
        shift = np.array([1.3, -.8])
        top = box("translated", self.top.center+np.r_[shift, 0.], self.top.half)
        shifted_zone = dict(zone, center_xy_m=(np.array(zone["center_xy_m"])+shift).tolist())
        shifted = supported_center([self.rod, self.food], self.y, [top], shifted_zone, preferred+shift, .035)
        np.testing.assert_allclose(shifted, original+shift)
        far_food = box("food", [-.4, 0, 0], [.02, .02, .005], "food")
        self.assertIsNone(supported_center([self.rod, far_food], self.y, [self.top], zone, preferred, .035))

    def test_no_feasible_center_does_not_expand_region_or_bridge_separate_supports(self):
        zone = dict(center_xy_m=[.2775, -.49], size_xyz_m=[.02, .01, 0.],
                    rod_end_past_table_y_m=0.)
        self.assertIsNone(supported_center([self.rod], self.y, [self.top], zone, [.2775, -.49], .035))
        separated = [box("left", [-.3, 0, 0], [.1, .1, .01]),
                     box("right", [.3, 0, 0], [.1, .1, .01])]
        self.assertIsNone(supported_center([self.rod], np.eye(3), separated,
            dict(center_xy_m=[0, 0], size_xyz_m=[1, 1, 0]), [0, 0], .035))

    def test_obb_does_not_invent_collision_from_large_rotated_aabb(self):
        a = box("diagonal rod", [0, 0, 0], [.2, .003, .003], yaw=np.pi/4)
        b = box("near corner", [.12, -.12, 0], [.01, .01, .01])
        self.assertFalse(overlaps(a, b))

    def test_candidates_stay_inside_existing_region_and_preserve_orientation_option(self):
        zone = dict(center_xy_m=[.2775, -.49], size_xyz_m=[.145, .1, 0.],
                    lanes_xy_m=[[.2475, -.49], [.3075, -.49]])
        choices = destinations(zone)
        self.assertLessEqual(len(choices), 6)
        self.assertTrue(np.allclose(choices[0], [.2475, -.49]))
        self.assertTrue(all(np.all(np.abs(p-np.array(zone["center_xy_m"])) < [.0725, .05]) for p in choices))
        current = Rotation.from_euler("xyz", [.08, -.03, .2]).as_matrix()
        frames = orientations(current, self.y)
        self.assertTrue(any(np.array_equal(frame, current) for frame in frames))
        self.assertTrue(any(np.allclose(frame, self.y) for frame in frames))
        self.assertTrue(any(np.allclose(p, [.2475, -.47]) for p in choices))
        self.assertTrue(any(np.allclose(p, [.3075, -.47]) for p in choices))


class BoundedSearch(unittest.TestCase):
    def test_posture_reset_requires_self_body_or_native_reach_and_defaults_off(self):
        from cooke.tasks.smores.rod_obstruction import (
            posture_regrasp_candidate, start_rod_clearance,
        )
        own = {5, 6}
        self.assertTrue(posture_regrasp_candidate([dict(blocker=dict(type="actor", body_id=5))], own))
        self.assertFalse(posture_regrasp_candidate([dict(blocker=dict(type="actor", body_id=90))], own))
        self.assertFalse(posture_regrasp_candidate([dict(blocker=dict(type="skewer", body_id=5))], own))
        self.assertFalse(posture_regrasp_candidate([dict(failure_type="unsupported_footprint", reason="unsupported")], own))
        self.assertTrue(posture_regrasp_candidate([dict(failure_type="native_motion_or_release_constraint",
            reason="right hand pose unreachable")], own))
        motion = NS(s=NS(runtime=NS(package=dict(runtime=dict(human_obstruction_recovery=dict(enabled=True))))))
        self.assertIsNone(start_rod_clearance(motion, None))

    def test_recovery_reacquires_same_rod_before_same_original_motion(self):
        from unittest.mock import patch
        from cooke.tasks.smores.rod_obstruction import RodRecovery
        calls = []
        human = NS(attached={}, _emit=lambda *a, **kw: None)
        skills = NS(human=human, continuation=lambda phases: phases,
                    call=lambda fn: dict(kind="call", fn=fn))
        motion = NS(binding=dict(task="DiscardSkewer", actor="0", item="01",
                                 preview_profiles=[dict(wall_s=2.)]), item="01", task="DiscardSkewer",
            scene=NS(carried={"rod", "food"}), budget=Budget(previews=12), used={"old"},
            phases=lambda: [dict(kind="call", name="same_original_motion",
                                 fn=lambda h: calls.append(("original", sorted(h.attached))))])
        runtime = NS(pos=lambda _: np.zeros(3), data=NS(time=0., contact=[], ncon=0),
                     sessions=NS(state={"01": dict(dose=31.)}), actors=[], body=lambda name: 1,
                     claims=NS(owners=lambda key: set()),
                     _drop=lambda *args: calls.append(("drop", args[1])))
        adapter = NS(motion=motion, item="rod", skills=skills, human=human, runtime=runtime,
                     binding={}, actor="0", config=dict(world_time_s=120., max_clearances=3))
        recovery = RodRecovery(adapter)
        def capture(skills, task, item, binding):
            calls.append((task, item, binding))
            return [dict(kind="call", name="ordinary_reacquire",
                         fn=lambda h: h.attached.update(rod=("l", np.zeros(3), np.eye(3))))]
        with patch("cooke.tasks.smores.rod_obstruction.RepairSkills._plan", capture):
            phases = recovery.make_phases()
        self.assertEqual(phases[0]["name"], "ordinary_reacquire")
        self.assertEqual(phases[-1]["name"], "same_original_motion")
        self.assertNotIn("rod", human.attached)
        self.assertEqual(calls[0][:2], ("RecoverReleasedSkewer", "01"))
        for phase in phases:
            phase["fn"](human)
        self.assertEqual(calls[-1], ("original", ["rod"]))
        self.assertIn(("drop", "compound_support"), calls)
        self.assertEqual(recovery.info["compound_budget"]["preview_wall_s"], 2.)
        self.assertEqual(motion.binding["task"], "DiscardSkewer")
        self.assertEqual(motion.budget.previews, 0)
        self.assertEqual(motion.used, set())

    def test_first_twelve_cover_orientations_paths_and_authored_direct_destinations(self):
        original = [(r, d, p) for r in range(6) for d in range(6) for p in range(3)]
        ordered = sorted(original, key=lambda row: route_priority(*row, 6))
        self.assertEqual(set(original), set(ordered))
        first = ordered[:MAX_PREVIEWS]
        self.assertEqual({r for r, d, p in first}, set(range(6)))
        self.assertEqual({p for r, d, p in first}, {0, 1, 2})
        self.assertTrue(all((0, d, 0) in first for d in range(6)))
        self.assertIn((0, 2, 0), first)

    def test_structured_rejection_survives_budget_copy_and_json(self):
        from copy import deepcopy
        import json
        budget = Budget()
        reason = MotionRejection("shaft intersects unnamed geometry", failure_type="collision",
            blocker=dict(geom_id=6, geom_name=None, body_name="counter", type="fixed", owners=[]))
        budget.reject("route", reason, stage="native_preview")
        row = json.loads(json.dumps(deepcopy(budget.rejected)))[0]
        self.assertEqual(row["blocker"]["geom_id"], 6)
        self.assertEqual(row["blocker"]["type"], "fixed")
        self.assertEqual(row["reason"], str(reason))

    def test_blocked_lane_then_native_rejected_route_then_real_alternate(self):
        occupied = box("occupied lane", [0, 0, 0], [.02, .02, .02])
        poses = [(np.array([x, 0., 0.]), np.eye(3)) for x in (0., .1, .2)]
        candidate = box("carried food", [0, 0, 0], [.02, .02, .02], "food")
        tested = []

        def geometry(pose):
            return "occupied" if overlaps(candidate.at(*pose), occupied) else None

        def preview(pose):
            tested.append(pose[0][0])
            return (pose[0][0] > .15, "native wrist limit")

        budget = Budget()
        identifier, route = select_route([(str(i), p) for i, p in enumerate(poses)], geometry, preview, budget)
        self.assertEqual(identifier, "2")
        self.assertEqual(tested, [.1, .2])
        self.assertEqual([r["stage"] for r in budget.rejected], ["geometry", "native_preview"])

    def test_all_occupied_returns_no_destination_with_finite_diagnostics(self):
        budget = Budget()
        identifier, route = select_route(((str(i), i) for i in count()), lambda _: "occupied",
                                          lambda _: self.fail("occupied route reached native preview"), budget)
        self.assertIsNone(route)
        self.assertIsNone(identifier)
        self.assertEqual(budget.candidates, MAX_CANDIDATES)
        self.assertEqual(len(budget.rejected), MAX_CANDIDATES)

    def test_preview_budget_is_shared_across_replans(self):
        budget = Budget()
        for _ in range(3):
            select_route(((str(i), i) for i in count()), lambda _: None, lambda _: (False, "unreachable"), budget)
        self.assertEqual(budget.previews, MAX_PREVIEWS)
        self.assertEqual(budget.candidates, MAX_PREVIEWS)


class MeasuredHandTransform(unittest.TestCase):
    def test_production_object_target_preserves_both_hands_and_full_measured_offsets(self):
        from cooke.tasks.smores.skills_base import SmoresSkills

        desired = Rotation.from_euler("xyz", [.03, -.04, 1.1]).as_matrix()
        target = np.array([.3, -.47, .02])
        pinch_offset = np.array([.01, -.02, -.05])
        for hand in ("l", "r"):
            for offset in (-.185, .173):
                relative_position = np.array([offset, .012, -.035])
                relative_rotation = Rotation.from_euler("xyz", [.5, -.2, .7]).as_matrix()
                h = NS(holding=lambda _: hand, attached={"rod": (hand, relative_position, relative_rotation)},
                       wrist_rotation={}, frame=NS(rotation=lambda r: r, point=lambda p: p),
                       body=NS(grasp_offset=lambda _: pinch_offset))
                command = SmoresSkills.object_to(None, "rod", lambda _: target, object_rotation=desired)(h)
                self.assertEqual(set(command), {hand})
                wrist_rotation = h.wrist_rotation[hand]
                wrist_position = np.array([command[hand][axis] for axis in ("x", "y", "z")])-wrist_rotation@pinch_offset
                np.testing.assert_allclose(wrist_position+wrist_rotation@relative_position, target, atol=1e-12)
                np.testing.assert_allclose(wrist_rotation@relative_rotation, desired, atol=1e-12)
                np.testing.assert_array_equal(h.attached["rod"][1], relative_position)
                np.testing.assert_array_equal(h.attached["rod"][2], relative_rotation)

    def test_recovery_wrist_cap_is_per_command_and_does_not_change_normal_targets(self):
        from cooke.tasks.smores.discard_motion import DiscardMotion
        from cooke.tasks.smores.skills_base import SmoresSkills

        runtime = NS(items={"01": dict(skewer="rod")}, package=dict(runtime=dict(skills={})))
        skills = NS(runtime=runtime, object_to=lambda *a, **kw: SmoresSkills.object_to(None, *a, **kw))
        motion = DiscardMotion(skills, "01", {})
        motion.hand = "l"
        h = NS(holding=lambda _: "l", attached={"rod": ("l", np.array([.18, 0., 0.]), np.eye(3))},
               wrist_rotation={}, frame=NS(rotation=lambda r: r, point=lambda p: p),
               body=NS(grasp_offset=lambda _: np.zeros(3)))
        target = np.array([.3, -.47, .01])
        command = motion.command_pose(h, target, np.eye(3))
        self.assertAlmostEqual(command["l"]["accuracy"]["rotation_rad"], np.deg2rad(8.))
        self.assertNotIn("position_m", command["l"]["accuracy"])
        ordinary = skills.object_to("rod", lambda _: target, object_rotation=np.eye(3))(h)
        self.assertNotIn("accuracy", ordinary["l"])
        for axis in ("x", "y", "z"):
            self.assertEqual(command["l"][axis], ordinary["l"][axis])
        with self.assertRaises(ValueError):
            DiscardMotion(skills, "01", dict(human_recovery_wrist_error_deg=9.))

    def test_full_payload_clearance_vertices_use_measured_wrist_frame(self):
        from cooke.tasks.smores.discard_motion import DiscardMotion
        from cooke.tasks.smores.skills_base import SmoresSkills

        runtime = NS(items={"01": dict(skewer="rod")}, package=dict(runtime=dict(skills={})))
        skills = NS(runtime=runtime, surface=0., object_to=lambda *a, **kw: SmoresSkills.object_to(None, *a, **kw))
        motion = DiscardMotion(skills, "01", {})
        motion.hand = "r"
        relative_p = np.array([.12, -.07, -.19])
        relative_r = Rotation.from_euler("xyz", [.2, -.4, .8]).as_matrix()
        motion.grasp = ("r", relative_p, relative_r)
        payload = [box("shaft", [0, 0, 0], [.2, .003, .003], "rod"),
                   box("mounted food", [.01, 0, 0], [.02, .02, .005], "food")]
        motion.scene = NS(payload=payload)
        h = NS(holding=lambda _: "r", attached={"rod": motion.grasp}, wrist_rotation={},
               frame=NS(rotation=lambda r: r, point=lambda p: np.asarray(p)+[0., 0., .965]),
               body=NS(grasp_offset=lambda _: np.zeros(3), hand_rotation=lambda _: rotation@relative_r.T))
        point = np.array([.3, -.47, .1])
        rotation = Rotation.from_euler("z", -1.2).as_matrix()
        command = motion.command_pose(h, point, rotation)
        vertices = np.asarray(command["r"]["payload_clearance"]["vertices"])
        wrist_rotation = rotation@relative_r.T
        wrist_position = point-wrist_rotation@relative_p
        expected = np.vstack([local.at(point, rotation).points() for local in payload])
        np.testing.assert_allclose(vertices@wrist_rotation.T+wrist_position, expected, atol=1e-12)
        self.assertAlmostEqual(command["r"]["payload_clearance"]["floor"], .995)
        lowered = motion.command_pose(h, point, rotation, lower=True)
        self.assertAlmostEqual(lowered["r"]["payload_clearance"]["floor"], .966)

    def test_soft_wrist_translation_uses_achieved_frame_not_requested_frame(self):
        from cooke.tasks.smores.discard_motion import DiscardMotion
        from cooke.tasks.smores.skills_base import SmoresSkills

        runtime = NS(items={"01": dict(skewer="rod")}, package=dict(runtime=dict(skills={})))
        skills = NS(runtime=runtime, object_to=lambda *a, **kw: SmoresSkills.object_to(None, *a, **kw))
        motion = DiscardMotion(skills, "01", {})
        motion.hand = "l"
        achieved = Rotation.from_euler("xyz", [.1, -.2, .3]).as_matrix()
        offset = np.array([.01, -.02, -.04])
        motion.grasp = ("l", np.array([.18, .02, -.01]), np.eye(3))
        h = NS(holding=lambda _: "l", attached={"rod": motion.grasp}, wrist_rotation={},
               frame=NS(rotation=lambda r: r, point=lambda p: p),
               body=NS(grasp_offset=lambda _: offset, hand_rotation=lambda _: achieved))
        point = np.array([.3, -.47, .04])
        command = motion.command_pose(h, point, Rotation.from_euler("z", 1.5).as_matrix())["l"]
        pinch = np.array([command[key] for key in ("x", "y", "z")])
        np.testing.assert_allclose(pinch-achieved@offset+achieved@motion.grasp[1], point)
        self.assertTrue(h.soft_wrist_turns)


class NativeSceneFootprint(unittest.TestCase):
    def test_vector_broadphase_matches_scalar_first_blocker_on_current_geometry(self):
        skills = self.make()
        model, data = skills.model, skills.data
        support = model.geom("kitchen_preparation_counter_top_0").id
        skills.runtime.items["02"] = dict(skewer="other_rod", marshmallow="food")
        skills.runtime.actors = [dict(id="peer", human=NS(attached={"other_rod": ("r",)}))]
        scene = Scene(skills, "01", "r", {support})

        def scalar(pose, live, include_self, allow_support):
            for local in scene.payload:
                payload = local.at(*pose)
                for geom in scene.ids if include_self else scene.external:
                    obstacle = scene.box(geom, live)
                    if allow_support and geom in scene.support_geoms and (
                            payload.points()[:, 2].min() >= obstacle.points()[:, 2].max()-.003):
                        continue
                    if overlaps(payload, obstacle):
                        detail = scene.blocker(geom, local.role)
                        detail["payload_geom_id"] = local.geom
                        return MotionRejection(f"{local.role} intersects {obstacle.name}",
                            failure_type="collision", blocker=detail)
            return None

        rng = np.random.default_rng(20261109)
        poses = [(np.array([0., 0., z]), np.eye(3)) for z in (.005, .008, .01, .011)]
        poses += [(np.array([-.8, 0., .5]), np.eye(3)), (np.array([.1, .1, .1]), np.eye(3))]
        poses += [(np.array([.1+.4-.001+delta, .1, .1]), np.eye(3)) for delta in (-1e-12, 0., 1e-12)]
        poses += [(rng.uniform([-1., -.6, -.04], [1., .6, .65]),
                   Rotation.from_euler("xyz", rng.uniform(-np.pi, np.pi, 3)).as_matrix()) for _ in range(48)]
        scratch = mujoco.MjData(model)
        mujoco.mj_forward(model, scratch)
        for pass_id, live in enumerate((data, scratch)):
            if pass_id:
                body = model.body("other_rod").id
                adr = int(model.jnt_qposadr[int(model.body_jntadr[body])])
                live.qpos[adr:adr+3] = [.3, -.2, .2]
                live.qpos[adr+3:adr+7] = Rotation.from_euler("xyz", [.2, -.3, .7]).as_quat()[[3, 0, 1, 2]]
                model.geom_aabb[model.geom("other_shaft").id, :3] = [.03, -.02, .01]
                model.body_pos[model.body("base").id, 0] += .25
                mujoco.mj_forward(model, live)
            for pose in poses:
                for include_self in (False, True):
                    for allow_support in (False, True):
                        expected = scalar(pose, live, include_self, allow_support)
                        actual = scene.obstacle(pose, live, include_self, allow_support)
                        self.assertEqual(str(actual) if actual else None, str(expected) if expected else None)
                        self.assertEqual(getattr(actual, "evidence", None), getattr(expected, "evidence", None))
                        if actual is not None:
                            self.assertIn(actual.evidence["blocker"]["payload_geom_id"],
                                          {box.geom for box in scene.payload})

    def test_intended_support_contact_is_narrow_and_keeps_deep_penetration_blocked(self):
        skills = self.make()
        support = skills.model.geom("kitchen_preparation_counter_top_0").id
        scene = Scene(skills, "01", "r", {support})
        near = (np.array([0., 0., .008]), np.eye(3))
        self.assertIn("counter", scene.obstacle(near))
        self.assertIsNone(scene.obstacle(near, allow_support_contact=True))
        deep = (np.array([0., 0., .005]), np.eye(3))
        self.assertIn("counter", scene.obstacle(deep, allow_support_contact=True))

    def make(self):
        xml = '''<mujoco><worldbody>
          <geom name="kitchen_preparation_counter_top_0" type="box" size=".5 .5 .025" pos="0 0 -.025"/>
          <body name="base" pos="-.8 0 .5"><geom name="torso" size=".1"/>
            <body name="r_hand_pitch"><geom name="finger" size=".01"/></body></body>
          <body name="rod" pos="0 0 .1"><freejoint/><geom name="shaft" type="box" size=".2 .003 .003" mass=".01"/></body>
          <body name="food" pos="0 0 .1"><freejoint/><geom name="food_geom" type="box" size=".02 .02 .01" mass=".01"/></body>
          <body name="other_rod" pos=".1 .1 .1"><freejoint/><geom name="other_shaft" type="box" size=".2 .003 .003" mass=".01"/></body>
        </worldbody><equality><weld body1="rod" body2="food"/></equality></mujoco>'''
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        rt = NS(items={"01": dict(skewer="rod", marshmallow="food")}, body=lambda n: m.body(n).id)
        human = NS(item_geoms={n: [m.geom(g).id] for n, g in (("rod", "shaft"), ("food", "food_geom"))},
                   hand_geoms={"r": [m.geom("finger").id]})
        skills = NS(runtime=rt, model=m, data=d, human=human, surface=0.,
                    position=lambda n: d.xpos[m.body(n).id].copy(),
                    rotation=lambda n: d.xmat[m.body(n).id].reshape(3, 3).copy())
        return skills

    def test_clear_hover_does_not_certify_an_occupied_landing_footprint(self):
        skills = self.make()
        model, data = skills.model, skills.data
        body = model.body("other_rod").id
        qadr = int(model.jnt_qposadr[int(model.body_jntadr[body])])
        data.qpos[qadr:qadr+3] = [.1, .1, .007]
        mujoco.mj_forward(model, data)
        scene = Scene(skills, "01", "r")
        release = (np.array([0., .1, .03]), np.eye(3))
        self.assertIsNone(scene.obstacle(release))
        self.assertIn("other_shaft", scene.landing(release))

    def test_real_active_weld_defines_payload_and_fall_is_not_reversed(self):
        skills = self.make()
        before = skills.data.eq_active.copy()
        scene = Scene(skills, "01", "r")
        self.assertEqual({b.role for b in scene.payload}, {"rod", "food"})
        np.testing.assert_array_equal(skills.data.eq_active, before)
        skills.data.eq_active[:] = 0
        fallen = Scene(skills, "01", "r")
        self.assertEqual({b.role for b in fallen.payload}, {"rod"})
        self.assertIn(skills.model.geom("food_geom").id, fallen.external)
        self.assertFalse(any(skills.data.eq_active))

    def test_only_expected_holding_fingers_are_exempt_not_other_rods_or_body(self):
        skills = self.make()
        scene = Scene(skills, "01", "r")
        self.assertNotIn(skills.model.geom("finger").id, scene.ids)
        self.assertIn(skills.model.geom("torso").id, scene.ids)
        self.assertIn(skills.model.geom("other_shaft").id, scene.external)
        pose = (np.array([.1, .1, .1]), np.eye(3))
        self.assertIn("other_shaft", scene.obstacle(pose))

    def test_blocker_identity_distinguishes_actor_support_and_movable_owner(self):
        skills = self.make()
        scene = Scene(skills, "01", "r")
        model = skills.model
        self.assertEqual(scene.blocker(model.geom("torso").id, "rod")["type"], "actor")
        self.assertEqual(scene.blocker(model.geom("kitchen_preparation_counter_top_0").id, "rod")["type"], "support")
        other = model.geom("other_shaft").id
        self.assertEqual(scene.blocker(other, "rod")["type"], "unregistered_movable")
        skills.runtime.materials = {"other_rod": {}}
        skills.runtime.actors = [dict(id="peer", human=NS(attached={"other_rod": ("r",)}))]
        detail = scene.blocker(other, "rod")
        self.assertEqual(detail["type"], "material")
        self.assertEqual(detail["item"], "other_rod")
        self.assertEqual(detail["owners"], ["actor:peer"])
        self.assertTrue(detail["clearance_requires_capability"])


if __name__ == "__main__":
    unittest.main()
