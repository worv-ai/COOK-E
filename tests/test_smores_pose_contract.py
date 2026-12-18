"""API-free native product checks and nonidentity world/person grasp tracking."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from test_smores_free_board import fixture
from cooke.tasks.smores.pose_contract import (
    broad_face, build_pose_snapshot, material_defects, material_face_status,
    obb_signed_separation, object_tracking,
)
from cooke.tasks.smores.skills_base import SmoresSkills
from cooke.tasks.smores.repair import RepairSkills
from cooke.human.scripted_human import HumanFrame


def enable(runtime):
    runtime.package = dict(runtime=dict(assembly=dict(broad_face=dict(
        enabled=True, max_tilt_deg=10., max_relative_tilt_deg=10.))))
    return runtime


class PoseContract(unittest.TestCase):
    def test_native_free_xy_yaw_and_both_equivalent_faces(self):
        for yaw in (.13, .63, np.pi/2, 2.4):
            rt = enable(fixture(positions=((.123, -.07, yaw),)))
            self.assertTrue(rt.goal()["satisfied"], rt.goal())
            rt.reconcile_slots(rt.data.time)
            self.assertTrue(rt.satisfied("PlaceChocolate", None, set(), dict(plate=1, material="chocolate0"))[0])
            status = material_face_status(rt, "chocolate0", "bottom0")
            self.assertTrue(status["satisfied"], status)
        self.assertLess(broad_face(Rotation.from_euler("x", 180, degrees=True).as_matrix(), [.034,.021,.007])[
            "tilt_from_horizontal_deg"], 1e-6)

    def test_native_supported_edge_rejected_at_every_shared_boundary(self):
        rt = enable(fixture())
        for name in ("top0", "rod0", "marsh0"):
            q = int(rt.model.jnt_qposadr[rt.model.body_jntadr[rt.body(name)]])
            rt.data.qpos[q] += .7
        q = int(rt.model.jnt_qposadr[rt.model.body_jntadr[rt.body("chocolate0")]] )
        rt.data.qpos[q:q+3] = [*rt.pos("bottom0")[:2], .026]
        rotation = Rotation.from_euler("x", 90, degrees=True).as_quat()
        rt.data.qpos[q+3:q+7] = rotation[[3,0,1,2]]
        mujoco.mj_forward(rt.model, rt.data)
        for _ in range(700):
            mujoco.mj_step(rt.model, rt.data)
            for name in ("bottom0", "chocolate0"):
                rt.history.stable(rt.data, rt.body(name))
        evidence = rt.placed("chocolate0", "bottom0", set())
        self.assertTrue(evidence["physical_placement_satisfied"], evidence)
        self.assertFalse(evidence["satisfied"], evidence)
        self.assertEqual(evidence["reason"], "unsupported_face")
        rt.sandwiches[1].update(bottom="bottom0", chocolate="chocolate0")
        self.assertFalse(rt.sandwich_facts(1)["checks"]["chocolate"])
        self.assertFalse(rt.satisfied("PlaceChocolate", None, set(), dict(plate=1, material="chocolate0"))[0])
        from cooke.tasks.smores.hr_recovery import support_invalidation
        invalid = support_invalidation(rt, "AssembleSkewer", "0", dict(plate=1), set())
        self.assertIn("chocolate", invalid["missing_native_checks"])
        self.assertFalse(rt.goal()["satisfied"])
        snapshot = build_pose_snapshot(rt, set())
        self.assertEqual(snapshot["route_status"], "unknown")
        self.assertTrue(any(row["object_ids"] == ["chocolate0"] for row in material_defects(snapshot)))
        self.assertTrue(snapshot["objects"]["chocolate0"]["support"]["support"]["supported"])

    def test_contact_up_is_not_broad_face_and_receiver_also_flat(self):
        rt = enable(fixture())
        original = rt.data.xmat[rt.body("bottom0")].copy()
        try:
            rt.data.xmat[rt.body("bottom0")] = Rotation.from_euler("y", 90, degrees=True).as_matrix().ravel()
            self.assertFalse(material_face_status(rt, "chocolate0", "bottom0")["satisfied"])
        finally:
            rt.data.xmat[rt.body("bottom0")] = original

    def test_default_other_task_unchanged(self):
        rt = fixture()
        self.assertEqual(material_face_status(rt, "chocolate0", "bottom0"), dict(enabled=False, satisfied=True))
        self.assertNotIn("broad_face", rt.placed("chocolate0", "bottom0"))

    def test_snapshot_is_read_only_and_does_not_call_yaw_a_defect(self):
        rt = enable(fixture(positions=((.12, .05, np.pi/2),)))
        rt.reconcile_slots(rt.data.time)
        before = tuple(value.copy() for value in (rt.data.qpos, rt.data.qvel, rt.data.eq_active))
        stacks, sessions = deepcopy(rt.sandwiches), deepcopy(rt.sessions.state)
        snap = build_pose_snapshot(rt, set())
        for actual, expected in zip((rt.data.qpos, rt.data.qvel, rt.data.eq_active), before):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(rt.sandwiches, stacks)
        self.assertEqual(rt.sessions.state, sessions)
        self.assertFalse(snap["defects"], snap["defects"])
        self.assertIsNone(snap["objects"]["rod0"]["visible"])
        self.assertEqual(snap["scene_token"], build_pose_snapshot(rt)["scene_token"])

    def test_3d_rotated_solids_require_height_and_concrete_sweep(self):
        def box(center, half, yaw=0):
            return dict(center_world_m=center, half_size_m=half,
                        rotation_world=Rotation.from_euler("z", yaw).as_matrix().tolist(), geometry_basis="exact_box")
        rod = box([0,0,.04], [.20,.002,.002], np.pi/2)
        self.assertGreater(obb_signed_separation(rod, box([0,0,.0], [.02,.02,.003])), 0)
        self.assertLess(obb_signed_separation(rod, box([0,.1,.04], [.01,.01,.01])), 0)
        self.assertGreater(obb_signed_separation(rod, box([.03,.1,.04], [.01,.01,.01])), 0)

    def test_object_to_nonidentity_person_and_measured_grasp(self):
        skills = object.__new__(SmoresSkills)
        frame = HumanFrame([.4,-.5], .73, -.9)
        relative_rotation = Rotation.from_euler("xyz", [.4,-.3,1.2]).as_matrix()
        relative_position, offset = np.array([.03,-.02,.04]), np.array([.01,.02,-.03])
        target = np.array([.7,.1,.04])
        desired = Rotation.from_euler("z", .23).as_matrix()
        human = SimpleNamespace(holding=lambda _: "r", frame=frame, wrist_rotation=dict(r=None),
                                attached=dict(rod=("r",relative_position,relative_rotation)),
                                body=SimpleNamespace(grasp_offset=lambda _: offset))
        axes = skills.object_to("rod", lambda _: target, object_rotation=desired)(human)["r"]
        wrist = frame.world_rotation(human.wrist_rotation["r"])
        pinch = frame.world_point([axes[key] for key in ("x","y","z")])
        origin = pinch - wrist@offset + wrist@relative_position
        row = object_tracking(origin, wrist@relative_rotation, target, desired)
        self.assertLess(row["position_error_m"], 1e-12)
        self.assertLess(row["rotation_error_deg"], 1e-5)
        wrong = object_tracking(origin, Rotation.from_euler("z", np.pi/2).as_matrix(), target, np.eye(3))
        self.assertAlmostEqual(wrong["undirected_axis_error_deg"], 90.)

    def test_material_lift_lazily_preserves_native_captured_tilt_and_offset_for_both_hands(self):
        relative = np.array([-.0497282214199399, -.04960834220657354, -.17216232260095898])
        relative_r = np.array([[.868773667739597, -.19265807751737235, .45619642634461555],
            [.2540840603667321, .9641356083888705, -.07670605519890446],
            [-.42505717793003217, .18255244124342096, .8865669752964096]])
        captured_r = np.array([[.9370587941953474, -.1067696083655192, -.33244708894895586],
            [.11279364047103475, .9936177286953618, -.0011848593001504391],
            [.3304518283962918, -.036387634599460525, .9431211635616092]])
        for side in ("l", "r"):
            with self.subTest(side=side):
                model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
                  <body name="piece"><freejoint/><geom type="box" size=".0225 .0225 .002" mass=".01"/></body>
                  <body name="wrist"><freejoint/><geom type="sphere" size=".01" mass=".1"/></body>
                  </worldbody></mujoco>''')
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                body = model.body("piece").id
                skills = object.__new__(RepairSkills)
                skills.position = lambda name: data.xpos[body].copy()
                skills.rotation = lambda name: data.xmat[body].reshape(3, 3).copy()
                skills.object_to = SmoresSkills.object_to.__get__(skills)
                command = skills.material_lift("piece")
                address = int(model.jnt_qposadr[model.body_jntadr[body]])
                data.qpos[address:address+3] = [.3066980376800221, -.07998180458371232, -.0038578125192696433]
                data.qpos[address+3:address+7] = Rotation.from_matrix(captured_r).as_quat()[[3, 0, 1, 2]]
                mujoco.mj_forward(model, data)
                start, desired_r = skills.position("piece"), skills.rotation("piece")
                frame, offset = HumanFrame([.4, -.5], .73, -.9), np.array([.01, .02, -.03])
                human = SimpleNamespace(holding=lambda name: side, frame=frame,
                    wrist_rotation={side: np.eye(3)}, attached={"piece": (side, relative, relative_r)},
                    body=SimpleNamespace(grasp_offset=lambda hand: offset))
                axes = command(human)[side]
                self.assertTrue(axes["retain_stance"])
                wrist_r = frame.world_rotation(human.wrist_rotation[side])
                pinch = frame.world_point([axes[key] for key in ("x", "y", "z")])
                wrist = model.body("wrist").id
                q = int(model.jnt_qposadr[model.body_jntadr[wrist]])
                data.qpos[q:q+3] = pinch-wrist_r@offset
                data.qpos[q+3:q+7] = Rotation.from_matrix(wrist_r).as_quat()[[3, 0, 1, 2]]
                mujoco.mj_forward(model, data)
                native_r = data.xmat[wrist].reshape(3, 3)
                tracking = object_tracking(data.xpos[wrist]+native_r@relative,
                    native_r@relative_r, start+[0., 0., .08], desired_r)
                self.assertLess(tracking["position_error_m"], 1e-10)
                self.assertLess(tracking["rotation_error_deg"], 1e-5)
                self.assertGreater(broad_face(native_r@relative_r, [.045, .045, .004])["tilt_from_horizontal_deg"], 15.)
                np.testing.assert_allclose(data.xpos[body], start, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
