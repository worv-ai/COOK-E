"""RoboDojo's dual-arm rig (robot/kitchen_dual_arm.py): placement, cameras, drives, finger commands, kitchen build.

The rig-on-a-plane cases need the arm sources (``third_party/RoboDojo/Assets/Robots/{x5,yam}``, the YAM URDF built by
``scripts/tools/yam_build_assets.py``); the kitchen cases also need robosuite (requirements/benchmark.txt).
"""

import json
import math
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from cooke.robot import kitchen_dual_arm as kda
from cooke.robot.kitchen_robots import (
    RIG,
    arm_drive,
    finger_drive,
    pinhole,
    robot_spec,
)

ROOT = Path(__file__).resolve().parents[1]
ROBOTS = ("arx5", "yam")


def _have_arms() -> bool:
    try:
        from cooke.robot.robodojo_arms import arm_sources

        for robot in ROBOTS:
            arm_sources(robot)
    except (FileNotFoundError, ImportError):
        return False
    return True


HAVE_ARMS = _have_arms()


def _rot_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _plane_rig(robot, pos=(0.0, 0.0, 0.0), yaw=0.0, arm="real", finger="real", stand=True):
    root = ET.fromstring(
        '<mujoco><compiler angle="radian" autolimits="true"/><option timestep="0.002" integrator="implicitfast"/>'
        '<worldbody><geom name="floor" type="plane" size="0 0 .05"/></worldbody></mujoco>'
    )
    home = kda.add_dual_arm_rig(
        root, robot, pos, yaw, stand=stand, arm=arm_drive(robot, arm), finger=finger_drive(robot, finger)
    )
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    for name, value in home.items():
        data.qpos[model.joint(name).qposadr[0]] = value
    for a in range(model.nu):
        data.ctrl[a] = data.qpos[model.jnt_qposadr[model.actuator_trnid[a, 0]]]
    mujoco.mj_forward(model, data)
    return model, data, home


def _yaw(xmat):
    rotation = np.asarray(xmat).reshape(3, 3)
    return math.atan2(rotation[1, 0], rotation[0, 0])


class PlacementTest(unittest.TestCase):
    """Kitchen frame and rig world pose from the layout metadata (no MuJoCo compile)."""

    def scene(self, pos=(0.1, -0.2, -0.9), yaw=0.4):
        root = ET.fromstring("<mujoco><worldbody/></mujoco>")
        ET.SubElement(
            root.find("worldbody"),
            "body",
            name="hri_kitchen",
            pos=" ".join(map(str, pos)),
            quat=f"{math.cos(-yaw / 2)} 0 0 {math.sin(-yaw / 2)}",
        )
        return root

    def test_layout_pose_maps_through_the_kitchen_wrapper(self):
        scene = self.scene()
        rotation, translation = kda.kitchen_frame(scene)
        np.testing.assert_allclose(rotation, _rot_z(-0.4), atol=1e-12)
        metadata = {"robot_rig_pose": [-0.3, 0.07, 0.92, -math.pi / 2]}
        position, yaw = kda.rig_world_pose(scene, metadata)
        np.testing.assert_allclose(position, _rot_z(-0.4) @ [-0.3, 0.07, 0.92] + [0.1, -0.2, -0.9], atol=1e-12)
        self.assertAlmostEqual(yaw, kda._wrap(-math.pi / 2 - 0.4))
        moved, moved_yaw = kda.rig_world_pose(scene, metadata, {"xy": [0.9, 0.05]})
        np.testing.assert_allclose(moved, [0.9, 0.05, position[2]])
        self.assertAlmostEqual(moved_yaw, yaw)
        _, turned = kda.rig_world_pose(scene, metadata, {"xy": [0.9, 0.05], "yaw": 3.0})
        self.assertAlmostEqual(turned, 3.0)


    def test_invalid_layouts(self):
        scene = self.scene()
        with self.assertRaisesRegex(ValueError, "no robot_rig_pose"):
            kda.rig_world_pose(scene, {"robot_base_pose": [0, 0, 0, 0]})
        with self.assertRaisesRegex(ValueError, "four finite"):
            kda.rig_world_pose(scene, {"robot_rig_pose": [0, 0, float("nan"), 0]})
        with self.assertRaisesRegex(ValueError, "robot_rig_stand"):
            kda.layout_rig({"robot_rig_pose": [0, 0, 0, 0], "robot_rig_stand": "yes"})
        with self.assertRaisesRegex(ValueError, "requires --kitchen-layout"):
            kda.kitchen_frame(ET.fromstring("<mujoco><worldbody/></mujoco>"))


@unittest.skipUnless(HAVE_ARMS, "RoboDojo arm sources are required")
class RigOnPlaneTest(unittest.TestCase):
    def test_base_and_camera_poses(self):
        pos, yaw = np.array([0.5, -0.2, 0.1]), 0.7
        for robot in ROBOTS:
            with self.subTest(robot=robot):
                spec = robot_spec(robot)
                model, data, home = _plane_rig(robot, pos, yaw)
                rig = model.body(kda.RIG_BODY).id
                self.assertEqual(model.body_parentid[rig], 0)
                np.testing.assert_allclose(data.xpos[rig], pos, atol=1e-12)
                for arm in spec.arms:
                    base = model.body(arm.base_body).id
                    np.testing.assert_allclose(data.xpos[base], pos + _rot_z(yaw) @ RIG.base_pos(arm.side), atol=1e-9)
                    self.assertAlmostEqual(_yaw(data.xmat[base]), yaw, places=9)
                    self.assertEqual(model.body_rootid[base], rig)
                    self.assertEqual(model.body_rootid[model.body(arm.flange_body).id], rig)
                    wrist = model.camera(arm.wrist_camera).id
                    self.assertAlmostEqual(model.cam_fovy[wrist], pinhole(RIG.wrist_template)["fovy_deg"], places=6)
                head = model.camera(RIG.head_camera).id
                self.assertEqual(model.cam_bodyid[head], rig)
                np.testing.assert_allclose(data.cam_xpos[head], pos + _rot_z(yaw) @ RIG.head_pos, atol=1e-9)
                np.testing.assert_allclose(
                    data.cam_xmat[head].reshape(3, 3), _rot_z(yaw) @ RIG.head_rotation(), atol=1e-9
                )
                view = -data.cam_xmat[head].reshape(3, 3)[:, 2]
                self.assertAlmostEqual(math.degrees(math.asin(-view[2])), 60.0, places=6)
                self.assertAlmostEqual(model.cam_fovy[head], 79.585, places=3)
                self.assertEqual(model.cam_resolution[head].tolist(), [640, 480])
                stand = [model.geom(g).name for g in range(model.ngeom) if model.geom_bodyid[g] == rig]
                self.assertEqual(stand, [f"robot_rig_stand_{p.name}" for p in RIG.stand])
                self.assertTrue(all(model.geom(name).contype[0] for name in stand))
                self.assertEqual(home, spec.home())
                gravcomp = [b for b in range(model.nbody) if model.body_rootid[b] == rig and b != rig]
                self.assertTrue(np.all(model.body_gravcomp[gravcomp] == 1))

    def test_actuator_layouts(self):
        for robot in ROBOTS:
            for finger, count in (("real", 14), ("isaac", 16), ("kp600", 16)):
                with self.subTest(robot=robot, finger=finger):
                    model, _, _ = _plane_rig(robot, finger=finger, stand=False)
                    self.assertEqual(model.nu, count)
                    report = kda.rig_report(model, mujoco.MjData(model), robot)
                    self.assertEqual(report["finger_drive"]["actuators_per_arm"], 1 if finger == "real" else 2)
                    self.assertEqual(report["finger_drive"]["coupled"], finger == "real")
                    self.assertEqual(report["finger_drive"]["preset"], finger)
                    self.assertEqual(report["stand"], {"on": False, "geoms": []})

    def test_hold_two_seconds(self):
        for robot in ROBOTS:
            for arm in ("real", "isaac"):
                with self.subTest(robot=robot, arm=arm):
                    model, data, home = _plane_rig(robot, arm=arm)
                    joints = robot_spec(robot).hold_joints()
                    adr = [model.joint(name).qposadr[0] for name in joints]
                    q0 = data.qpos[adr].copy()
                    drift = 0.0
                    for _ in range(round(2.0 / model.opt.timestep)):
                        mujoco.mj_step(model, data)
                        drift = max(drift, float(np.max(np.abs(data.qpos[adr] - q0))))
                    self.assertLess(drift, 1e-3)
                    self.assertFalse(np.any(data.warning.number))

    def test_rig_report_is_json_and_names_the_presets(self):
        model, data, _ = _plane_rig("arx5", yaw=0.3, arm="isaac", finger="real")
        report = json.loads(json.dumps(kda.rig_report(model, data, "arx5")))
        self.assertEqual(report["arm_drive"]["preset"], "isaac")
        self.assertEqual(report["arm_actuators"]["arx5_left_joint1"]["kp"], 4400.0)
        self.assertEqual([c["name"] for c in report["cameras"]], list(robot_spec("arx5").cameras))
        self.assertAlmostEqual(report["rig_yaw"], 0.3)
        np.testing.assert_allclose(report["cameras"][0]["K"], pinhole(RIG.head_template)["K"], atol=1e-9)
        np.testing.assert_allclose(report["arms"][0]["rig_pos"], RIG.base_pos("left"), atol=1e-9)
        with self.assertRaisesRegex(ValueError, "no I2RT YAM rig"):
            kda.rig_report(model, data, "yam")
        self.assertEqual(kda.built_arm_drive(model), arm_drive("arx5", "isaac"))
        self.assertEqual(kda.built_finger_drive(model), finger_drive("arx5", "real"))


@unittest.skipUnless(HAVE_ARMS, "RoboDojo arm sources are required")
class FingerCommandTest(unittest.TestCase):
    def test_ramp_clip_and_targets(self):
        for robot in ROBOTS:
            with self.subTest(robot=robot):
                model, data, _ = _plane_rig(robot, stand=False)
                drive = finger_drive(robot, "real")
                arm = robot_spec(robot).arm("left")
                command = kda.FingerCommand(model, arm, drive)
                self.assertEqual(command.joints, [arm.finger_joints[0]])
                self.assertEqual(command.command, arm.gripper_open)
                closed = min(max(arm.gripper_closed, drive.ctrlrange[0]), drive.ctrlrange[1])
                self.assertEqual(command.set_goal(1.0), closed)
                self.assertEqual(command.target(metres=1.0), drive.ctrlrange[1])
                self.assertAlmostEqual(command.target(0.5), command.clip((arm.gripper_open + arm.gripper_closed) / 2))
                step = drive.max_speed * kda.CONTROL_DT
                values = []
                for _ in range(100):
                    targets = {}
                    command.update(targets)
                    self.assertEqual(list(targets), [arm.finger_joints[0]])
                    values.append(targets[arm.finger_joints[0]])
                    if command.settled:
                        break
                self.assertTrue(command.settled)
                self.assertEqual(values[-1], closed)
                self.assertLessEqual(float(np.max(np.abs(np.diff([arm.gripper_open] + values)))), step + 1e-12)
                self.assertEqual(len(values), math.ceil(abs(closed - arm.gripper_open) / step - 1e-9))
                command.set_goal(0.0)
                command.apply(data)
                self.assertAlmostEqual(
                    data.ctrl[command.actuators[0]], closed + math.copysign(step, arm.gripper_open - closed)
                )
                with self.assertRaisesRegex(ValueError, "not both"):
                    command.target(0.5, metres=0.01)
                with self.assertRaisesRegex(ValueError, "independent"):
                    kda.FingerCommand(model, arm, finger_drive(robot, "isaac"))

    def test_independent_drive_without_speed_limit(self):
        model, data, _ = _plane_rig("yam", finger="isaac", stand=False)
        commands = kda.finger_commands(model, "yam", data=data)
        self.assertEqual(set(commands), {"left", "right"})
        right = commands["right"]
        self.assertEqual(right.joints, list(robot_spec("yam").arm("right").finger_joints))
        right.set_goal(1.0)
        right.apply(data)
        self.assertTrue(right.settled)
        np.testing.assert_allclose(data.ctrl[right.actuators], [0.01, 0.01])


def _base_dz(model, data, base_body, kitchen):
    """Base underside minus the highest kitchen collision surface under the base centre."""

    def aabb(g):
        rotation, centre = data.geom_xmat[g].reshape(3, 3), data.geom_xpos[g]
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[g]
            points = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
            points = points @ rotation.T + centre
            return points.min(axis=0), points.max(axis=0)
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            half = np.abs(rotation) @ model.geom_size[g]
            return centre - half, centre + half
        return centre - model.geom_rbound[g], centre + model.geom_rbound[g]

    base = model.body(base_body).id
    bottom = min(aabb(g)[0][2] for g in range(model.ngeom) if model.geom_bodyid[g] == base and model.geom_contype[g])
    xy = data.xpos[base][:2]
    tops = []
    for g in range(model.ngeom):
        if model.body_rootid[model.geom_bodyid[g]] != kitchen or not (
            model.geom_contype[g] or model.geom_conaffinity[g]
        ):
            continue
        lo, hi = aabb(g)
        if lo[0] <= xy[0] <= hi[0] and lo[1] <= xy[1] <= hi[1] and hi[2] <= bottom + 0.05:
            tops.append(hi[2])
    return bottom - max(tops)


def _robot_penetration(model, data, rig):
    depth = 0.0
    for c in data.contact[: data.ncon]:
        roots = (model.body_rootid[model.geom_bodyid[c.geom1]], model.body_rootid[model.geom_bodyid[c.geom2]])
        if rig in roots:
            depth = max(depth, -float(c.dist))
    return depth


if __name__ == "__main__":
    unittest.main()
