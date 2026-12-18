"""Spec test for RoboDojo's ARX X5 and I2RT YAM in MuJoCo (cooke/robot/robodojo_arms.py, plan §3.6).

The built MJCF is checked against its sources: the URDFs (an independent forward kinematics here), robot_config.yml,
RoboDojo's Isaac articulation configs (regex drift guard), the camera template, the YAM builder, and the Isaac-side
reference tests/data/robodojo_robot_reference.json (scripts/tools/usd_robot_reference.py: what the USD authors and
what PhysX runs). Then behaviour at the kitchen's settings (2 ms implicitfast, elliptic cone, impratio 10) for both
arm presets (kitchen_robots.arm_drive: "real" vendor PD, "isaac" RoboDojo): the arms hold their start pose under gravity
(the sag is printed), a joint step response is stable (rise time and overshoot printed), and every finger preset
closes on a box without blowing up.
Skips cleanly without the RoboDojo assets.
"""

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from cooke.robot import kitchen_robots as kr
from cooke.robot import robodojo_arms as ra

REPO = Path(__file__).resolve().parents[1]
RD = REPO / "third_party" / "RoboDojo"
REFERENCE = REPO / "tests" / "data" / "robodojo_robot_reference.json"
PLAN_SHA256 = {
    "x5/X5A.urdf": "7aaa308a1a5b",
    "x5/robot_config.yml": "9de4f63b84c0",
    "x5/ARX.usd": "5723a835bf56",
    "yam/yam_robodojo.urdf": "c7d3a66d699e",
    "yam/robot_config.yml": "f915c763127f",
}
KITCHEN_OPTION = '<option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>'


def _available(robot: str) -> bool:
    try:
        ra.arm_sources(robot)
    except FileNotFoundError:
        return False
    return True


def _floats(text, n=3):
    return [float(v) for v in (text or " ".join(["0"] * n)).split()]


def _tf(xyz, rpy) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    T[:3, 3] = xyz
    return T


class Urdf:
    """Minimal URDF reader and forward kinematics (written independently of robodojo_arms.parse_urdf)."""

    def __init__(self, path: Path):
        self.root = ET.parse(path).getroot()
        self.joints = {j.get("name"): j for j in self.root.findall("joint")}
        self.links = {link.get("name"): link for link in self.root.findall("link")}
        self.parent_joint = {j.find("child").get("link"): j for j in self.root.findall("joint")}

    def fk(self, link: str, q: dict) -> np.ndarray:
        chain = []
        while link in self.parent_joint:
            j = self.parent_joint[link]
            chain.append(j)
            link = j.find("parent").get("link")
        T = np.eye(4)
        for j in reversed(chain):
            o = j.find("origin")
            T = T @ _tf(_floats(o.get("xyz")), _floats(o.get("rpy")))
            axis = np.array(_floats(j.find("axis").get("xyz"))) if j.find("axis") is not None else np.array([1, 0, 0])
            M = np.eye(4)
            if j.get("type") == "revolute":
                M[:3, :3] = Rotation.from_rotvec(axis * q.get(j.get("name"), 0.0)).as_matrix()
            elif j.get("type") == "prismatic":
                M[:3, 3] = axis * q.get(j.get("name"), 0.0)
            T = T @ M
        return T

    def inertial(self, link: str):
        el = self.links[link].find("inertial")
        if el is None:
            return None
        o = el.find("origin")
        i = el.find("inertia")
        g = {k: float(i.get(k)) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}
        I = np.array([[g["ixx"], g["ixy"], g["ixz"]], [g["ixy"], g["iyy"], g["iyz"]], [g["ixz"], g["iyz"], g["izz"]]])
        R = Rotation.from_euler("xyz", _floats(o.get("rpy") if o is not None else None)).as_matrix()
        return float(el.find("mass").get("value")), _floats(o.get("xyz") if o is not None else None), R @ I @ R.T


def _isaac_config(robot: str) -> dict:
    """Drives, start pose and self-collision regex-parsed from x5.py / yam_robodojo_robot.py (the drift guard)."""
    text = ra.ISAAC_CONFIG[robot].read_text()
    arm = text[text.index('"arm": ImplicitActuatorCfg(') : text.index('"gripper": ImplicitActuatorCfg(')]
    grip = text[text.index('"gripper": ImplicitActuatorCfg(') :]

    def num(block, key, default=None):
        m = re.search(rf"\b{key}\s*=\s*([-+0-9.eE]+)", block)
        return float(m.group(1)) if m else default

    out = {
        "arm": {
            "kp": num(arm, "stiffness"),
            "kv": num(arm, "damping"),
            "effort": num(arm, "effort_limit_sim"),
            "velocity": num(arm, "velocity_limit_sim"),
            "armature": num(arm, "armature", 0.0),
        },
        "gripper": {
            "kp": num(grip, "stiffness"),
            "kv": num(grip, "damping"),
            "effort": num(grip, "effort_limit_sim"),
            "velocity": num(grip, "velocity_limit_sim"),
            "armature": num(grip, "armature", 0.0),
        },
        "self_collision": re.search(r"enabled_self_collisions\s*=\s*(True|False)", text).group(1) == "True",
    }
    if robot == "arx5":
        block = re.search(r"joint_pos=\{(.*?)\}", text, re.S).group(1)
        pos = {k: float(v) for k, v in re.findall(r'"(joint\d)":\s*([-+0-9.eE]+)', block)}
        out["init"] = tuple(pos[f"joint{i}"] for i in range(1, 9))
    else:
        start = ast.literal_eval(re.search(r"^START_Q = (\[.*?\])", text, re.M).group(1))
        finger = float(re.search(r"^FINGER_OPEN = ([-+0-9.eE]+)", text, re.M).group(1))
        out["init"] = tuple(start) + (finger, finger)
    return out


def _camera_template(name: str) -> dict:
    """A camera template dict from RoboDojo env_cfg/camera/template.py, via camera_manager.py's REAL_MAP name."""
    real_map = {"Gemini_345Lg": "GEMINI_345LG", "third_view": "THIRD_VIEW", "d435": "D435", "large_d435": "LARGE_D435"}
    tree = ast.parse((RD / "env_cfg" / "camera" / "template.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id == real_map[name]:
            return ast.literal_eval(node.value)
    raise KeyError(name)


def _curobo_ignore() -> dict:
    tree = ast.parse((REPO / "scripts/tools/yam_build_assets.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "self_collision_ignore":
            return ast.literal_eval(node.value)
    raise KeyError("self_collision_ignore")


def _set_q(model, data, q: dict, prefix: str = "") -> None:
    for name, value in q.items():
        data.qpos[model.jnt_qposadr[model.joint(prefix + name).id]] = value


def _body_T(data, name) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = data.body(name).xmat.reshape(3, 3)
    T[:3, 3] = data.body(name).xpos
    return T


def _full_inertia(model, body_id) -> np.ndarray:
    w, x, y, z = model.body_iquat[body_id]
    R = Rotation.from_quat([x, y, z, w]).as_matrix()
    return R @ np.diag(model.body_inertia[body_id]) @ R.T


def _collision_geoms(model, body):
    b = model.body(body).id
    return [g for g in range(model.ngeom) if model.geom_bodyid[g] == b and model.geom_group[g] == 3]


def _scene(robot: str, finger, sides=("left",), extra: str = "", arm=None) -> tuple[mujoco.MjModel, dict]:
    """A kitchen-option scene with the arm(s) at the RoboDojo spacing (add_arm), plus ``extra`` worldbody XML."""
    root = ET.fromstring(f'<mujoco><compiler angle="radian" autolimits="true"/>{KITCHEN_OPTION}<worldbody/></mujoco>')
    home = {}
    for side in sides:
        home.update(
            ra.add_arm(root, root.find("worldbody"), robot, side, pos=kr.RIG.base_pos(side), finger=finger, arm=arm)
        )  # fmt: skip
    if extra:
        root.find("worldbody").extend(ET.fromstring(f"<w>{extra}</w>"))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")), home


def _ctrl_from(model, data, targets: dict) -> None:
    for a in range(model.nu):
        data.ctrl[a] = targets[model.joint(model.actuator_trnid[a, 0]).name]


class _ArmSpecTest:
    robot = ""

    @classmethod
    def setUpClass(cls):
        if not _available(cls.robot):
            raise unittest.SkipTest(f"RoboDojo {cls.robot} assets absent ({ra.assets_root()})")
        cls.sources = ra.arm_sources(cls.robot)
        cls.urdf = Urdf(cls.sources["urdf"])
        cls.cfg = yaml.safe_load(cls.sources["robot_config"].read_text())
        cls.isaac = kr.finger_drive(cls.robot, "isaac")
        cls.isaac_arm = kr.arm_drive(cls.robot, "isaac")
        cls.path = ra.arm_mjcf(cls.robot, cls.isaac, cls.isaac_arm)
        cls.model = mujoco.MjModel.from_xml_path(str(cls.path))
        cls.spec = kr.robot_spec(cls.robot)

    def fk_both(self, q: dict):
        data = mujoco.MjData(self.model)
        _set_q(self.model, data, q)
        mujoco.mj_forward(self.model, data)
        return data, {link: self.urdf.fk(link, q) for link in self.urdf.links}

    def test_source_hashes(self):
        folder = ra._FILES[self.robot][0]
        for key in ("urdf", "robot_config", "usd"):
            path = self.sources[key]
            if not path.is_file():
                continue
            rel = f"{folder}/{path.name}"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(digest, ra.EXPECTED_SHA256[rel], rel)
            if rel in PLAN_SHA256:
                self.assertTrue(digest.startswith(PLAN_SHA256[rel]), rel)

    def test_joints_match_urdf(self):
        m = self.model
        actuated = [j for j in self.urdf.joints.values() if j.get("type") != "fixed"]
        self.assertEqual(m.njnt, len(actuated))
        for j in actuated:
            jid = m.joint(j.get("name")).id
            kind = {"revolute": mujoco.mjtJoint.mjJNT_HINGE, "prismatic": mujoco.mjtJoint.mjJNT_SLIDE}[j.get("type")]
            self.assertEqual(m.jnt_type[jid], kind)
            self.assertEqual(m.body(m.jnt_bodyid[jid]).name, j.find("child").get("link"))
            self.assertEqual(m.body(m.body_parentid[m.jnt_bodyid[jid]]).name, j.find("parent").get("link"))
            np.testing.assert_allclose(m.jnt_axis[jid], _floats(j.find("axis").get("xyz")), atol=1e-12)
            lim = j.find("limit")
            np.testing.assert_allclose(m.jnt_range[jid], [float(lim.get("lower")), float(lim.get("upper"))], atol=1e-12)
            self.assertTrue(m.jnt_limited[jid])
            effort = float(lim.get("effort"))
            np.testing.assert_allclose(m.jnt_actfrcrange[jid], [-effort, effort])
            self.assertTrue(m.jnt_actfrclimited[jid])
        for j in self.urdf.joints.values():
            self.assertEqual(m.body(m.body_parentid[m.body(j.find("child").get("link")).id]).name,
                             j.find("parent").get("link"))  # fmt: skip

    def test_forward_kinematics_match_urdf(self):
        rng = np.random.default_rng(0)
        names = [n for n, j in self.urdf.joints.items() if j.get("type") != "fixed"]
        poses = [{n: 0.0 for n in names}]
        for _ in range(3):
            q = {}
            for n in names:
                lo, hi = self.model.jnt_range[self.model.joint(n).id]
                q[n] = float(rng.uniform(max(lo, -np.pi), min(hi, np.pi)))
            poses.append(q)
        for q in poses:
            data, ref = self.fk_both(q)
            for link, T in ref.items():
                np.testing.assert_allclose(_body_T(data, link), T, atol=1e-9, err_msg=f"{link} at {q}")

    def test_inertials_match_urdf(self):
        m = self.model
        for link in self.urdf.links:
            b = m.body(link).id
            ref = self.urdf.inertial(link)
            if ref is None:
                derived = ra.PHYSX_DERIVED_INERTIALS[self.robot][link]
                ref = derived["mass"], derived["com"], np.asarray(derived["inertia"])
            mass, com, inertia = ref
            self.assertAlmostEqual(m.body_mass[b], mass, delta=1e-12 * max(1.0, mass), msg=link)
            np.testing.assert_allclose(m.body_ipos[b], com, atol=1e-12, err_msg=link)
            np.testing.assert_allclose(_full_inertia(m, b), inertia, atol=1e-12 * np.abs(inertia).max(), err_msg=link)

    def test_drives_match_isaac_configs(self):
        parsed = _isaac_config(self.robot)
        for group in ("arm", "gripper"):
            for key in ("kp", "kv", "effort", "velocity", "armature"):
                self.assertEqual(parsed[group][key], ra.DRIVES[self.robot][group][key], f"{group} {key}")
        self.assertEqual(parsed["init"], ra.INIT[self.robot])
        self.assertEqual(parsed["self_collision"], ra.ISAAC_SELF_COLLISION[self.robot])
        arm = self.spec.arms[0]
        self.assertEqual(tuple(ra.INIT[self.robot][:6]), arm.arm_home)
        self.assertEqual(ra.INIT[self.robot][6], arm.gripper_open)
        isaac, d = kr.arm_drive(self.robot, "isaac"), ra.DRIVES[self.robot]["arm"]
        self.assertEqual(
            (isaac.kp, isaac.kv, isaac.force, isaac.armature, isaac.max_speed, isaac.frictionloss),
            ((d["kp"],) * 6, (d["kv"],) * 6, (d["effort"],) * 6, (d["armature"],) * 6, (d["velocity"],) * 6, 0.0),
        )

    def test_arm_presets_reach_the_actuators(self):
        for preset in kr.ARM_PRESETS:
            drive = kr.arm_drive(self.robot, preset)
            m = mujoco.MjModel.from_xml_path(str(ra.arm_mjcf(self.robot, self.isaac, drive)))
            friction = np.broadcast_to(drive.frictionloss, (6,))
            for k in range(6):
                name = f"joint{k + 1}"
                a, jid = m.actuator(name).id, m.joint(name).id
                self.assertEqual(m.actuator_trnid[a, 0], jid)
                self.assertEqual(m.actuator_gainprm[a, 0], drive.kp[k], f"{preset} {name}")
                np.testing.assert_allclose(m.actuator_biasprm[a, :3], [0.0, -drive.kp[k], -drive.kv[k]])
                np.testing.assert_allclose(m.actuator_forcerange[a], [-drive.force[k], drive.force[k]])
                self.assertTrue(m.actuator_forcelimited[a] and m.actuator_ctrllimited[a])
                np.testing.assert_allclose(m.actuator_ctrlrange[a], m.jnt_range[jid])
                dof = m.jnt_dofadr[jid]
                self.assertEqual(m.dof_armature[dof], drive.armature[k])
                self.assertEqual(m.dof_frictionloss[dof], friction[k])
                self.assertEqual(m.dof_damping[dof], 0.0)
                self.assertLessEqual(drive.force[k], m.jnt_actfrcrange[jid][1])
            np.testing.assert_array_equal(m.body_gravcomp[1:], 1.0)

    def test_finger_presets_reach_the_actuators(self):
        scale = tuple(float(v) for v in self.cfg["gripper_scale"])
        isaac = kr.finger_drive(self.robot, "isaac")
        g = ra.DRIVES[self.robot]["gripper"]
        self.assertEqual((isaac.kp, isaac.kv, isaac.force, isaac.ctrlrange), (g["kp"], g["kv"], g["effort"], scale))
        drives = [kr.finger_drive(self.robot, p) for p in kr.FINGER_PRESETS]
        drives.append(kr.finger_drive(self.robot, "real", kp=12345.0))
        drives.append(kr.finger_drive(self.robot, "isaac", kp=777.0))
        for fd in drives:
            m = mujoco.MjModel.from_xml_path(str(ra.arm_mjcf(self.robot, fd)))
            k = 2.0 if fd.coupled else 1.0
            names = ("joint7",) if fd.coupled else ("joint7", "joint8")
            self.assertEqual(m.nu, 6 + len(names), fd.source)
            for name in ("joint7", "joint8"):
                self.assertEqual(m.dof_armature[m.jnt_dofadr[m.joint(name).id]], fd.armature)
            for name in names:
                a = m.actuator(name).id
                self.assertEqual(m.actuator_trnid[a, 0], m.joint(name).id)
                self.assertEqual(m.actuator_gainprm[a, 0], k * fd.kp)
                np.testing.assert_allclose(m.actuator_biasprm[a, :3], [0.0, -k * fd.kp, -k * fd.kv])
                np.testing.assert_allclose(m.actuator_forcerange[a], [-k * fd.force, k * fd.force])
                np.testing.assert_allclose(m.actuator_ctrlrange[a], fd.ctrlrange)
            if fd.coupled:
                self.assertEqual(m.neq, 1)
                self.assertEqual(m.eq_type[0], mujoco.mjtEq.mjEQ_JOINT)
                self.assertEqual({m.eq_obj1id[0], m.eq_obj2id[0]}, {m.joint("joint7").id, m.joint("joint8").id})
                np.testing.assert_allclose(m.eq_data[0, :5], [0, 1, 0, 0, 0])
                self.assertLessEqual(2 * fd.force, m.jnt_actfrcrange[m.joint("joint7").id][1])
            else:
                self.assertEqual(m.neq, 0)
            report = ra.arm_report(self.robot, fd)
            json.dumps(report)
            j7 = next(j for j in report["joints"] if j["name"] == "joint7")
            self.assertEqual(j7["actuator"]["kp"], k * fd.kp)
            self.assertEqual(report["finger_drive"]["kp"], fd.kp)

    def test_coupled_fingers_close_together(self):
        """Equal joint7 / joint8 values (the coupling) put the two finger pads mirror-symmetric about the TCP."""
        m = self.model
        data = mujoco.MjData(m)
        lo, hi = m.jnt_range[m.joint("joint7").id]
        flange = self.cfg["ee_link"]
        gaps = []
        for q in (lo, 0.5 * (lo + hi), hi):
            _set_q(m, data, {"joint7": q, "joint8": q})
            mujoco.mj_forward(m, data)
            R, p = data.body(flange).xmat.reshape(3, 3), data.site("tcp").xpos
            y = []
            for body in ("link7", "link8") if self.robot == "arx5" else ("tip_left", "tip_right"):
                centres = [data.geom_xpos[g] for g in _collision_geoms(m, body)]
                y.append(float(np.mean([(c - p) @ R[:, 1] for c in centres])))
            self.assertLess(abs(y[0] + y[1]), 1e-3, f"pads not mirrored at q={q}: {y}")
            gaps.append(abs(y[0] - y[1]))
        closed_first = self.robot == "arx5"
        self.assertEqual(gaps, sorted(gaps) if closed_first else sorted(gaps, reverse=True))

    def test_gravcomp_groups_and_contact_recipe(self):
        m = self.model
        np.testing.assert_array_equal(m.body_gravcomp[1:], 1.0)
        recipe = ra.PHYSX_CONTACT
        for g in range(m.ngeom):
            if m.geom_group[g] == 1:
                self.assertEqual((m.geom_contype[g], m.geom_conaffinity[g]), (0, 0), m.geom(g).name)
            else:
                self.assertEqual(m.geom_group[g], 3, m.geom(g).name)
                self.assertEqual((m.geom_contype[g], m.geom_conaffinity[g]), (1, 1))
                self.assertEqual(m.geom_condim[g], recipe["condim"])
                self.assertEqual(m.geom_priority[g], recipe["priority"])
                np.testing.assert_allclose(m.geom_friction[g], recipe["friction"])
                np.testing.assert_allclose(m.geom_solref[g], recipe["solref"])
                np.testing.assert_allclose(m.geom_solimp[g], recipe["solimp"])
                self.assertEqual(m.geom_margin[g], 0.0)

    def test_self_collision_excludes(self):
        m = self.model
        pairs = {
            frozenset((m.body(int(s) >> 16).name, m.body(int(s) & 0xFFFF).name)) for s in m.exclude_signature
        }  # fmt: skip
        expected = {
            frozenset((j.find("parent").get("link"), j.find("child").get("link"))) for j in self.urdf.joints.values()
        }
        if self.robot == "yam":
            self.assertEqual(ra.YAM_SELF_COLLISION_IGNORE, _curobo_ignore())
            expected |= {frozenset((a, b)) for a, bs in _curobo_ignore().items() for b in bs}
        self.assertEqual(pairs, expected)

    def test_colliders(self):
        m = self.model
        for link in self.urdf.links:
            urdf_cols = self.urdf.links[link].findall("collision")
            geoms = _collision_geoms(m, link)
            if link in ra.VISUAL_COLLIDERS[self.robot]:
                self.assertEqual(len(urdf_cols), 0)
                self.assertEqual(len(geoms), 1, link)
            elif link in ra.DECOMPOSE[self.robot]:
                self.assertGreaterEqual(len(geoms), 2, link)
            else:
                self.assertEqual(len(geoms), len(urdf_cols), link)
            for col, g in zip(urdf_cols, geoms):
                box = col.find("geometry/box")
                if box is not None:
                    self.assertEqual(m.geom_type[g], mujoco.mjtGeom.mjGEOM_BOX)
                    np.testing.assert_allclose(2 * m.geom_size[g], _floats(box.get("size")), atol=1e-12)
                    np.testing.assert_allclose(m.geom_pos[g], _floats(col.find("origin").get("xyz")), atol=1e-12)
        for g in range(m.ngeom):
            if m.geom_group[g] == 1 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                self.assertLessEqual(m.mesh_facenum[m.geom_dataid[g]], ra.VISUAL_LOD_FACES)

    def test_tcp_site(self):
        m = self.model
        s = m.site("tcp").id
        self.assertEqual(m.body(m.site_bodyid[s]).name, self.cfg["ee_link"])
        np.testing.assert_allclose(m.site_pos[s], [self.cfg["gripper_bias"], 0, 0], atol=1e-15)
        np.testing.assert_allclose(m.site_quat[s], [1, 0, 0, 0], atol=1e-15)
        self.assertEqual(self.spec.arms[0].tcp_offset, float(self.cfg["gripper_bias"]))
        self.assertEqual(self.spec.arms[0].flange_body, self.spec.arms[0].prefix + self.cfg["ee_link"])

    def test_wrist_camera(self):
        m = self.model
        cam = self.cfg["camera"][0]
        c = m.camera("wrist_cam").id
        self.assertEqual(m.body(m.cam_bodyid[c]).name, cam["link"])
        template = _camera_template(cam["type"])
        width, height = template["resolution"]
        fx = width * template["focal_length"] / template["horizontal_aperture"]
        fovy = np.degrees(2 * np.arctan(height / 2 / fx))
        self.assertAlmostEqual(m.cam_fovy[c], fovy, places=9)
        self.assertAlmostEqual(m.cam_fovy[c], 62.304, delta=1e-3)
        np.testing.assert_array_equal(m.cam_resolution[c], [width, height])
        data = mujoco.MjData(m)
        mujoco.mj_forward(m, data)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = data.cam_xmat[c].reshape(3, 3), data.cam_xpos[c]
        mount = np.eye(4)
        mount[:3, :3] = Rotation.from_euler("XYZ", cam["ori"], degrees=True).as_matrix()
        mount[:3, 3] = cam["pos"]
        np.testing.assert_allclose(T, self.urdf.fk(cam["link"], {}) @ mount, atol=1e-9)
        if self.robot == "arx5":
            L = np.linalg.inv(_body_T(data, "link6")) @ T
            np.testing.assert_allclose(L[:3, 3], [0.0848, 0, 0.0509], atol=1e-3)
            np.testing.assert_allclose(-L[:3, 2], [0.866, 0, -0.5], atol=1e-3)
            np.testing.assert_allclose(L[:3, 1], [0.5, 0, 0.866], atol=1e-3)
        else:
            joint = self.urdf.joints["camera_fixed_joint"].find("origin")
            G = _tf(_floats(joint.get("xyz")), _floats(joint.get("rpy")))
            G[:3, :3] = G[:3, :3] @ Rotation.from_euler("x", 180, degrees=True).as_matrix()
            np.testing.assert_allclose(np.linalg.inv(_body_T(data, "gripper")) @ T, G, atol=1e-9)

    def test_no_self_contacts_at_start(self):
        m = self.model
        data = mujoco.MjData(m)
        lo, hi = m.jnt_range[m.joint("joint7").id]
        for finger in (ra.INIT[self.robot][6], 0.5 * (lo + hi), lo if self.robot == "arx5" else hi):
            q = ra.home_qpos(self.robot) | {"joint7": finger, "joint8": finger}
            _set_q(m, data, q)
            mujoco.mj_forward(m, data)
            deep = [
                (m.geom(c.geom1).name, m.geom(c.geom2).name, c.dist)
                for c in data.contact[: data.ncon]
                if c.dist < -1e-4
            ]
            self.assertEqual(deep, [], f"fingers {finger}")

    def test_cache_reuse_and_key(self):
        folder = ra.build_dir(self.robot)
        mtime = (folder / "arm.xml").stat().st_mtime_ns
        self.assertEqual(ra.arm_mjcf(self.robot, self.isaac, self.isaac_arm), self.path)
        self.assertNotEqual(ra.arm_mjcf(self.robot, self.isaac, kr.arm_drive(self.robot, "real")), self.path)
        self.assertEqual(ra.build_dir(self.robot), folder)
        self.assertEqual((folder / "arm.xml").stat().st_mtime_ns, mtime)
        key = ra.cache_key(self.robot)
        self.assertEqual(folder.name, key)
        with mock.patch.object(ra, "BUILDER_VERSION", ra.BUILDER_VERSION + 1000):
            self.assertNotEqual(ra.cache_key(self.robot), key)
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "Assets"
            shutil.copytree(ra.assets_root() / "Robots", copy / "Robots")
            with mock.patch.dict(os.environ, {"ROBODOJO_ASSETS": str(copy)}):
                self.assertNotEqual(ra.cache_key(self.robot), key)
        info = json.loads((folder / "build_info.json").read_text())
        self.assertEqual(info["key"], key)
        self.assertIn(os.path.relpath(self.sources["urdf"], REPO), info["sources"])

    def test_arm_report(self):
        real = kr.arm_drive(self.robot, "real")
        report = ra.arm_report(self.robot, self.isaac, real)
        json.dumps(report)
        self.assertEqual(report["tcp"]["offset"], [float(self.cfg["gripper_bias"]), 0.0, 0.0])
        self.assertEqual([j["name"] for j in report["joints"]], [f"joint{k}" for k in range(1, 9)])
        self.assertEqual(report["joints"][0]["isaac_drive"]["kp"], 4400.0)
        self.assertRegex(report["joints"][0]["isaac_drive_source"], r"\.py:\d+$")
        self.assertEqual(report["joints"][0]["actuator"]["kp"], real.kp[0])
        self.assertEqual(set(report["arm_presets"]), set(kr.ARM_PRESETS))
        self.assertEqual(report["arm_presets"]["isaac"]["kp"], [4400.0] * 6)
        self.assertEqual(report["arm_presets"]["real"]["kp"], list(real.kp))
        self.assertEqual(set(report["finger_presets"]), set(kr.FINGER_PRESETS))
        self.assertIn("loop_hz", report["real_arm_notes"])
        self.assertAlmostEqual(report["wrist_camera"]["fovy"], 62.304, delta=1e-3)
        self.assertEqual(report["mjcf"], str(ra.arm_mjcf(self.robot, self.isaac, real)))

    def test_add_arm_naming_contract(self):
        for fd in (kr.finger_drive(self.robot, "real"), self.isaac):
            model, home = _scene(self.robot, fd, sides=("left", "right"))
            single = mujoco.MjModel.from_xml_path(str(ra.arm_mjcf(self.robot, fd)))
            self.assertEqual(model.nmesh, single.nmesh)
            self.assertEqual(model.nu, 14 if fd.coupled else 16)
            self.assertEqual(model.neq, 2 if fd.coupled else 0)
            self.assertEqual(home, self.spec.home())
            for arm in self.spec.arms:
                for body in (arm.base_body, arm.flange_body, *arm.finger_bodies, *arm.hand_bodies):
                    model.body(body)
                for joint in (*arm.arm_joints, *arm.finger_joints):
                    model.joint(joint)
                for joint in arm.arm_joints + arm.finger_joints[: 1 if fd.coupled else 2]:
                    self.assertEqual(model.actuator_trnid[model.actuator(joint).id, 0], model.joint(joint).id)
                model.site(arm.tcp_site)
                model.camera(arm.wrist_camera)
                b = model.body(arm.base_body).id
                self.assertEqual(model.body_parentid[b], 0)
                np.testing.assert_allclose(model.body_pos[b], kr.RIG.base_pos(arm.side))

    def test_holds_start_pose_under_gravity(self):
        """Both arms at the start pose, targets = start pose, gravity on, 2 s. Isaac: drift < 1e-3 rad. Real: the sag
        (gravcomp cancels gravity, so only the PD and the YAM's frictionloss act) is printed and bounded loosely."""
        for preset in kr.ARM_PRESETS:
            arm = kr.arm_drive(self.robot, preset)
            fd = kr.finger_drive(self.robot, preset)
            model, home = _scene(self.robot, fd, sides=("left", "right"), arm=arm)
            self.assertLess(model.opt.gravity[2], -9.0)
            data = mujoco.MjData(model)
            _set_q(model, data, home)
            _ctrl_from(model, data, home)
            mujoco.mj_forward(model, data)
            arm_idx = [model.jnt_qposadr[model.joint(n).id] for n in home if int(n[-1]) <= 6]
            q0 = data.qpos[arm_idx].copy()
            drift = 0.0
            for _ in range(1000):
                mujoco.mj_step(model, data)
                drift = max(drift, float(np.max(np.abs(data.qpos[arm_idx] - q0))))
            sag = float(np.max(np.abs(data.qpos[arm_idx] - q0)))
            print(f"[robodojo_arms hold] {self.robot} arm={preset}: max drift {drift:.2e} rad, final sag {sag:.2e} rad")
            self.assertTrue(np.isfinite(data.qpos).all())
            self.assertLess(drift, 1e-3 if preset == "isaac" else 2e-2, preset)
            self.assertEqual(data.ncon, 0)

    def test_step_response(self):
        """Each arm joint alone steps 0.1 rad from the start pose (kitchen dt 0.002, implicitfast, gravity on): stable,
        settles inside the friction deadband; 10-90 % rise time, overshoot and settling error printed per preset."""
        for preset in kr.ARM_PRESETS:
            arm = kr.arm_drive(self.robot, preset)
            model, home = _scene(self.robot, kr.finger_drive(self.robot, preset), arm=arm)
            friction = np.broadcast_to(arm.frictionloss, (6,))
            rows = []
            for k in range(6):
                name = f"{self.robot}_left_joint{k + 1}"
                jid = model.joint(name).id
                lo, hi = model.jnt_range[jid]
                step = 0.1 if home[name] + 0.1 <= hi else -0.1
                data = mujoco.MjData(model)
                _set_q(model, data, home)
                _ctrl_from(model, data, home)
                mujoco.mj_forward(model, data)
                data.ctrl[model.actuator(name).id] = home[name] + step
                adr = model.jnt_qposadr[jid]
                trace = []
                for _ in range(500):
                    mujoco.mj_step(model, data)
                    trace.append((data.qpos[adr] - home[name]) / step)
                trace = np.asarray(trace)
                self.assertTrue(np.isfinite(data.qpos).all(), f"{preset} joint{k + 1}")
                self.assertEqual([w.number for w in data.warning], [0] * len(data.warning))
                t10 = np.argmax(trace >= 0.1) * model.opt.timestep
                t90 = np.argmax(trace >= 0.9) * model.opt.timestep if (trace >= 0.9).any() else np.nan
                final = float(np.mean(trace[-50:]))
                deadband = friction[k] / arm.kp[k] / abs(step)
                rows.append(f"j{k + 1} rise {1000 * (t90 - t10):.0f} ms over {100 * (trace.max() - 1):+.1f}% "
                            f"err {100 * (1 - final):+.1f}%")  # fmt: skip
                self.assertLess(abs(1 - final), deadband + 0.05, f"{preset} joint{k + 1} did not settle: {rows[-1]}")
                self.assertLess(trace.max(), 1.5, f"{preset} joint{k + 1} overshoot: {rows[-1]}")
            print(f"[robodojo_arms step 0.1 rad] {self.robot} arm={preset}: " + "; ".join(rows))

    def test_fingers_close_on_a_box(self):
        for preset in kr.FINGER_PRESETS:
            fd = kr.finger_drive(self.robot, preset)
            for offset in (0.0, 0.01) if fd.coupled else (0.0,):
                with self.subTest(preset=preset, offset=offset):
                    self._grasp(fd, offset)

    def _grasp(self, fd, offset: float):
        """Ramp the finger target from open to closed at max_speed per 10 ms tick (the drivers' rule) around a 3 cm,
        0.1 kg floating cube at the TCP; hold 1.5 s."""
        arm = self.spec.arm("left")
        model, home = _scene(self.robot, fd)
        data = mujoco.MjData(model)
        _set_q(model, data, home)
        mujoco.mj_forward(model, data)
        R, p = data.site(arm.tcp_site).xmat.reshape(3, 3), data.site(arm.tcp_site).xpos.copy()
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R.ravel())
        centre = p + offset * R[:, 1]
        box = (
            f'<body name="box" pos="{" ".join(map(str, centre))}" quat="{" ".join(map(str, q))}" gravcomp="1">'
            '<freejoint/><geom name="box" type="box" size="0.015 0.015 0.015" mass="0.1"/></body>'
        )
        model, home = _scene(self.robot, fd, extra=box)
        data = mujoco.MjData(model)
        _set_q(model, data, home)
        _ctrl_from(model, data, home)
        mujoco.mj_forward(model, data)
        actuators = {model.actuator(a).name for a in range(model.nu)}
        fingers = [model.actuator(j).id for j in arm.finger_joints if j in actuators]
        lo, hi = fd.ctrlrange
        target, goal = arm.gripper_open, float(np.clip(arm.gripper_closed, lo, hi))
        box_id = model.body("box").id
        finger_ids = {model.body(b).id for b in arm.finger_bodies}
        squeeze, touched, spin = [], set(), 0.0
        n = 1500
        for i in range(n):
            if i % 5 == 0:
                step = fd.max_speed * 0.01 if fd.max_speed else np.inf
                target += float(np.clip(goal - target, -step, step))
                data.ctrl[fingers] = target
            mujoco.mj_step(model, data)
            if i >= n - 250:
                total, f = 0.0, np.zeros(6)
                for c in range(data.ncon):
                    con = data.contact[c]
                    bodies = {model.geom_bodyid[con.geom1], model.geom_bodyid[con.geom2]}
                    if box_id in bodies:
                        touched |= bodies & finger_ids
                        mujoco.mj_contactForce(model, data, c, f)
                        total += f[0]
                squeeze.append(total)
                spin = max(spin, float(np.linalg.norm(data.body("box").cvel[:3])))
        self.assertTrue(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
        self.assertEqual([w.number for w in data.warning], [0] * len(data.warning))
        self.assertEqual(touched, finger_ids, "both fingers hold the box")
        self.assertLess(np.linalg.norm(data.body("box").cvel[3:]), 0.01, "box held still")
        w, x, y, z = data.body("box").xquat
        tilt = np.degrees((Rotation.from_quat([x, y, z, w]) * Rotation.from_matrix(R).inv()).magnitude())
        self.assertLess(tilt, 3.0, "box keeps its orientation in the grip")
        error = (data.body("box").xpos - p) @ R
        self.assertLess(abs(error[0]) + abs(error[2]), 0.003, "box stays at the TCP")
        squeeze = np.asarray(squeeze)
        print(f"[robodojo_arms grasp] {self.robot} {fd.source.split(':')[0]} offset {offset * 1000:.0f} mm: squeeze "
              f"{squeeze.mean():.1f} +- {squeeze.std():.1f} N (both pads), box tilt {tilt:.2f} deg, max spin "
              f"{spin:.2f} rad/s, centre error {1000 * error[1]:+.2f} mm")  # fmt: skip
        if fd.coupled:
            self.assertLess(abs(error[1]), 1e-3, "coupled fingers re-centre the box")
            np.testing.assert_allclose(squeeze.mean(), 2 * fd.force, rtol=0.01)
            self.assertLess(squeeze.std(), 0.01 * fd.force)
        else:
            self.assertLess(abs(error[1]), 0.002)
            self.assertLess(squeeze.max(), 2 * fd.force + 1.0)


@unittest.skipUnless(_available("arx5"), "RoboDojo ARX X5 assets absent")
class TestArx5Spec(_ArmSpecTest, unittest.TestCase):
    robot = "arx5"


@unittest.skipUnless(_available("yam"), "RoboDojo YAM assets absent (scripts/tools/yam_build_assets.py)")
class TestYamSpec(_ArmSpecTest, unittest.TestCase):
    robot = "yam"

    def test_start_tcp_matches_build_report(self):
        report = json.loads((self.sources["urdf"].parent / "build_report.json").read_text())
        data = mujoco.MjData(self.model)
        _set_q(self.model, data, ra.home_qpos("yam"))
        mujoco.mj_forward(self.model, data)
        np.testing.assert_allclose(data.site("tcp").xpos, report["start_tcp_in_base"], atol=1e-4)
        self.assertEqual(list(ra.INIT["yam"][:6]), report["start_q"])

    def test_real_look_paints_the_shipped_finish(self):
        def visual_rgba(look, body):
            root = ET.fromstring(f'<mujoco><compiler angle="radian"/>{KITCHEN_OPTION}<worldbody/></mujoco>')
            ra.add_arm(root, root.find("worldbody"), "yam", "left", look=look)
            model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
            b = model.body(f"yam_left_{body}").id
            return [
                model.geom_rgba[g].tolist()
                for g in range(model.ngeom)
                if model.geom_bodyid[g] == b and model.geom_group[g] == 1
            ]

        white, black = [0.92, 0.92, 0.92, 1.0], [0.07, 0.07, 0.08, 1.0]
        for body, colour in (
            ("link2", white),
            ("link3", white),
            ("base", black),
            ("gripper", black),
            ("tip_left", black),
        ):
            for rgba in visual_rgba("real", body):
                np.testing.assert_allclose(rgba, colour, atol=1e-6)
        np.testing.assert_allclose(visual_rgba("vendor", "link2")[0], [0.0, 0.4, 0.6, 1.0], atol=1e-6)
        with self.assertRaises(ValueError):
            visual_rgba("chrome", "link2")


class _ReferenceTest:
    robot = ""

    @classmethod
    def setUpClass(cls):
        if not _available(cls.robot) or not REFERENCE.is_file():
            raise unittest.SkipTest("RoboDojo assets or tests/data/robodojo_robot_reference.json absent")
        cls.ref = json.loads(REFERENCE.read_text())["robots"][cls.robot]
        cls.model = mujoco.MjModel.from_xml_path(str(ra.arm_mjcf(cls.robot, kr.finger_drive(cls.robot, "isaac"))))

    def pose(self, q):
        data = mujoco.MjData(self.model)
        _set_q(self.model, data, q)
        mujoco.mj_forward(self.model, data)
        return data

    def test_same_usd(self):
        folder, _, usd = ra._FILES[self.robot]
        self.assertEqual(self.ref["usd_sha256"], ra.EXPECTED_SHA256[f"{folder}/{usd}"])

    def test_links_match_usd(self):
        m = self.model
        self.assertEqual(set(self.ref["links"]), {m.body(b).name for b in range(1, m.nbody)})
        data = self.pose({})
        for name, link in self.ref["links"].items():
            b = m.body(name).id
            if "mass" in link:
                self.assertAlmostEqual(m.body_mass[b], link["mass"], delta=1e-6 * link["mass"], msg=name)
            if "com" in link:
                np.testing.assert_allclose(m.body_ipos[b], link["com"], atol=1e-7, err_msg=name)
            if "inertia" in link and "mass" in link:
                np.testing.assert_allclose(_full_inertia(m, b), link["inertia"], atol=1e-8, err_msg=name)
            T = np.asarray(link["pose_at_zero"])
            np.testing.assert_allclose(_body_T(data, name)[:3, 3], T[:3, 3], atol=1e-6, err_msg=name)
            np.testing.assert_allclose(_body_T(data, name)[:3, :3], T[:3, :3], atol=1e-5, err_msg=name)

    def test_joints_match_usd(self):
        m = self.model
        for name, joint in self.ref["joints"].items():
            if "lower" not in joint:
                continue
            jid = m.joint(name).id
            np.testing.assert_allclose(m.jnt_range[jid], [joint["lower"], joint["upper"]], atol=2e-6, err_msg=name)
            np.testing.assert_allclose(m.jnt_axis[jid], joint["axis_in_child"], atol=1e-6, err_msg=name)
            self.assertEqual(m.body(m.jnt_bodyid[jid]).name, joint["child"])

    def test_colliders_match_usd(self):
        m = self.model
        for name, link in self.ref["links"].items():
            usd = link["colliders"]
            geoms = _collision_geoms(m, name)
            self.assertEqual(bool(usd), bool(geoms), name)
            approx = {c.get("approximation") for c in usd} - {None}
            self.assertEqual("convexDecomposition" in approx, name in ra.DECOMPOSE[self.robot], name)
            if name in ra.VISUAL_COLLIDERS[self.robot]:
                self.assertEqual([c["type"] for c in usd], ["Mesh"])
            cubes = [c for c in usd if c["type"] == "Cube"]
            boxes = [g for g in geoms if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
            self.assertEqual(len(cubes), len(boxes), name)
            for c, g in zip(cubes, boxes):
                np.testing.assert_allclose(2 * m.geom_size[g], c["box_size"], atol=1e-6)
                np.testing.assert_allclose(m.geom_pos[g], c["box_centre"], atol=1e-6)

    def test_camera_mesh_orientation(self):
        """The GLB housings: the collision hull's bounds in the link frame equal the USD visual mesh's (the importer
        used the GLB as stored; no axis change)."""
        m = self.model
        for name, link in self.ref["links"].items():
            if "visual_bounds" not in link:
                continue
            (g,) = _collision_geoms(m, name)
            mid = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            w, x, y, z = m.geom_quat[g]
            P = V @ Rotation.from_quat([x, y, z, w]).as_matrix().T + m.geom_pos[g]
            lo, hi = link["visual_bounds"][0]
            np.testing.assert_allclose(P.min(0), lo, atol=1e-5, err_msg=name)
            np.testing.assert_allclose(P.max(0), hi, atol=1e-5, err_msg=name)

    def test_frames_match_reference(self):
        frames = self.ref["frames"]
        data = self.pose({})
        np.testing.assert_allclose(data.site("tcp").xpos, frames["tcp_at_zero"], atol=1e-6)
        c = self.model.camera("wrist_cam").id
        T = np.asarray(frames["wrist_camera"]["pose_at_zero"])
        np.testing.assert_allclose(data.cam_xpos[c], T[:3, 3], atol=1e-6)
        np.testing.assert_allclose(data.cam_xmat[c].reshape(3, 3), T[:3, :3], atol=1e-5)

    def test_physx(self):
        if "physx" not in self.ref:
            self.skipTest("reference has no PhysX layer (run usd_robot_reference.py --physx)")
        px = self.ref["physx"]
        m = self.model
        for name, mass, com, inertia in zip(px["body_names"], px["masses"], px["coms"], px["inertias"]):
            b = m.body(name).id
            self.assertAlmostEqual(m.body_mass[b], mass, delta=1e-6 * mass, msg=name)
            np.testing.assert_allclose(m.body_ipos[b], com[:3], atol=1e-6, err_msg=name)
            np.testing.assert_allclose(
                np.linalg.eigvalsh(_full_inertia(m, b)), np.linalg.eigvalsh(np.reshape(inertia, (3, 3))), atol=1e-8
            )
        self.assertEqual(px["joint_names"], [f"joint{k}" for k in range(1, 9)])
        for k, name in enumerate(px["joint_names"]):
            group = "arm" if k < 6 else "gripper"
            drive = ra.DRIVES[self.robot][group]
            self.assertAlmostEqual(px["stiffness"][k], drive["kp"], places=3)
            self.assertAlmostEqual(px["damping"][k], drive["kv"], places=3)
            self.assertAlmostEqual(px["armature"][k], drive["armature"], places=6)
            self.assertAlmostEqual(px["max_force"][k], drive["effort"], places=3)
            if drive["velocity"] is not None:
                self.assertAlmostEqual(px["max_velocity"][k], drive["velocity"], places=4)
            np.testing.assert_allclose(m.jnt_range[m.joint(name).id], px["limits"][k], atol=2e-6, err_msg=name)
        np.testing.assert_allclose(px["default_joint_pos"], ra.INIT[self.robot], atol=1e-7)
        self.assertTrue(all(px["disable_gravities"]))
        for key, q in (("at_zero", {}), ("at_init", ra.home_qpos(self.robot))):
            np.testing.assert_allclose(
                px[f"joint_pos_{key}"], [q.get(f"joint{k}", 0.0) for k in range(1, 9)], atol=1e-6
            )
            data = self.pose(q)
            for name, pose in zip(px["body_names"], px[f"body_link_pose_{key}"]):
                np.testing.assert_allclose(data.body(name).xpos, pose[:3], atol=1e-5, err_msg=f"{name} {key}")
                w, x, y, z = data.body(name).xquat
                pw, px_, py, pz = pose[3:]
                angle = (Rotation.from_quat([x, y, z, w]).inv() * Rotation.from_quat([px_, py, pz, pw])).magnitude()
                self.assertLess(angle, 2e-5, f"{name} {key}")


@unittest.skipUnless(_available("arx5") and REFERENCE.is_file(), "RoboDojo ARX X5 assets or reference absent")
class TestArx5Reference(_ReferenceTest, unittest.TestCase):
    robot = "arx5"


@unittest.skipUnless(_available("yam") and REFERENCE.is_file(), "RoboDojo YAM assets or reference absent")
class TestYamReference(_ReferenceTest, unittest.TestCase):
    robot = "yam"


class TestCacheBuild(unittest.TestCase):
    """A cold cache builds once and publishes atomically; a missing source names the command that makes it."""

    @unittest.skipUnless(_available("yam"), "RoboDojo YAM assets absent")
    def test_cold_build_then_reuse(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"ROBODOJO_ARMS_CACHE": tmp}):
            fd = kr.finger_drive("yam", "isaac")
            path = ra.arm_mjcf("yam", fd)
            self.assertTrue(str(path).startswith(tmp))
            mtime = path.stat().st_mtime_ns
            self.assertEqual(ra.arm_mjcf("yam", fd), path)
            self.assertEqual(path.stat().st_mtime_ns, mtime)
            self.assertEqual([p.name for p in (Path(tmp) / "yam").iterdir()], [ra.cache_key("yam")])
            with mock.patch.object(ra, "BUILDER_VERSION", ra.BUILDER_VERSION + 1000):
                other = ra.arm_mjcf("yam", fd)
            self.assertNotEqual(other.parent, path.parent)
            mujoco.MjModel.from_xml_path(str(other))

    def test_missing_sources_name_the_fix(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"ROBODOJO_ASSETS": tmp}):
            with self.assertRaisesRegex(FileNotFoundError, "yam_build_assets.py --no-spheres"):
                ra.arm_sources("yam")
            with self.assertRaisesRegex(FileNotFoundError, "fetch_robodojo_assets.py"):
                ra.arm_mjcf("arx5")
        with self.assertRaises(ValueError):
            ra.arm_prefix("panda", "left")
        with self.assertRaises(ValueError):
            ra.arm_prefix("arx5", "middle")


if __name__ == "__main__":
    unittest.main()
