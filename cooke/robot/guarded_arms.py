"""Guarded inverse kinematics of the kitchen's dual-arm robot (``model_robot_exec.ArmTracker`` builds on it).

IK: damped least squares on the MuJoCo Jacobian at the arm's ``tcp`` site, one step per control tick on a scratch
``MjData`` at the commanded joints (``q``, not the measured ones): ``v = clip(e / 0.05 s)`` (0.5 m/s, 2 rad/s),
``dq = J^T (J J^T + 0.03^2 I)^-1 [v; 0.3 w]`` with the rotation rows weighted 0.3, scaled so no joint exceeds
``min(joint_speed, ArmDrive.max_speed)``, clipped 0.01 rad inside the joint limits and within 0.15 rad of the measured
joints (a stalled arm cannot wind up a far target). A penetration guard checks the candidate on the same scratch
data: an arm whose candidate deepens a robot penetration more than 0.1 mm beyond ``max(baseline, 2 mm)`` holds this
tick (``blocked``); robot finger contacts with movable props are grasps, not collisions. Every change of ``q`` is
ramped at that per-joint speed, so ``|q(t+dt) - q(t)| <= speed * dt``.
"""

from __future__ import annotations

from dataclasses import replace
import math

import mujoco
import numpy as np

from cooke.robot.kitchen_dual_arm import (
    CONTROL_DT,
    RIG_BODY,
    FingerCommand,
    built_arm_drive,
    built_finger_drive,
)
from cooke.robot.kitchen_robots import (
    DUAL_ARM_ROBOTS,
    ArmDrive,
    ArmSpec,
    FingerDrive,
    KitchenRobot,
    robot_spec,
)

TAU = 0.05
MAX_LINEAR, MAX_ANGULAR = 0.5, 2.0
DAMPING = 0.03
ROT_WEIGHT = 0.3
LIMIT_MARGIN = 0.01
MAX_LEAD = 0.15
GUARD_FLOOR, GUARD_SLACK = 0.002, 0.0001
HOME_SPEED = 0.5
MAX_JOINT_SPEED = 5.0


def _descendants(model, body: int) -> set[int]:
    result = {body}
    for index in range(body + 1, model.nbody):
        if int(model.body_parentid[index]) in result:
            result.add(index)
    return result


def _quat(rotation: np.ndarray) -> np.ndarray:
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(rotation).ravel())
    return quat


def _rotvec(rotation: np.ndarray) -> np.ndarray:
    """Axis * angle of a rotation matrix (shortest path)."""
    quat = _quat(rotation)
    if quat[0] < 0:
        quat = -quat
    vel = np.zeros(3)
    mujoco.mju_quat2Vel(vel, quat, 1.0)
    return vel


class _Arm:
    """State of one arm."""

    def __init__(self, model, data, spec: ArmSpec, finger: FingerCommand, speed: np.ndarray, home: np.ndarray):
        joints = [model.joint(name).id for name in spec.arm_joints]
        self.spec, self.finger, self.speed, self.home = spec, finger, speed, home
        self.qadr = np.asarray(model.jnt_qposadr[joints], dtype=int)
        self.vadr = np.asarray(model.jnt_dofadr[joints], dtype=int)
        self.low = model.jnt_range[joints, 0] + LIMIT_MARGIN
        self.high = model.jnt_range[joints, 1] - LIMIT_MARGIN
        self.site = model.site(spec.tcp_site).id
        self.base = model.body(spec.base_body).id
        self.homing = self.button_down = False
        self.q = data.qpos[self.qadr].copy()
        self.latched = self.need_release = self.lost = self.blocked = False
        self.trigger = 0.0
        self.ref_tcp_pos = self.ref_tcp_rot = None
        self.ref_ctrl_pos = self.ref_ctrl_rot = None
        self.ref_map = None
        self.target_pos = self.target_rot = None

    def unlatch(self) -> None:
        self.latched = False
        self.ref_tcp_pos = self.ref_tcp_rot = self.ref_ctrl_pos = self.ref_ctrl_rot = self.ref_map = None
        self.target_pos = self.target_rot = None


class GuardedArms:
    """Both arms of a dual-arm kitchen robot: commanded joints, guarded IK steps and finger commands."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        robot: str | KitchenRobot,
        *,
        joint_speed: float = 2.0,
        finger: FingerDrive | None = None,
        arm: ArmDrive | None = None,
        graspable_bodies: tuple[str, ...] = (),
        dt: float = CONTROL_DT,
    ) -> None:
        self.spec = robot if isinstance(robot, KitchenRobot) else robot_spec(robot)
        if self.spec.name not in DUAL_ARM_ROBOTS:
            raise ValueError(f"The arm tracker drives {' / '.join(DUAL_ARM_ROBOTS)}, not {self.spec.name}")
        if not (math.isfinite(joint_speed) and 0 < joint_speed <= MAX_JOINT_SPEED):
            raise ValueError(f"--robot-joint-speed must be in (0, {MAX_JOINT_SPEED:g}] rad/s")
        self.model, self.data = model, data
        self.joint_speed, self.dt = float(joint_speed), float(dt)
        self.finger_drive = finger if finger is not None else built_finger_drive(model)
        self.arm_drive = arm if arm is not None else built_arm_drive(model)
        drive = self.finger_drive
        if drive.max_speed is None:
            drive = replace(drive, max_speed=0.5 * (drive.ctrlrange[1] - drive.ctrlrange[0]) / self.dt)
        self.rig = model.body(RIG_BODY).id
        key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
        self.arms: list[_Arm] = []
        self.body_arm = np.full(model.nbody, -1, dtype=int)
        self.finger_body = np.zeros(model.nbody, dtype=bool)
        for index, spec in enumerate(self.spec.arms):
            joints = [model.joint(name).id for name in spec.arm_joints]
            if key >= 0:
                home = model.key_qpos[key][model.jnt_qposadr[joints]].copy()
            else:
                home = np.asarray(spec.arm_home, dtype=float)
            speed = np.full(len(joints), self.joint_speed)
            if self.arm_drive.max_speed is not None:
                speed = np.minimum(speed, np.asarray(self.arm_drive.max_speed, dtype=float))
            start = float(data.joint(spec.finger_joints[0]).qpos[0])
            command = FingerCommand(model, spec, drive, self.dt, start)
            self.arms.append(_Arm(model, data, spec, command, speed, home))
            for body in _descendants(model, model.body(spec.base_body).id):
                self.body_arm[body] = index
            for name in spec.finger_bodies:
                self.finger_body[model.body(name).id] = True
        self.object_body = np.zeros(model.nbody, dtype=bool)
        for j in range(model.njnt):
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                self.object_body[list(_descendants(model, int(model.jnt_bodyid[j])))] = True
        for name in graspable_bodies:
            self.object_body[list(_descendants(model, model.body(name).id))] = True
        self.object_body[self.body_arm >= 0] = False
        self.scratch = mujoco.MjData(model)
        self.jacp, self.jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self.scratch = mujoco.MjData(model)
        self.jacp, self.jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self.blocked = False

    @property
    def homing(self) -> bool:
        return any(arm.homing for arm in self.arms)

    def _pose_scratch(self, arms) -> None:
        """Scratch data at the live state with the given arms at their commanded joints (kinematics, collision)."""
        s = self.scratch
        s.qpos[:] = self.data.qpos
        if self.model.nmocap:
            s.mocap_pos[:] = self.data.mocap_pos
            s.mocap_quat[:] = self.data.mocap_quat
        for arm, q in arms:
            s.qpos[arm.qadr] = q
        mujoco.mj_kinematics(self.model, s)
        mujoco.mj_comPos(self.model, s)
        if self.model.nflex:
            mujoco.mj_flex(self.model, s)
        mujoco.mj_collision(self.model, s)

    def _penetrations(self) -> dict:
        """{geom pair: (depth, arm indices)} of robot-arm contacts deeper than 2 mm, finger grasps excluded."""
        s, result = self.scratch, {}
        n = int(s.ncon)
        if not n:
            return result
        dist = s.contact.dist[:n]
        for i in np.flatnonzero(dist < -GUARD_FLOOR):
            g1, g2 = (int(g) for g in s.contact.geom[i])
            b1, b2 = int(self.model.geom_bodyid[g1]), int(self.model.geom_bodyid[g2])
            arms = {int(a) for a in (self.body_arm[b1], self.body_arm[b2]) if a >= 0}
            if not arms:
                continue
            if (self.finger_body[b1] and self.object_body[b2]) or (self.finger_body[b2] and self.object_body[b1]):
                continue
            pair = (min(g1, g2), max(g1, g2))
            depth = -float(dist[i])
            if pair not in result or depth > result[pair][0]:
                result[pair] = (depth, arms)
        return result

    def _step(self, joint_targets=None) -> None:
        """One guarded IK / homing step of every latched (or homing) arm."""
        moving = [arm for arm in self.arms if arm.latched or arm.homing]
        self._pose_scratch([(arm, arm.q) for arm in self.arms])
        baseline = self._penetrations()
        s, candidates = self.scratch, []
        for arm in moving:
            measured = self.data.qpos[arm.qadr]
            if joint_targets is not None and self.arms.index(arm) in joint_targets:
                candidate = np.clip(joint_targets[self.arms.index(arm)], arm.low, arm.high)
            elif arm.homing:
                step = np.minimum(arm.speed, HOME_SPEED) * self.dt
                candidate = arm.q + np.clip(arm.home - arm.q, -step, step)
            else:
                position = s.site_xpos[arm.site].copy()
                rotation = s.site_xmat[arm.site].reshape(3, 3).copy()
                if arm.ref_tcp_pos is None:
                    arm.ref_tcp_pos, arm.ref_tcp_rot = position, rotation
                    arm.target_pos, arm.target_rot = position.copy(), rotation.copy()
                v = (arm.target_pos - position) / TAU
                w = _rotvec(arm.target_rot @ rotation.T) / TAU
                v *= min(1.0, MAX_LINEAR / max(float(np.linalg.norm(v)), 1e-12))
                w *= min(1.0, MAX_ANGULAR / max(float(np.linalg.norm(w)), 1e-12))
                mujoco.mj_jacSite(self.model, s, self.jacp, self.jacr, arm.site)
                jac = np.vstack((self.jacp[:, arm.vadr], ROT_WEIGHT * self.jacr[:, arm.vadr]))
                dq = jac.T @ np.linalg.solve(jac @ jac.T + DAMPING**2 * np.eye(6), np.r_[v, ROT_WEIGHT * w])
                dq *= min(1.0, float(np.min(arm.speed / np.maximum(np.abs(dq), 1e-12))))
                candidate = np.clip(arm.q + dq * self.dt, arm.low, arm.high)
            candidate = np.clip(candidate, measured - MAX_LEAD, measured + MAX_LEAD)
            step = arm.speed * self.dt
            candidates.append((arm, arm.q + np.clip(candidate - arm.q, -step, step)))
        if not candidates:
            return
        others = [(arm, arm.q) for arm in self.arms if arm not in moving]
        self._pose_scratch(candidates + others)
        blocked: set[int] = set()
        for pair, (depth, arms) in self._penetrations().items():
            if depth > max(baseline.get(pair, (0.0,))[0], GUARD_FLOOR) + GUARD_SLACK:
                blocked |= arms
        for arm, candidate in candidates:
            if self.arms.index(arm) in blocked:
                arm.blocked = True
            else:
                arm.q = candidate
                if arm.homing and np.allclose(arm.q, arm.home, atol=1e-6):
                    arm.homing = False
