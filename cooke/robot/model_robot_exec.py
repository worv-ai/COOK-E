"""Executing absolute end-effector targets on the kitchen's dual ARX X5 / I2RT YAM (``--robot-control model``).

One ``move_eef`` (model_robot.py) names world tcp-site poses for one or both arms and gripper values. Here:

1. **Plan** (control thread, before any motion; :meth:`EefExecutor.plan`): a straight Cartesian line from the arm's
   commanded tcp pose (forward kinematics of its commanded joints) to the target, 1 cm / 2 deg apart, each point solved
   by damped least squares on the MuJoCo Jacobian at the tcp site (guarded_arms' solver: damping 0.03, rotation
   rows 0.3, joint limits 0.01 rad inside) on a scratch ``MjData``, warm-started from the previous point; the last point
   is iterated to convergence. When the line does not converge (typically a large turn of the tool on the way), the IK
   goal is solved from eight seeds and reached along a straight line in joint space (RoboDojo's cuRobo also plans in
   joint space). A target no seed reaches within 1 cm / 3 deg is ``unreachable``. The joint path is then checked at 16
   points (both arms together for a two-arm move) with guarded_arms' penetration guard (robot contacts deeper than
   max(start depth, 2 mm) + 0.1 mm; finger contacts with props are grasps; props this arm's fingers touch at the start
   count as held; a finger alone meeting a surface is left to the playing guard, since RoboProbe's notes tell the model
   that a target below the table "lands in the same place"): a hit is ``collision`` (the bodies are named). Either
   refuses the whole call; nothing moves.
2. **Time** (RoboProbe's rule, robot.eef_interface): the waypoint count keeps every joint under 0.05 rad per 25 Hz waypoint along
   the planned path (time-aligned for two arms); the jaw then takes 0.18 gripper units per waypoint; over 10 s is
   refused ("split it").
3. **Play** (every control tick, :meth:`EefExecutor.update`): the arm's target moves along the planned path's tcp
   poses with a smoothstep time profile over that duration; guarded_arms' per-tick IK (from the commanded joints, ``v = e / 0.05 s``,
   joint-speed scaled) tracks it with the penetration guard and the joint-target ramp (``ArmTracker``, a
   ``GuardedArms``). An arm the guard holds for 0.15 s is stopped there (``blocked``, with the
   contact); the composite command ends without executing its queued jaw action. Otherwise the arm settles: its joints still (0.05 rad/s) and the tcp within 5 mm / 2 deg, or still for 0.3 s
   (the soft real drives sag about 1 cm under a load; the arrival check reports it); still moving after 1 s is
   ``timeout`` (also cancels the queued jaw action). On successful arm completion the jaw moves through ``kitchen_dual_arm.FingerCommand`` (its speed ramp) and settles (at most
   1.5 s).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import mujoco
import numpy as np

from cooke.robot import guarded_arms as ga
from cooke.robot.kitchen_dual_arm import CONTROL_DT
from cooke.robot.model_robot_eef import (
    STEP_S,
    angle_between,
    gripper_metres,
    gripper_steps,
    joint_steps,
)

LINE_STEP_M, LINE_STEP_DEG = 0.01, 2.0
WAYPOINT_ITERATIONS, FINAL_ITERATIONS = 15, 300
IK_STEP_MAX = 0.2
UNREACHABLE_M, UNREACHABLE_DEG = 0.01, 3.0
COLLISION_SAMPLES = 16
BLOCKED_S = 0.15
SETTLE_M, SETTLE_DEG, SETTLE_QVEL = 0.005, 2.0, 0.05
SETTLE_MIN_S, SETTLE_MAX_S = 0.3, 1.0
JAW_MAX_S = 1.5
JAW_STILL = 0.01
JOINT_SPEED = 2.0
REAL_JOINT_LIMITS = {
    "arx5": ((-3.14, -0.05, -0.1, -1.6, -1.57, -2.0), (2.618, 3.50, 3.20, 1.55, 1.57, 2.0)),
}


def _smoothstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def _slerp_rot(r0: np.ndarray, r1: np.ndarray, u: float) -> np.ndarray:
    """Rotation matrix a fraction ``u`` of the way from ``r0`` to ``r1`` (shortest path)."""
    w = ga._rotvec(r1 @ r0.T)
    angle = float(np.linalg.norm(w))
    if angle < 1e-12:
        return r1.copy() if u >= 1.0 else r0.copy()
    quat = np.zeros(4)
    mujoco.mju_axisAngle2Quat(quat, w / angle, angle * u)
    step = np.zeros(9)
    mujoco.mju_quat2Mat(step, quat)
    return step.reshape(3, 3) @ r0


class ArmTracker(ga.GuardedArms):
    """guarded_arms' guarded IK, joint ramp and finger commands, driven by tcp targets."""

    def __init__(self, model, data, robot, *, joint_speed=JOINT_SPEED, finger=None, arm=None, graspable_bodies=()):
        super().__init__(
            model,
            data,
            robot,
            joint_speed=joint_speed,
            finger=finger,
            arm=arm,
            graspable_bodies=graspable_bodies,
        )
        self.contact = {}
        limits = REAL_JOINT_LIMITS.get(self.spec.name)
        self.real_limits = limits is not None and str(self.arm_drive.source).startswith("real")
        if self.real_limits:
            for arm in self.arms:
                arm.low = np.maximum(arm.low, np.asarray(limits[0]) + ga.LIMIT_MARGIN)
                arm.high = np.minimum(arm.high, np.asarray(limits[1]) - ga.LIMIT_MARGIN)

    def aim(self, index: int, position, rotation) -> None:
        arm = self.arms[index]
        arm.latched = True
        arm.ref_tcp_pos = np.asarray(position, float)
        arm.target_pos = np.asarray(position, float).copy()
        arm.target_rot = np.asarray(rotation, float).copy()

    def release(self, index: int) -> None:
        self.arms[index].unlatch()

    def drive(self, targets: dict, joint_targets=None) -> None:
        """One control tick: the IK step of every aimed arm, then fingers and joint targets into ``targets``."""
        previous = [arm.q.copy() for arm in self.arms]
        self.safety_reason = None
        for arm in self.arms:
            arm.blocked = False
        if any(arm.latched for arm in self.arms):
            self._step(joint_targets)
            if any(arm.blocked for arm in self.arms):
                self._name_contacts()
        guard = getattr(self, "shared_execution_guard", None)
        if guard is not None:
            self._pose_scratch([(arm, arm.q) for arm in self.arms])
            self.safety_reason = guard(self.scratch)
            if self.safety_reason:
                for index, arm in enumerate(self.arms):
                    arm.q = previous[index]
                    arm.blocked = True
                    self.contact[index] = self.safety_reason
        self.blocked = any(arm.blocked for arm in self.arms)
        for arm in self.arms:
            if not self.safety_reason:
                arm.finger.update(targets)
            targets.update(zip(arm.spec.arm_joints, arm.q.tolist()))

    def _name_contacts(self) -> None:
        """The deepest guard pair of each blocked arm (the scratch still holds the rejected candidates)."""
        for pair, (depth, arms) in sorted(self._penetrations().items(), key=lambda kv: -kv[1][0]):
            for index in arms:
                if self.arms[index].blocked and index not in self.contact:
                    names = [self.model.body(int(self.model.geom_bodyid[g])).name for g in pair]
                    self.contact[index] = f"{names[0]} with {names[1]}, {depth * 1000:.0f} mm"

    def tcp(self, index: int, q=None) -> tuple[np.ndarray, np.ndarray]:
        """World tcp pose of arm ``index`` at its commanded joints (or ``q``), the other arms at theirs."""
        arms = [(arm, arm.q) for arm in self.arms]
        if q is not None:
            arms[index] = (self.arms[index], np.asarray(q, float))
        self._pose_scratch(arms)
        site = self.arms[index].site
        return self.scratch.site_xpos[site].copy(), self.scratch.site_xmat[site].reshape(3, 3).copy()


@dataclass
class ArmMotion:
    index: int
    side: str
    start_pos: np.ndarray
    start_rot: np.ndarray
    goal_pos: np.ndarray
    goal_rot: np.ndarray
    path: np.ndarray
    poses: list = field(default_factory=list)
    kind: str = "line"
    status: str = "moving"
    blocked_s: float = 0.0
    detail: str = ""

    def pose_at(self, u: float) -> tuple[np.ndarray, np.ndarray]:
        """The tracked pose a fraction ``u`` along the path (between forward-kinematics samples)."""
        if len(self.poses) < 2:
            return self.goal_pos, self.goal_rot
        x = min(max(u, 0.0), 1.0) * (len(self.poses) - 1)
        k = min(int(x), len(self.poses) - 2)
        (p0, r0), (p1, r1) = self.poses[k], self.poses[k + 1]
        return p0 + (x - k) * (p1 - p0), _slerp_rot(r0, r1, x - k)


@dataclass
class Motion:
    """One accepted move_eef: arm paths, then the jaws."""

    arms: list[ArmMotion]
    jaws: dict
    steps_arm: int
    steps_jaw: int
    t0: float = 0.0
    phase: str = "arm"
    phase_t: float = 0.0
    log: list = field(default_factory=list)

    @property
    def steps(self) -> int:
        return self.steps_arm + self.steps_jaw

    @property
    def duration(self) -> float:
        return self.steps_arm * STEP_S


class EefExecutor:
    """Plans and plays move_eef targets on both arms (module docstring). ``planner_name``: the planner the robot
    interface text and the episode record name."""

    planner_name = "ik"

    def __init__(
        self,
        model,
        data,
        robot,
        *,
        finger=None,
        arm=None,
        graspable_bodies=(),
        joint_speed=JOINT_SPEED,
    ):
        self.model, self.data, self.robot = model, data, robot
        self.tracker = ArmTracker(
            model, data, robot, joint_speed=joint_speed, finger=finger, arm=arm, graspable_bodies=graspable_bodies
        )
        self.sides = [arm.spec.side for arm in self.tracker.arms]
        self.motion: Motion | None = None
        self.jaw_goal = {}
        self.last_outcome: dict = {}

    def index(self, side: str) -> int:
        return self.sides.index(side)

    @property
    def busy(self) -> bool:
        return self.motion is not None

    def measured_tcp(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        site = self.tracker.arms[self.index(side)].site
        return self.data.site_xpos[site].copy(), self.data.site_xmat[site].reshape(3, 3).copy()

    def joints(self, side: str) -> np.ndarray:
        return self.data.qpos[self.tracker.arms[self.index(side)].qadr].copy()

    def finger_q(self, side: str) -> float:
        spec = self.tracker.arms[self.index(side)].spec
        return float(self.data.joint(spec.finger_joints[0]).qpos[0])

    def resync(self) -> None:
        """Commanded joints and fingers at the measured state, nothing playing (scene restored, episode start)."""
        self.motion = None
        for arm in self.tracker.arms:
            arm.unlatch()
            arm.q = self.data.qpos[arm.qadr].copy()
            arm.finger.reset(float(self.data.joint(arm.spec.finger_joints[0]).qpos[0]))
        self.tracker.contact.clear()

    def _held_bodies(self, index: int) -> set[int]:
        """Prop bodies this arm's fingers touch now (carried with the hand, so not obstacles of its path)."""
        tracker, data, held = self.tracker, self.data, set()
        for i in range(int(data.ncon)):
            b1, b2 = (int(self.model.geom_bodyid[int(g)]) for g in data.contact.geom[i])
            for a, b in ((b1, b2), (b2, b1)):
                if tracker.finger_body[a] and tracker.body_arm[a] == index and tracker.object_body[b]:
                    held |= ga._descendants(self.model, b)
        return held

    def _fk(self, s, arm, q) -> tuple[np.ndarray, np.ndarray]:
        s.qpos[arm.qadr] = q
        mujoco.mj_kinematics(self.model, s)
        mujoco.mj_comPos(self.model, s)
        return s.site_xpos[arm.site].copy(), s.site_xmat[arm.site].reshape(3, 3).copy()

    def _ik(self, s, arm, q, p_goal, r_goal, iterations, jac_buffers) -> np.ndarray:
        """guarded_arms' damped least squares (full steps, at most IK_STEP_MAX rad) from ``q`` toward a pose."""
        jacp, jacr = jac_buffers
        weight = ga.ROT_WEIGHT
        for _ in range(iterations):
            p, r = self._fk(s, arm, q)
            e_p = p_goal - p
            e_r = ga._rotvec(r_goal @ r.T)
            if np.linalg.norm(e_p) < 2e-4 and np.linalg.norm(e_r) < math.radians(0.2):
                break
            mujoco.mj_jacSite(self.model, s, jacp, jacr, arm.site)
            jac = np.vstack((jacp[:, arm.vadr], weight * jacr[:, arm.vadr]))
            dq = jac.T @ np.linalg.solve(jac @ jac.T + ga.DAMPING**2 * np.eye(6), np.r_[e_p, weight * e_r])
            dq *= min(1.0, IK_STEP_MAX / max(float(np.max(np.abs(dq))), 1e-12))
            q = np.clip(q + dq, arm.low, arm.high)
        return q

    def _errors(self, s, arm, q, pos_goal, rot_goal) -> tuple[float, float]:
        p, r = self._fk(s, arm, q)
        return float(np.linalg.norm(pos_goal - p)), angle_between(r, rot_goal)

    def _solve(self, index, pos_goal, rot_goal, scratch=None, qpos=None, commanded=None):
        """(joint path, kind, final position error m, final angle error deg) to a tcp pose, from the commanded joints.

        ``line``: the straight Cartesian line, 1 cm / 2 deg apart, each point warm-started from the previous. When the
        line does not converge (a large turn of the tool on the way, a joint limit) but the pose is reachable:
        ``joint``, the IK goal from the commanded joints, the start pose or six perturbed seeds (the nearest
        converged one), reached along a straight line in joint space (as a joint-space planner would; RoboDojo's
        cuRobo plans in joint space too). ``scratch`` / ``qpos`` / ``commanded`` (all three: another thread's probe on
        a state snapshot) default to the tracker's scratch, the live state and the arms' commanded joints."""
        tracker = self.tracker
        arm = tracker.arms[index]
        s = tracker.scratch if scratch is None else scratch
        s.qpos[:] = self.data.qpos if qpos is None else qpos
        for i, other in enumerate(tracker.arms):
            s.qpos[other.qadr] = other.q if commanded is None else commanded[i]
        buffers = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        q0 = s.qpos[arm.qadr].copy()
        p0, r0 = self._fk(s, arm, q0)
        distance, angle = float(np.linalg.norm(pos_goal - p0)), angle_between(r0, rot_goal)
        n = max(1, int(math.ceil(distance / LINE_STEP_M)), int(math.ceil(angle / LINE_STEP_DEG)))
        q, path = q0.copy(), [q0.copy()]
        for k in range(1, n + 1):
            u = k / n
            iterations = FINAL_ITERATIONS if k == n else WAYPOINT_ITERATIONS
            q = self._ik(s, arm, q, p0 + u * (pos_goal - p0), _slerp_rot(r0, rot_goal, u), iterations, buffers)
            path.append(q.copy())
        error = self._errors(s, arm, q, pos_goal, rot_goal)
        if error[0] <= UNREACHABLE_M and error[1] <= UNREACHABLE_DEG:
            return np.asarray(path), "line", error[0], error[1]
        rng = np.random.default_rng(index)
        seeds = [q0, arm.home] + [np.clip(q0 + rng.normal(0.0, 0.6, q0.shape), arm.low, arm.high) for _ in range(6)]
        best, found = (error, q), None
        for seed in seeds:
            goal = self._ik(s, arm, np.asarray(seed, float).copy(), pos_goal, rot_goal, FINAL_ITERATIONS, buffers)
            err = self._errors(s, arm, goal, pos_goal, rot_goal)
            if err[0] <= UNREACHABLE_M and err[1] <= UNREACHABLE_DEG:
                if found is None or np.max(np.abs(goal - q0)) < np.max(np.abs(found - q0)):
                    found = goal
            elif err[0] + 0.01 * err[1] < best[0][0] + 0.01 * best[0][1]:
                best = (err, goal)
        if found is None:
            return np.asarray(path), "none", best[0][0], best[0][1]
        steps = max(1, int(math.ceil(float(np.max(np.abs(found - q0))) / 0.02)))
        path = q0 + np.linspace(0.0, 1.0, steps + 1)[:, None] * (found - q0)
        return path, "joint", *self._errors(s, arm, found, pos_goal, rot_goal)

    def _poses(self, index, path) -> list[tuple[np.ndarray, np.ndarray]]:
        """World tcp poses along a joint path (what the playing IK tracks)."""
        tracker = self.tracker
        arm = tracker.arms[index]
        s = tracker.scratch
        s.qpos[:] = self.data.qpos
        for other in tracker.arms:
            s.qpos[other.qadr] = other.q
        return [self._fk(s, arm, q) for q in path]

    def _label(self, geom: int) -> str:
        """A geom's body name; a world geom (worktop, wall) by its own name."""
        body = int(self.model.geom_bodyid[geom])
        name = self.model.body(body).name
        if body == 0 and self.model.geom(geom).name:
            name += f" ({self.model.geom(geom).name})"
        return name

    def _collision(self, paths: dict) -> str | None:
        """The first guard hit along the planned paths (both arms at the same fraction), or None."""
        tracker = self.tracker
        held = {index: self._held_bodies(index) for index in paths}
        tracker._pose_scratch([(a, a.q) for a in tracker.arms])
        baseline = tracker._penetrations()
        samples = COLLISION_SAMPLES
        for u in np.linspace(0.0, 1.0, samples + 1)[1:]:
            arms = []
            for index, arm in enumerate(tracker.arms):
                if index in paths:
                    path = paths[index]
                    x = u * (len(path) - 1)
                    k = min(int(x), len(path) - 2) if len(path) > 1 else 0
                    q = path[k] + (x - k) * (path[min(k + 1, len(path) - 1)] - path[k])
                    arms.append((arm, q))
                else:
                    arms.append((arm, arm.q))
            tracker._pose_scratch(arms)
            guard = getattr(self, "shared_workspace_guard", None)
            if guard is not None:
                reason = guard(tracker.scratch)
                if reason:
                    return f"{tracker.arms[next(iter(paths))].spec.side} arm: {reason}"
            for pair, (depth, involved) in tracker._penetrations().items():
                if depth <= max(baseline.get(pair, (0.0,))[0], ga.GUARD_FLOOR) + ga.GUARD_SLACK:
                    continue
                bodies = [int(self.model.geom_bodyid[g]) for g in pair]
                moving = [i for i in involved if i in paths]
                if not moving or all(any(b in held[i] for b in bodies) for i in moving):
                    continue
                robot = [b for b in bodies if tracker.body_arm[b] >= 0]
                if len(robot) == 1 and tracker.finger_body[robot[0]]:
                    continue
                names = [self._label(g) for g in pair]
                side = tracker.arms[moving[0]].spec.side
                return f"{side} arm: {names[0]} with {names[1]} at {u:.0%} of the path"
        return None

    def plan(self, targets: dict, jaws: dict) -> tuple[Motion | None, str | None, str | None]:
        """``targets``: side -> (world tcp position, rotation); ``jaws``: side -> gripper units (0 closed .. 1 open).
        Returns (motion, None, None), or (None, refused side, planner status) when the call is refused."""
        paths, arms = {}, []
        for side in sorted(targets):
            index = self.index(side)
            pos, rot = (np.asarray(v, float) for v in targets[side])
            path, kind, error_m, error_deg = self._solve(index, pos, rot)
            if kind == "none":
                return (
                    None,
                    side,
                    (
                        "IK search found no solution within tolerance for the requested position and orientation; "
                        f"best candidate error: position {error_m * 100:.1f} cm, orientation {error_deg:.0f} deg "
                        f"(tolerances: {UNREACHABLE_M * 100:.1f} cm, {UNREACHABLE_DEG:.0f} deg)"
                    ),
                )
            paths[index] = path
            poses = self._poses(index, path)
            arms.append(ArmMotion(index, side, *poses[0], pos, rot, path, poses=poses, kind=kind))
        if paths:
            hit = self._collision(paths)
            if hit is not None:
                return None, hit.split(" ", 1)[0], f"collision ({hit})"
        moves = {}
        for side, value in jaws.items():
            start = self.jaw_goal.get(side)
            if start is None:
                from cooke.robot.model_robot_eef import gripper_value

                start = gripper_value(self.tracker.arms[self.index(side)].spec, self.finger_q(side))
            moves[side] = (float(start), float(value))
        steps_arm = joint_steps({m.side: m.path for m in arms}) if arms else 0
        steps_jaw = gripper_steps(moves)
        if steps_arm + steps_jaw == 0:
            steps_arm = 1
        return Motion(arms, moves, steps_arm, steps_jaw), None, None

    def probe(self):
        """A reachability probe for another thread (the scripted stand-in): ``probe(side, position, rotation)``
        solves on its own scratch from a snapshot of this tick's state and commanded joints (no collision check)."""
        scratch = mujoco.MjData(self.model)
        qpos = self.data.qpos.copy()
        commanded = [arm.q.copy() for arm in self.tracker.arms]

        def reachable(side, position, rotation) -> bool:
            _, kind, _, _ = self._solve(
                self.index(side), np.asarray(position, float), np.asarray(rotation, float), scratch, qpos, commanded
            )
            return kind != "none"

        return reachable

    def start(self, motion: Motion, t: float) -> None:
        motion.t0 = motion.phase_t = float(t)
        self.tracker.contact.clear()
        if not motion.arms:
            motion.phase = "jaw" if motion.jaws else "arm"
            if motion.jaws:
                self._jaws(motion)
        for m in motion.arms:
            self.tracker.aim(m.index, m.start_pos, m.start_rot)
        self.motion = motion

    def open_jaw(self, side: str, t: float, value: float = 1.0) -> None:
        """Open one jaw now (a hand-over's release on pull, cleanup_collab: the person's hand holds what it holds).
        Idle: a jaw-only motion (the model is asked again once it has opened); while a motion plays, its jaw goal alone
        (the motion goes on)."""
        if self.motion is None:
            motion, _, _ = self.plan({}, {side: float(value)})
            self.start(motion, t)
            return
        arm = self.tracker.arms[self.index(side)]
        arm.finger.set_goal(metres=gripper_metres(arm.spec, float(value)))
        self.jaw_goal[side] = float(value)

    def _jaws(self, motion: Motion) -> None:
        for side, (_, value) in motion.jaws.items():
            arm = self.tracker.arms[self.index(side)]
            arm.finger.set_goal(metres=gripper_metres(arm.spec, value))
            self.jaw_goal[side] = float(value)

    def _abort_motion(self, motion: Motion) -> dict:
        """End a blocked composite command without executing its queued jaw action."""
        for arm in motion.arms:
            self.tracker.release(arm.index)
            if arm.status not in ("blocked", "timeout", "done", "settled"):
                arm.status, arm.detail = "blocked", "paired arm stopped; pending gripper command cancelled"
        if motion.phase == "jaw":
            from cooke.robot.model_robot_eef import gripper_value

            for side in motion.jaws:
                arm = self.tracker.arms[self.index(side)]
                arm.finger.set_goal(metres=arm.finger.command)
                self.jaw_goal[side] = gripper_value(arm.spec, arm.finger.command)
        motion.phase = "done"
        self.motion = None
        self.last_outcome = {arm.side: (arm.status, arm.detail) for arm in motion.arms}
        for side in motion.jaws:
            self.last_outcome.setdefault(side, ("blocked", "gripper command cancelled by execution guard"))
        return self.last_outcome

    def update(self, targets: dict, t: float) -> dict | None:
        """One control tick. Returns the finished motion's outcome {side: (status, detail)} once, else None."""
        motion, tracker = self.motion, self.tracker
        if motion is not None and motion.phase == "arm":
            u = _smoothstep((t - motion.t0) / max(motion.duration, 1e-9))
            for m in motion.arms:
                if m.status == "moving":
                    tracker.aim(m.index, *m.pose_at(u))
        tracker.shared_execution_guard = getattr(self, "shared_execution_guard", None)
        tracker.drive(targets, None)
        if motion is not None and getattr(tracker, "safety_reason", None):
            for arm in motion.arms:
                arm.status, arm.detail = "blocked", tracker.safety_reason
            return self._abort_motion(motion)
        if motion is None:
            return None
        dt = CONTROL_DT
        for m in motion.arms:
            arm = tracker.arms[m.index]
            if m.status in ("moving", "settling") and arm.blocked:
                m.blocked_s += dt
                if m.blocked_s >= BLOCKED_S:
                    m.status, m.detail = "blocked", tracker.contact.get(m.index, "contact")
                    tracker.release(m.index)
            else:
                m.blocked_s = 0.0
        if any(arm.status == "blocked" for arm in motion.arms):
            return self._abort_motion(motion)
        if motion.phase == "arm" and t - motion.t0 >= motion.duration:
            motion.phase, motion.phase_t = "settle", t
            for m in motion.arms:
                if m.status == "moving":
                    m.status = "settling"
        if motion.phase == "settle":
            waiting = False
            for m in motion.arms:
                if m.status != "settling":
                    continue
                pos, rot = self.measured_tcp(m.side)
                arm = tracker.arms[m.index]
                still = float(np.max(np.abs(self.data.qvel[arm.vadr]))) < SETTLE_QVEL
                off_m, off_deg = float(np.linalg.norm(pos - m.goal_pos)), angle_between(rot, m.goal_rot)
                arrived = off_m < SETTLE_M and off_deg < SETTLE_DEG
                if still and (t - motion.phase_t >= SETTLE_MIN_S or arrived):
                    m.status = "done" if arrived else "settled"
                    m.detail = f"{off_m * 1000:.1f} mm and {off_deg:.1f} deg from the target"
                elif t - motion.phase_t >= SETTLE_MAX_S:
                    m.status, m.detail = "timeout", f"still moving, {off_m * 1000:.0f} mm and {off_deg:.1f} deg away"
                else:
                    waiting = True
            if any(arm.status == "timeout" for arm in motion.arms):
                return self._abort_motion(motion)
            if not waiting:
                for m in motion.arms:
                    tracker.release(m.index)
                motion.phase, motion.phase_t = "jaw", t
                self._jaws(motion)
        if motion.phase == "jaw":
            done = t - motion.phase_t >= motion.steps_jaw * STEP_S
            unsettled = set()
            for side in motion.jaws:
                arm = tracker.arms[self.index(side)]
                speed = abs(float(self.data.joint(arm.spec.finger_joints[0]).qvel[0]))
                settled = arm.finger.settled and speed < JAW_STILL
                if not settled:
                    unsettled.add(side)
                done = done and settled
            if done or t - motion.phase_t >= JAW_MAX_S + motion.steps_jaw * STEP_S:
                motion.phase = "done"
                self.motion = None
                self.last_outcome = {m.side: (m.status, m.detail) for m in motion.arms}
                for side in motion.jaws:
                    if side in unsettled:
                        prior = self.last_outcome.get(side, ("", ""))[1]
                        self.last_outcome[side] = (
                            "jaw_timeout",
                            (prior + "; " if prior else "") + "gripper did not settle before its deadline",
                        )
                    else:
                        self.last_outcome.setdefault(side, ("done", "gripper motion settled; grasp is unverified"))
                return self.last_outcome
        return None

    def close(self):
        """Nothing to release: the IK planner holds no worker or device."""

    def record(self) -> dict:
        """Episode rows (left, right): ``robot_model_active`` bool[2] (the arm plays a motion), ``robot_model_blocked``
        bool[2] (the guard held its IK step this tick), ``robot_model_gripper`` float32[2] (commanded gripper units, 1
        open .. 0 closed; NaN before the first command), ``robot_tcp_target`` float64[2, 7] (world tcp target x, y, z,
        qw, qx, qy, qz of the playing arm; NaN otherwise)."""
        target = np.full((len(self.sides), 7), np.nan)
        active = np.zeros(len(self.sides), dtype=bool)
        for i, arm in enumerate(self.tracker.arms):
            if arm.latched and arm.target_pos is not None:
                active[i] = True
                target[i, :3] = arm.target_pos
                target[i, 3:] = ga._quat(arm.target_rot)
        return {
            "robot_model_active": active,
            "robot_model_blocked": np.array([arm.blocked for arm in self.tracker.arms], dtype=bool),
            "robot_model_gripper": np.array([self.jaw_goal.get(side, np.nan) for side in self.sides], np.float32),
            "robot_tcp_target": target,
        }
