"""A scripted pick-and-place human on the MuJoCo GR1 (``--gr1-control scripted``): RoboDojo's scripted stand-in human.

RoboDojo's two-agent runs drive the human through ``move_eef`` (robodojo/human_eef.py); its scripted stand-in
(``HumanEefStandIn`` + ``standin_targets``) takes each human item in turn: above it, down and close, up, to the
basket's half toward the person, open. This module plays the same human on the kitchen GR1 with RoboDojo's own motion
pipeline: the stand-in's targets (``human_eef.standin_targets``, unchanged), the hand path (``human_planner.hand_path``:
minimum jerk, an arc over the table edge) and its duration (``human_planner.reach_duration``) times ``slowdown``, the
GR1 whole-body IK (``human_retarget.Gr1Ik`` on the same GR1 + Shadow model: waist and both arms, a person's posture
preferences and joint ranges, keep-out boxes for the table and the basket, the head looking at the target, the free arm
relaxing toward ``REST`` at the joint speed cap), the top pinch (fingers forward and 55 deg down) and the grip timing
(``GRIP_SECONDS`` x ``slowdown``). The body logic is ``human_eef.LiveHuman``'s, ported: it solves at 25 Hz and the
solved joints are played on the GR1's position drives (``hold_joint_targets``), interpolated to the control rate.

Frame: the solver works in the *human frame* H, RoboDojo's world as seen from this GR1: the GR1's start stance is at
(0, 0.70) facing -y and the floor is z = 0 (``HumanFrame``). On the table kitchen (RoboDojo's table) H is RoboDojo's world
itself, so the stand-in's targets read as in RoboDojo's traces (``right_z=1.0755`` ...).

Grasp, as RoboDojo's human: closing the hand plans for the nearest item within 4.5 cm of the pinch point; the actual
hand must also reach the selected anchor before attachment. It is attached kinematically relative to the hand (its
free joint follows the GR1's ``r_hand_pitch`` every control tick); opening lets it fall. The hand's contacts with that
item are off from the reach down until the hand has withdrawn (gr1_autopilot/welds.py's collision bits), so the
fingers do not shove it before the close.

Differences from RoboDojo (also in :data:`DEVIATIONS`): the GR1 drives track the solved joints in physics (RoboDojo
poses the avatar kinematically); the pelvis stays at the kitchen GR1's standing height (RoboDojo's human stands 10 cm
taller relative to the table) and the legs hold still (RoboDojo's stand-in never steps either); when every item is in,
the empty hand clears the workspace (RoboDojo's run ends as the last item lands); three refusals in a row end the script.

Plug-in: ``controller.gr1_autopilot`` (the slot the clip autopilot uses: ``update(hold_joint_targets)`` first in every
``_send_command``, ``base_teleop_active``, ``bind``, ``record``, ``control_source_code``, ``reset``, ``log``).
"""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cooke.robot import eef_interface as ex
from cooke.human import human_eef as he
from cooke.human.human_planner import (
    EDGE_CLEARANCE,
    basket_slots,
    hand_path,
    reach_duration,
)
from cooke.human.human_retarget import (
    ARM,
    FINGER_TILT_DEG,
    WAIST,
    Box,
    Gr1Ik,
    Placement,
    _frame,
    base_transform,
    gr1_dex_model,
)
from cooke.human.gr1_mobile_base import BASE_JOINTS

PREFIX = "prop_"
IK_DT = he.IK_DT
FIRST_LOOK = 0.24
STAND_Y = 0.70
HEAD = ("head_yaw", "head_pitch")
HAND_ROOT = {"l": "l_hand_pitch", "r": "r_hand_pitch"}
COLLISION_GROUPS = (0, 3)
HAND_BITS, ITEM_BITS = (2, 1), (4, 5)
RETREAT_M, RETREAT_TIMEOUT_S = 0.03, 1.0
WITHDRAW_LOW_X = 0.157
MAX_REFUSALS = 3
STATE_CODES = dict(waiting=0, idle=1, moving=2, gripping=3, done=4, returning=5, blocked=6, blocked_holding=7)
CONTROL_SOURCE_AUTOPILOT = 1
DEFAULT_REACH_M = 0.55
LOW_HAND_BEHIND_M = 0.07


def arm_mask(names) -> np.ndarray:
    """True for the body joints a hold keeps still (waist, arms, head), False for the finger joints (lh_*, rh_*),
    whose grip controls keep running during a pause: a hand closing on what it touches is no tracking error (once
    a pause on a plate drifted rh_MFJ2 0.16 rad with no arm joint moved, and the resume was rejected)."""
    return np.array([not str(n).startswith(("lh_", "rh_")) for n in names], dtype=bool)

class InteractionBlocked(RuntimeError):
    """The measured world does not permit a planned grasp or release event."""


HUMAN_CAMERA = "cam_human"
RD_PELVIS_Z = 1.08 - 0.012
RD_TABLE_TOP = 0.95

DEVIATIONS = [
    "the stand-in's targets, hand path, reach durations, grip timing, whole-body IK, top pinch and attachment grasp "
    "are RoboDojo's (human_eef.standin_targets / LiveHuman, human_planner, human_retarget.Gr1Ik); the solved joints "
    "drive the MuJoCo GR1's position servos (RoboDojo poses its avatar kinematically), so the hand lags the plan by "
    "the drives' tracking error",
    "the pelvis stays at the kitchen GR1's standing height, 1.5 cm above the table top (RoboDojo's human pelvis is "
    "12 cm above it: that human stands about 10 cm taller relative to the table); the legs hold still (RoboDojo's "
    "stand-in does not step either)",
    "a held item is attached kinematically to the GR1 hand (its free joint set every 10 ms control tick); the hand's "
    "contacts with it are off from the reach down until the hand has withdrawn 3 cm after the release",
    "when every item is in, the empty hand clears the workspace (the stand-in's give_up); RoboDojo's run ends as the last item "
    "lands, before the stand-in would give up",
    "three refusals in a row end the script (RoboDojo's stand-in would repeat a refused target until the budget)",
]


class HumanFrame:
    """World <-> human frame H: the GR1's start stance at (0, STAND_Y) facing -y, the floor at z = 0."""

    def __init__(self, base_xy, base_yaw: float, floor_z: float):
        self.base = np.array([float(base_xy[0]), float(base_xy[1]), float(floor_z)])
        self.R = Rotation.from_euler("z", -math.pi / 2 - float(base_yaw)).as_matrix()
        self.offset = np.array([0.0, STAND_Y, 0.0])

    def point(self, p_world) -> np.ndarray:
        return self.R @ (np.asarray(p_world, float) - self.base) + self.offset

    def world_point(self, p_h) -> np.ndarray:
        return self.R.T @ (np.asarray(p_h, float) - self.offset) + self.base

    def rotation(self, r_world) -> np.ndarray:
        return self.R @ np.asarray(r_world, float).reshape(3, 3)

    def world_rotation(self, r_h) -> np.ndarray:
        return self.R.T @ np.asarray(r_h, float).reshape(3, 3)

    @classmethod
    def from_scene(cls, model, data) -> "HumanFrame":
        """From the GR1's current base joints and the kitchen floor (``hri_kitchen`` body; else the soles)."""
        xy = [float(data.qpos[model.joint(n).qposadr[0]]) for n in BASE_JOINTS[:2]]
        yaw = float(data.qpos[model.joint(BASE_JOINTS[2]).qposadr[0]])
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hri_kitchen") >= 0:
            floor = float(data.xpos[model.body("hri_kitchen").id][2])
        else:
            floor = float(min(data.xpos[model.body(f"{s}_foot_roll").id][2] for s in "lr")) - 0.067
        return cls(xy, yaw, floor)


def _quat_wxyz(rotation) -> np.ndarray:
    return np.roll(Rotation.from_matrix(np.asarray(rotation, float)).as_quat(), 1)


def object_offsets(objects: dict) -> dict:
    """{name: origin in the body frame} of scenario objects: the body origin itself (0) for every shipped kind."""
    return {name: np.zeros(3) for name in objects}


def _subtree(model, root: int) -> np.ndarray:
    inside = np.zeros(model.nbody, dtype=bool)
    inside[root] = True
    for body in range(root + 1, model.nbody):
        inside[body] = inside[model.body_parentid[body]]
    return np.flatnonzero(inside)


def collision_geoms(model, root_body: int) -> np.ndarray:
    geoms = np.flatnonzero(np.isin(model.geom_bodyid, _subtree(model, root_body)))
    geoms = geoms[np.isin(model.geom_group[geoms], COLLISION_GROUPS)]
    return geoms[(model.geom_contype[geoms] > 0) | (model.geom_conaffinity[geoms] > 0)]


def geom_extent_along(model, data, geoms, axis_world) -> float:
    """Extent (m) of the geoms' oriented bounding boxes along a world axis."""
    axis = np.asarray(axis_world, float) / max(float(np.linalg.norm(axis_world)), 1e-9)
    lo, hi = np.inf, -np.inf
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    for g in np.asarray(geoms, int):
        R = data.geom_xmat[g].reshape(3, 3)
        centre, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
        corners = data.geom_xpos[g] + (centre + signs * half) @ R.T
        along = corners @ axis
        lo, hi = min(lo, along.min()), max(hi, along.max())
    return float(hi - lo) if hi > lo else 0.0


def human_eye_offset() -> tuple[np.ndarray, np.ndarray]:
    """RoboDojo's eye camera (human_eef.HUMAN_VIEW) in the ``head_pitch`` frame: (offset, view direction), from the
    rest pose of RoboDojo's own LiveHuman placement (pelvis 1.068 m, table 0.95 m), as LiveHuman._head_camera."""
    from cooke.human.human_eef import HUMAN_VIEW

    model = gr1_dex_model()
    ik = Gr1Ik(model, Placement(x=0.0, y=STAND_Y, z=RD_PELVIS_Z, yaw_deg=-90.0), IK_DT)
    mujoco.mj_kinematics(ik.m, ik.d)
    head = model.body("head_pitch").id
    T = ik.T_world_base
    R = T[:3, :3] @ ik.d.xmat[head].reshape(3, 3)
    p = T[:3, :3] @ ik.d.xpos[head] + T[:3, 3]
    eye = np.array([HUMAN_VIEW["eye"][0], HUMAN_VIEW["eye"][1], RD_TABLE_TOP + HUMAN_VIEW["eye"][2]])
    target = np.array([HUMAN_VIEW["target"][0], HUMAN_VIEW["target"][1], RD_TABLE_TOP + HUMAN_VIEW["target"][2]])
    return R.T @ (eye - p), R.T @ (target - eye)


@lru_cache(maxsize=1)
def _eye_offset_cached() -> tuple[tuple[float, ...], tuple[float, ...]]:
    offset, direction = human_eye_offset()
    return tuple(offset.tolist()), tuple(direction.tolist())


def human_eye_pose(model, data, width: int = 640, height: int = 480):
    """{cam_human: (eye, forward, up, vertical fov deg)} of the GR1's eyes in the world (EpisodeCameras poses)."""
    from cooke.human.human_eef import HUMAN_VIEW

    head = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "head_pitch")
    if head < 0:
        return {}
    offset, direction = (np.asarray(v) for v in _eye_offset_cached())
    R = data.xmat[head].reshape(3, 3)
    forward = R @ direction
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    up = np.cross(right / np.linalg.norm(right), forward)
    fovy = math.degrees(2 * math.atan(math.tan(math.radians(HUMAN_VIEW["fov"]) / 2) * height / width))
    return {HUMAN_CAMERA: (data.xpos[head] + R @ offset, forward, up, fovy)}


CLEARANCE_TOLERANCE_M = 0.005


def position_error(point, goal, axes):
    """Endpoint error in metres: a point goal or an H-frame clearance region."""
    if "clearance" in axes:
        return float(np.linalg.norm(np.maximum(np.asarray(axes["clearance"]) - point[1:3], 0.0)))
    return float(np.linalg.norm(point - goal))


class PickPlaceBody:
    """The GR1's body, solved at 25 Hz: hand targets in H in, joint frames out (LiveHuman.move without the avatar)."""

    def __init__(self, pelvis_h, yaw_h: float, table, obstacles, start_q: dict | None = None):
        self.model = gr1_dex_model()
        self.placement = Placement(x=float(pelvis_h[0]), y=float(pelvis_h[1]), z=float(pelvis_h[2]))
        self.placement.yaw_deg = math.degrees(yaw_h)
        self.ik = Gr1Ik(self.model, self.placement, IK_DT)
        self.ik.obstacles = list(obstacles)
        self.T = base_transform(*pelvis_h, yaw_h)
        self.ik.set_base(self.T)
        names = [*WAIST, *(f"{s}_{j}" for s in "lr" for j in ARM), *HEAD]
        fingers = [self.model.joint(j).name for j in range(self.model.njnt)]
        fingers = [n for n in fingers if n.startswith(("lh_", "rh_"))]
        self.names = names + fingers
        self.qadr = np.array([self.ik._qadr(n) for n in self.names])
        if start_q:
            for name, value in start_q.items():
                if name in names:
                    self.ik.d.qpos[self.ik._qadr(name)] = value
        mujoco.mj_kinematics(self.ik.m, self.ik.d)
        self.table = table
        self.closure = {"l": 0.0, "r": 0.0}
        self.gripper = {"l": 1.0, "r": 1.0}
        self.engaged = {"l": None, "r": None}
        self.held = {"l": None, "r": None}
        self.grasp_frame = None
        self.finger_pose = None
        self.grasp_offset = None

    def joints(self) -> np.ndarray:
        return self.ik.d.qpos[self.qadr].copy()

    def pinch(self, side: str) -> np.ndarray:
        if self.grasp_offset is not None:
            offset = self.grasp_offset(side)
        else:
            offset = self.ik.hands[side].at(self.closure[side])[0]
        return self.T[:3, :3] @ self.ik.point(side, offset) + self.T[:3, 3]

    def hand_rotation(self, side: str) -> np.ndarray:
        body = self.model.body(HAND_ROOT[side]).id
        return self.T[:3, :3] @ self.ik.d.xmat[body].reshape(3, 3)

    def lean_deg(self) -> float:
        return math.degrees(self.ik.d.qpos[self.ik._qadr("torso_waist_pitch")])

    def _target_frame(self, side: str, point: np.ndarray):
        """LiveHuman._target_frame: the wrist rotation of a person's top pinch at ``point`` and the pinch offset."""
        if self.grasp_frame is not None:
            return self.grasp_frame(side, point)
        center, opposition, reach = self.ik.hands[side].at(self.closure[side])
        out = np.asarray(point[:2], float) - self.T[:2, 3]
        out = out / max(np.linalg.norm(out), 1e-6) + self.T[:2, 0]
        out = np.array([*out / max(np.linalg.norm(out), 1e-6), 0.0])
        tilt = math.radians(FINGER_TILT_DEG)
        R = (
            _frame(out, math.cos(tilt) * out + math.sin(tilt) * np.array([0.0, 0.0, -1.0]))
            @ _frame(opposition, reach).T
        )
        return R, center

    def solve(self, goals: dict, *, rotations=(), accuracy=None) -> None:
        """One IK waypoint; H-frame goals and optional per-hand position_m/rotation_rad accuracy."""
        tasks = dict(goals)
        for side in ("l", "r"):
            if side not in tasks and self.engaged[side] is not None:
                tasks[side] = self.engaged[side]
        if not tasks:
            tasks = {"l": self.pinch("l")}
        order = sorted(tasks, key=lambda s: s not in goals)
        side = order[0]
        R, center = self._target_frame(side, tasks[side])
        also = None
        if len(order) > 1:
            other = order[1]
            R2, center2 = self._target_frame(other, tasks[other])
            also = (other, tasks[other], R2, center2, self._fingers(other))
        self.ik.step(
            side,
            tasks[side],
            R,
            center,
            self._fingers(side),
            also=also,
            required_rotations=rotations,
            **({"accuracy": accuracy} if accuracy else {}),
        )
        mujoco.mj_kinematics(self.ik.m, self.ik.d)

    def _fingers(self, side: str):
        return self.closure[side] if self.finger_pose is None else self.finger_pose(side)

    def save(self):
        return (self.ik.d.qpos.copy(), *deepcopy((self.closure, self.gripper, self.engaged, self.held)))

    def restore(self, saved) -> None:
        self.closure, self.gripper, self.engaged, self.held = deepcopy(saved[1:])
        self.ik.d.qpos[:] = saved[0]
        mujoco.mj_kinematics(self.ik.m, self.ik.d)


class ScriptedPickPlaceHuman:
    """RoboDojo's scripted stand-in human on the GR1 (module docstring); the ``gr1_autopilot`` slot's surface."""

    style = "default"
    natural = None
    solid_worktop = False
    solid_withdraw = False
    play_dt = IK_DT
    motion_rate = 1.5

    def __init__(
        self,
        model,
        data,
        items: list[str],
        container: str,
        *,
        offsets: dict | None = None,
        slowdown: float = 1.0,
        goal: str = he.HUMAN_GOAL,
        require_recording: bool = True,
        controller=None,
        retract: bool = True,
    ):
        if not (math.isfinite(slowdown) and slowdown > 0):
            raise ValueError("the scripted human's slowdown must be finite and positive")
        if not items:
            raise ValueError("the scripted human needs at least one item to put in the container")
        self.model, self.data, self.controller = model, data, controller
        self.items, self.container = list(items), str(container)
        self.slowdown, self.goal, self.retract = float(slowdown), goal, bool(retract)
        self.require_recording = bool(require_recording)
        offsets = offsets or {}
        self.body_id = {n: model.body(PREFIX + n).id for n in [*self.items, self.container]}
        self.offset = {n: np.asarray(offsets.get(n, (0.0, 0.0, 0.0)), float) for n in self.body_id}
        self.free = {}
        for name in self.items:
            joint = model.joint(f"{PREFIX}{name}_free")
            self.free[name] = (int(joint.qposadr[0]), int(joint.dofadr[0]))
        self.hand_body = {s: model.body(HAND_ROOT[s]).id for s in "lr"}
        self.hand_geoms = {s: collision_geoms(model, self.hand_body[s]) for s in "lr"}
        self.item_geoms = {n: collision_geoms(model, self.body_id[n]) for n in self.items}
        self.base_names = tuple(n for n in BASE_JOINTS if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) >= 0)
        self.base_adr = np.array([model.joint(n).qposadr[0] for n in self.base_names])
        self.leg_names = [model.joint(j).name for j in range(model.njnt) if "_leg_" in model.joint(j).name]
        self.leg_adr = np.array([model.joint(n).qposadr[0] for n in self.leg_names], dtype=int)
        self.log: list[dict] = []
        self.timeline = None
        self.body = None
        self.reset()

    def reset(self) -> None:
        """Retry / reset: drop the holds and the plan, start again from the scene as it is (at the next recording)."""
        for name in list(getattr(self, "attached", {}) or {}):
            self._detach(name)
        for pair in list(getattr(self, "contacts_off", set()) or set()):
            self._enable_contacts(*pair)
        self.attached: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
        self.contacts_off: set[tuple[str, str]] = set()
        self.saved_bits: dict[int, tuple[int, int]] = {}
        self.pending_restore: dict[tuple[str, str], float] = {}
        self.state = "waiting"
        self.t0 = None
        self.frames: list[np.ndarray] = []
        self.events: list[tuple[int, str, str, str]] = []
        self.play_t0 = 0.0
        self.next_ask = math.inf
        self.target = None
        self.hold_base = self.data.qpos[self.base_adr].copy()
        self.hold_legs = self.data.qpos[self.leg_adr].copy()
        self.released: list[str] = []
        self.decisions: list[dict] = []
        self.history: list[dict] = []
        self.refusals = 0
        self.last_targets: dict = {}
        self.finished_at = None
        self.last_release_t = None
        self.gave_up = False
        self.solve_s = 0.0
        self.frame = None
        self.k_frame = 0
        self.natural = None
        self.blocked_reason = None
        self.release_checks = {}
        self._execution_paused = False
        self._clock_time = self._clock_sim = None

    def bind(self, timeline, viewer=None) -> None:
        self.timeline = timeline

    def base_teleop_active(self) -> bool:
        return False

    def control_source(self) -> str:
        return "autopilot"

    def control_source_code(self) -> int:
        return CONTROL_SOURCE_AUTOPILOT

    def record(self) -> np.ndarray:
        """int32[4] per recorded row: state code, the item being worked on (index, -1 none), move frame, held mask."""
        todo = [n for n in self.items if n not in self.released]
        index = self.items.index(todo[0]) if todo and self.state != "done" else -1
        mask = sum(1 << self.items.index(n) for n in self.attached)
        return np.array([STATE_CODES.get(self.state, 0), index, self.k_frame, mask], dtype=np.int32)

    def _recording(self) -> bool:
        episodes = getattr(self.controller, "episodes", None)
        if not self.require_recording or episodes is None:
            return True
        return bool(getattr(episodes, "recording", False))

    def prepare(self, now: float) -> None:
        """Prepare private motion frames without advancing events or the live world."""
        if self.state == "waiting":
            if self._recording():
                self._start(now)
            else:
                return
        if not self.frames and self.state not in ("done", "blocked", "blocked_holding") and now >= self.next_ask:
            self._decide(now)

    def preview(self, now: float) -> dict:
        """Sample already prepared actor targets; no event, object or world writes."""
        target = self.target
        base, legs = self.hold_base, self.hold_legs
        if self.frames:
            u = max(0.0, (float(now) - self.play_t0) / self.play_dt)
            if u >= len(self.frames):
                target = self.frames[-1]
            else:
                k = int(u)
                previous = self.from_target if k == 0 else self.frames[k - 1]
                target = (1 - (u - k)) * previous + (u - k) * self.frames[k]
            playing = getattr(self.natural, "playing", None)
            if playing is not None:
                for which, sequence in enumerate(playing):
                    if sequence is None:
                        continue
                    k = min(int(u), len(sequence) - 1)
                    previous = (
                        (self.natural.from_base if which == 0 else self.natural.from_legs)
                        if k == 0
                        else sequence[k - 1]
                    )
                    value = sequence[-1] if u >= len(sequence) else (1 - (u - k)) * previous + (u - k) * sequence[k]
                    if which == 0:
                        base = value
                    else:
                        legs = value
        out = {} if target is None else dict(zip(self.body.names, map(float, target)))
        out.update(zip(self.base_names, map(float, base)))
        out.update(zip(self.leg_names, map(float, legs)))
        return out

    def update(self, hold_joint_targets: dict, *, execution_time=None, paused: bool = False) -> None:
        sim_now = float(self.data.time)
        if execution_time is None:
            if self._clock_time is None:
                self._clock_time = sim_now
            elif not paused:
                self._clock_time += max(0.0, sim_now - self._clock_sim)
            now = self._clock_time
        else:
            now = self._clock_time = float(execution_time)
        self._clock_sim = sim_now
        was_paused = self._execution_paused
        self._execution_paused = bool(paused)
        if self.target is not None and (paused or was_paused):
            actual = np.array([self.data.qpos[self.model.joint(n).qposadr[0]] for n in self.body.names])
            tracking_error = np.abs(actual - self.target)
            if paused and not was_paused:
                self._pause_tracking_error = tracking_error.copy()
                self._pause_target = self.target.copy()
                self._pause_pose = dict(zip(self.body.names, map(float, actual)))
                self._pause_pose.update(zip(self.base_names, map(float, self.data.qpos[self.base_adr])))
                self._pause_pose.update(zip(self.leg_names, map(float, self.data.qpos[self.leg_adr])))
                self._emit(
                    "motion_pause_entered",
                    execution_time=now,
                    phase=getattr(self, "phase_name", None),
                    actual_pose=dict(self._pause_pose),
                    command_target={
                        **dict(zip(self.body.names, map(float, self.target))),
                        **dict(zip(self.base_names, map(float, self.hold_base))),
                        **dict(zip(self.leg_names, map(float, self.hold_legs))),
                    },
                )
            if was_paused and not paused:
                baseline = getattr(self, "_pause_tracking_error", np.zeros_like(tracking_error))
                arm = arm_mask(self.body.names)
                if np.max((tracking_error - baseline)[arm], initial=0.0) > 0.08:
                    self.block("resume rejected: tracking error increased during hold", now)
        if not paused:
            self.prepare(now)
            if self.frames:
                self._advance(now)
        if self.blocked_reason:
            self._execution_paused = True
        self._carry()
        self._restore_contacts(sim_now)
        self._write(hold_joint_targets, self.target)
        if paused and self.target is not None:
            hold_joint_targets.update({n: v for n, v in self._pause_pose.items() if not n.startswith(("lh_", "rh_"))})

    def block(self, reason: str, now: float | None = None) -> None:
        """Stop queued events, retain actual attachments and hold measured joints."""
        self.blocked_reason = reason
        self.frames, self.events = [], []
        self.next_ask = math.inf
        self.state = "blocked_holding" if self.attached else "blocked"
        self._execution_paused = True
        if self.body is not None:
            self.target = np.array([self.data.qpos[self.model.joint(n).qposadr[0]] for n in self.body.names])
            for side in "lr":
                self.body.held[side] = next((n for n, value in self.attached.items() if value[0] == side), None)
                self.body.engaged[side] = self.frame.point(self.measured_pinch(side)) if self.body.held[side] else None
            self.hold_base = self.data.qpos[self.base_adr].copy()
            self.hold_legs = self.data.qpos[self.leg_adr].copy()
            self._pause_pose = dict(zip(self.body.names, map(float, self.target)))
            self._pause_pose.update(zip(self.base_names, map(float, self.hold_base)))
            self._pause_pose.update(zip(self.leg_names, map(float, self.hold_legs)))
            self._pause_target = self.target.copy()
            self._pause_tracking_error = np.zeros_like(self.target)
        if self.natural is not None:
            self.natural.playing = None

    def _write(self, hold: dict, target) -> None:
        if target is not None:
            for name, value in zip(self.body.names, target):
                hold[name] = float(value)
        for name, value in zip(self.base_names, self.hold_base):
            hold[name] = float(value)
        for name, value in zip(self.leg_names, self.hold_legs):
            hold[name] = float(value)
        if self.natural is not None and not self._execution_paused:
            self.natural.overlay(hold)

    def _start(self, now: float) -> None:
        self.t0 = now
        self.frame = HumanFrame.from_scene(self.model, self.data)
        self.hold_base = self.data.qpos[self.base_adr].copy()
        self.hold_legs = self.data.qpos[self.leg_adr].copy()
        pelvis = self.frame.point(self.data.xpos[self.model.body("base").id])
        yaw = math.atan2(*(self.frame.rotation(self.data.xmat[self.model.body("base").id].reshape(3, 3))[1::-1, 0]))
        start_q = {}
        for j in range(self.model.njnt):
            name = self.model.joint(j).name
            if name.startswith(("torso_waist", "head_", "l_", "r_")) and "_leg_" not in name:
                start_q[name] = float(self.data.qpos[self.model.jnt_qposadr[j]])
        self.table, obstacles = self._scene_obstacles()
        self.body = PickPlaceBody(pelvis, yaw, self.table, obstacles, start_q)
        self.body.T[:3, :3] = self.frame.rotation(self.data.xmat[self.model.body("base").id].reshape(3, 3))
        self.body.ik.set_base(self.body.T)
        self.target = self.body.joints()
        if self.style == "natural":
            from cooke.human.natural_human import NaturalMotion

            self.natural = NaturalMotion(self)
        self.state = "idle"
        self.next_ask = now + FIRST_LOOK
        self._emit("scripted_human_start", items=list(self.items), container=self.container, slowdown=self.slowdown)

    def origin(self, name: str) -> np.ndarray:
        """An object's RoboDojo origin in the world."""
        b = self.body_id[name]
        return self.data.xpos[b] + self.data.xmat[b].reshape(3, 3) @ self.offset[name]

    def objects_h(self) -> dict:
        return {n: self.frame.point(self.origin(n)) for n in self.body_id}

    def _scene_obstacles(self):
        """((table top z, the human's table edge y) in H, keep-out boxes in H: the worktop slab and the container's
        floor and walls, as human_planner.keep_out_boxes builds them from RoboDojo's layout)."""
        top_geoms = [
            g
            for g in range(self.model.ngeom)
            if "preparation_counter" in self.model.body(int(self.model.geom_bodyid[g])).name
            and "_top" in self.model.geom(g).name
            and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])
        ]
        boxes, tops, edges = [], [], []
        for g in top_geoms:
            R = self.data.geom_xmat[g].reshape(3, 3)
            centre = self.data.geom_xpos[g] + R @ self.model.geom_aabb[g][:3]
            half = self.model.geom_aabb[g][3:]
            Rh = self.frame.rotation(R)
            c = self.frame.point(centre)
            boxes.append(Box(c, Rh, half.copy()))
            ext = np.abs(Rh) @ half
            tops.append(float(c[2] + ext[2]))
            edges.append(float(c[1] + ext[1]))
        if not boxes:
            raise ValueError("the scripted human found no worktop (a preparation_counter *_top geom) in the scene")
        table = (max(tops), max(edges))
        b = self.body_id[self.container]
        Rb = self.frame.rotation(self.data.xmat[b].reshape(3, 3))
        c = self.frame.point(self.origin(self.container))
        extent = self.container_extent()
        exh, eyh, ezh = extent / 2
        wall = 0.008
        for centre, half in (
            ((0, 0, -ezh + wall / 2), (exh, eyh, wall / 2)),
            ((exh - wall / 2, 0, 0), (wall / 2, eyh, ezh)),
            ((-exh + wall / 2, 0, 0), (wall / 2, eyh, ezh)),
            ((0, eyh - wall / 2, 0), (exh, wall / 2, ezh)),
            ((0, -eyh + wall / 2, 0), (exh, wall / 2, ezh)),
        ):
            boxes.append(Box(c + Rb @ np.asarray(centre, float), Rb, np.asarray(half, float)))
        return table, boxes

    def container_extent(self) -> np.ndarray:
        """The container's bounding-box extents (from its collision geoms)."""
        b = self.body_id[self.container]
        R = self.data.xmat[b].reshape(3, 3)
        geoms = collision_geoms(self.model, b)
        return np.array([geom_extent_along(self.model, self.data, geoms, R[:, k]) for k in range(3)])

    def _spec(self, name: str) -> dict:
        specs = getattr(self, "specs", None) or {}
        return specs.get(name) or {}

    def drops(self) -> list[np.ndarray]:
        """human_eef.ModelHumanEef._standin's drop spots: the container's three slots toward the person, 12 cm above
        its origin, when its far edge is within the lean; else spots on the table before the robot."""
        objects = self.objects_h()
        centre = objects[self.container]
        extent = self.container_extent()
        rotation = self.frame.rotation(self.data.xmat[self.body_id[self.container]].reshape(3, 3))
        yaw = round(math.atan2(rotation[1, 0], rotation[0, 0]), 3)
        quat = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        if centre[1] + extent[1] / 2 > 0.05:
            record = dict(default_pos=centre.tolist(), default_ori=quat)
            spots = basket_slots(record, extent, "near")
            return [np.array([x, y, centre[2] + 0.12]) for x, y in spots]
        return [np.array([x, 0.07, self.table[0] + 0.06]) for x in (-0.12, 0.0, 0.12)]

    def _todo(self) -> list[str]:
        """The items still to put in, the next one first (a subclass may override it)."""
        return [n for n in self.items if n not in self.released]

    def _observation(self) -> str:
        points = {s: self.body.pinch(s) for s in ("l", "r")}
        text = he.state_block(self.goal, points, self.body.gripper, self.body.held)
        parts = [
            (("left" if s == "l" else "right") + " hand", float(np.linalg.norm(points[s] - target)))
            for s, target in self.last_targets.items()
        ]
        self.last_targets = {}
        if parts:
            text += "\nArrival check for the previous move_eef target: "
            text += "; ".join(f"{name} {offset * 1000:.0f} mm away" for name, offset in parts) + "."
        return text

    def _decide(self, now: float) -> None:
        t = round(now - self.t0, 3)
        objects = self.objects_h()
        todo = self._todo()
        drops = self.drops()
        k = min(len(self.released), len(drops) - 1)
        if self.gave_up:
            targets = {}
        elif self.natural is not None:
            targets = self.natural.standin_targets(objects, todo, drops[k:])
        else:
            targets = he.standin_targets(self.body, objects, todo, drops[k:])
        observation = self._observation()
        if targets:
            named = {label: None for label in he.LABELS}
            named.update(targets)
            args = dict(tool="move_eef", move_eef=dict(targets=named, note="scripted"), give_up=None)
        else:
            reason = "scripted: done" if not todo else "scripted: refused"
            args = dict(tool="give_up", move_eef=None, give_up=dict(reason=reason, hindsight=""))
        record = dict(
            kind="decision", k=len(self.decisions), t_issue=t, t_apply=t, latency_s=0.0, timing=["free", None]
        )
        record.update(args=args, meta={}, input=dict(observation=observation))
        self.decisions.append(record)
        if not targets:
            self.gave_up = True
            self._result(t, "give_up", args["give_up"]["reason"])
            self.finished_at = t
            if self.retract and any(e is not None for e in self.body.engaged.values()):
                self._play(now, self._retract_frames(), [], "returning")
            else:
                self.state = "done"
            return
        by_hand, error = he.parse_targets(args["move_eef"], he.human_bounds((0.0, STAND_Y), self.table[0]))
        if error is not None:
            self._refuse(now, t, error)
            return
        started = time.perf_counter()
        frames, events, result = self._move(by_hand, objects)
        solved = time.perf_counter() - started
        self.solve_s += solved
        if frames is None:
            self._refuse(now, t, result)
            return
        self.refusals = 0
        for side, axes in by_hand.items():
            if any(a in axes for a in ex.POSITION_AXES):
                self.last_targets[side] = self.body.engaged[side].copy()
        named = {f"{'left' if s == 'l' else 'right'}_{a}": v for s, axes in by_hand.items() for a, v in axes.items()}
        self._result(t, f"move_eef({json.dumps(named)})", result + f" [solved in {solved:.1f} s]")
        state = "gripping" if any("gripper" in axes for axes in by_hand.values()) else "moving"
        self._play(now, frames, events, state)

    def _refuse(self, now: float, t: float, message: str) -> None:
        self._result(t, "move_eef", message)
        self.refusals += 1
        if self.refusals >= MAX_REFUSALS:
            self.gave_up = True
        self.next_ask = now

    def _result(self, t: float, action: str, result: str) -> None:
        entry = dict(t=round(t, 1), action=action, result=result)
        self.history.append(entry)
        self._emit("scripted_human_result", action=action, result=result[:200])

    def _move(self, by_hand: dict, objects: dict):
        """LiveHuman.move: (joint frames, grasp events, result text) or (None, None, refusal text)."""
        if self.natural is not None:
            return self.natural.move(by_hand, objects)
        body = self.body
        saved = body.save()
        frames = []
        starts = {s: body.pinch(s) for s in ("l", "r")}
        goals = {}
        for side, axes in by_hand.items():
            position = {k: v for k, v in axes.items() if k in ex.POSITION_AXES}
            if position:
                goal = starts[side].copy()
                for k, axis in enumerate(ex.POSITION_AXES):
                    if axis in position:
                        goal[k] = position[axis]
                goals[side] = goal
        arm_frames = 0
        if goals:
            distance = max(float(np.linalg.norm(goals[s] - starts[s])) for s in goals)
            n = max(2, int(math.ceil(reach_duration(distance) * self.slowdown / IK_DT)))
            paths = {s: hand_path(starts[s], goals[s], n + 1, body.table)[1:] for s in goals}
            for k in range(n):
                body.solve({s: paths[s][k] for s in goals})
                frames.append(body.joints())
            for _ in range(he.SETTLE_STEPS):
                if max(position_error(body.pinch(s), goals[s], by_hand[s]) for s in goals) < 0.005:
                    break
                body.solve(goals)
                frames.append(body.joints())
            misses = {s: position_error(body.pinch(s), goals[s], by_hand[s]) for s in goals}
            far = [
                s
                for s, miss in misses.items()
                if miss > (CLEARANCE_TOLERANCE_M if "clearance" in by_hand[s] else he.UNREACHABLE_M)
            ]
            lean = body.lean_deg()
            if far or lean > he.MAX_LEAN_DEG:
                body.restore(saved)
                side = far[0] if far else max(goals, key=lambda s: misses[s])
                hand = "left" if side == "l" else "right"
                why = (
                    f"the body ends {misses[side] * 100:.1f} cm from the target"
                    if far
                    else f"it needs the trunk bent {lean:.0f} deg, more than a person leans over a table"
                )
                return (
                    None,
                    None,
                    f"{hand} hand pose unreachable ({why}). The person did not move; choose another pose.",
                )
            for side in goals:
                body.engaged[side] = goals[side]
            arm_frames = len(frames)
        events, notes, grip_frames = [], [], 0
        grips = {side: float(axes["gripper"]) for side, axes in by_hand.items() if "gripper" in axes}
        if grips:
            targets = {}
            for side, value in grips.items():
                closing = value < 0.5
                if closing and body.held[side] is None:
                    label = self._nearest(side, objects)
                    if label is None:
                        targets[side] = 1.0
                        notes.append(f"the {'left' if side == 'l' else 'right'} hand closed on nothing")
                    else:
                        axis_world = self.frame.world_rotation(body.hand_rotation(side))[:, 1]
                        width = geom_extent_along(self.model, self.data, self.item_geoms[label], axis_world) or 0.05
                        targets[side] = body.ik.hands[side].closure_for(width)
                        body.held[side] = label
                elif not closing and body.held[side] is not None:
                    events.append((len(frames), "release", side, body.held[side]))
                    body.held[side] = None
                    targets[side] = 0.0
                else:
                    targets[side] = body.closure[side] if closing else 0.0
                body.gripper[side] = value
            n = int(round(he.GRIP_SECONDS * self.slowdown / IK_DT))
            start = dict(body.closure)
            for k in range(1, n + 1):
                for side, target in targets.items():
                    body.closure[side] = start[side] + (target - start[side]) * k / n
                body.solve({s: body.engaged[s] for s in targets if body.engaged[s] is not None})
                frames.append(body.joints())
            grip_frames = n
            for side in targets:
                label = body.held[side]
                if label is not None and label not in self.attached and not any(e[3] == label for e in events):
                    events.append((len(frames) - 1, "attach", side, label))
        if not frames:
            frames.append(body.joints())
        steps = int(math.ceil((arm_frames + grip_frames) * IK_DT * ex.CONTROL_HZ)) or 1
        text = ex.accepted_text(steps, grip_frames, bool(goals)) + (" " + "; ".join(notes) + "." if notes else "")
        return frames, events, text

    def withdraw_targets(self, sides=("l", "r"), *, measured=False) -> dict:
        """Nearest preferred points in the empty-hand clearance region, in H.

        Engagement is a solver constraint, not evidence of physical clearance:
        a blocked reach clears it while leaving the hand where it stopped.

        ``withdraw_low`` (opt-in, CleanupSkills): the hand comes back beside the hip at the clearance height over the
        worktop, as the pre-merge retreat left it (natural_human's withdraw point). Kept at the height it let go at (a
        bottle into a bin, cutlery into the cup: 1.16-1.27 m) and at its own x, the boundary point is 5 cm in front
        of the pelvis at chest height, or 0.6 m out beside it: the arm folded against the chest or stretched sideways,
        more joint travel than the reach time allows under the joint speed cap (the solver ended 28-32 cm short, the
        trunk swinging between its seeds; merged_s4_solo 22.8 s, 28.2 s; fix1_solo 10.8 s), and the next reach from
        the folded start failed outright (the spoon, 59-64 cm, diag_stuck). An engaged hand, or one not clear of the
        workspace, goes there unless it is within 6 cm of it and clear; the point is beyond the clearance boundary by
        the reach-error budget, so the ``measured`` completion check (the clearance region alone) holds on arrival."""
        body = self.body
        goals = {}
        top, edge = body.table
        low = getattr(self, "withdraw_low", False) and not measured
        tol = CLEARANCE_TOLERANCE_M
        if measured and getattr(self, "withdraw_low", False):
            tol = he.UNREACHABLE_M
        elif measured:
            tol = getattr(self, "measured_clearance_tolerance_m", CLEARANCE_TOLERANCE_M)
        for side in sides:
            if body.held[side] is not None:
                continue
            point = self.frame.point(self.measured_pinch(side)) if measured else body.pinch(side).copy()
            clear = point[2] < top - EDGE_CLEARANCE or point[1] >= edge + EDGE_CLEARANCE - tol
            if self.solid_withdraw and point[2] < top and point[1] < edge + LOW_HAND_BEHIND_M - tol:
                behind = LOW_HAND_BEHIND_M if point[2] < top - EDGE_CLEARANCE else EDGE_CLEARANCE
                point[1] = edge + behind + he.UNREACHABLE_M
                goals[side] = dict(zip(("x", "y", "z"), map(float, point)))
                goals[side]["clearance"] = (float(point[1]), float(point[2]) - 1.0)
                continue
            if low and (body.engaged[side] is not None or not clear):
                beside = body.T[:3, 3] + body.T[:3, 1] * (WITHDRAW_LOW_X if side == "l" else -WITHDRAW_LOW_X)
                y = max(float(point[1]), edge + EDGE_CLEARANCE + he.UNREACHABLE_M)
                there = np.array([beside[0], y, top + EDGE_CLEARANCE])
                if not (clear and np.linalg.norm(point - there) <= 0.06):
                    goals[side] = dict(zip(("x", "y", "z"), map(float, there)))
                    continue
            if clear:
                body.engaged[side] = None
                continue
            boundary = edge + EDGE_CLEARANCE + he.UNREACHABLE_M
            floor = top + EDGE_CLEARANCE + he.UNREACHABLE_M
            point[1] = boundary
            point[2] = max(point[2], floor)
            goals[side] = dict(zip(("x", "y", "z"), map(float, point)))
            goals[side]["clearance"] = (boundary, floor)
        return goals

    def _withdraw_shortfall(self) -> dict:
        """Where each uncleared empty hand measured, against the table top and edge (for withdraw_blocked)."""
        table = getattr(getattr(self, "body", None), "table", None)
        if table is None:
            return {}
        top, edge = table
        out = {}
        for side in self.withdraw_targets(measured=True):
            p = self.frame.point(self.measured_pinch(side))
            out[side] = dict(z_below_top_m=round(float(top - p[2]), 4), y_behind_edge_m=round(float(p[1] - edge), 4))
        return dict(measured=out, phase=getattr(self, "phase_name", None))

    def _retract_frames(self) -> list | None:
        """Clear the workspace with continuous wrists and ordinary stance recovery."""
        body = self.body
        goals = self.withdraw_targets()
        for side in ("l", "r"):
            if body.held[side] is None:
                body.engaged[side] = None
        if not goals:
            return []
        hold = getattr(self, "hold_stance", False)
        stance_goal = getattr(self, "stance_goal", None)
        self.hold_stance, self.stance_goal = bool(getattr(self, "withdraw_low", False)), None
        natural = self.natural
        rotations = getattr(natural, "withdraw_rotations", None)
        wrists = deepcopy(getattr(self, "wrist_rotation", None))
        if natural is not None:
            natural.withdraw_rotations = {s: body.hand_rotation(s).copy() for s in goals}
            from cooke.kitchen.props import geom_points

            torso = self.model.body("torso_waist_roll").id
            torso_geoms = np.flatnonzero(
                (self.model.geom_bodyid == torso)
                & ((self.model.geom_contype != 0) | (self.model.geom_conaffinity != 0))
            )
            lateral = body.T[:3, 1]
            if len(torso_geoms) and abs(lateral[0]) > 0.5:
                torso_points = (
                    geom_points(self.model, self.data, torso_geoms) - self.frame.base
                ) @ self.frame.R.T + self.frame.offset
                torso_span = torso_points @ lateral
                margin = getattr(getattr(self, "shared_space_guard", None), "margin", 0.015) + he.UNREACHABLE_M
                for side, goal in goals.items():
                    pinch = body.pinch(side)
                    hand = (
                        geom_points(self.model, self.data, self.hand_geoms[side]) - self.frame.base
                    ) @ self.frame.R.T + self.frame.offset
                    radius = float(np.max(np.abs((hand - pinch) @ lateral)))
                    bound = torso_span.max() + radius + margin if side == "l" else torso_span.min() - radius - margin
                    point = np.array([goal[k] for k in ("x", "y", "z")])
                    deficit = bound - float(point @ lateral)
                    if (side == "l" and deficit > 0) or (side == "r" and deficit < 0):
                        point[0] += deficit / lateral[0]
                        goal["x"] = float(point[0])
                        goal["via"] = [float(point[0]), float(pinch[1]), float(max(pinch[2], point[2]))]
            if wrists is not None:
                for side in goals:
                    natural.withdraw_rotations.pop(side, None)
                    natural.classify(side, None)
                    body.closure[side] = 0.0
        for side in ("l", "r"):
            if side not in goals:
                goals[side] = dict(zip(("x", "y", "z"), map(float, body.pinch(side))))
                if natural is not None:
                    natural.withdraw_rotations[side] = body.hand_rotation(side).copy()
                if body.held[side] is not None and wrists is not None:
                    self.wrist_rotation[side] = body.hand_rotation(side).copy()
        try:
            frames, _, result = self._move(goals, self.objects_h())
        finally:
            self.hold_stance, self.stance_goal = hold, stance_goal
            if wrists is not None:
                self.wrist_rotation = wrists
            if natural is not None:
                if rotations is None:
                    natural.__dict__.pop("withdraw_rotations", None)
                else:
                    natural.withdraw_rotations = rotations
        if frames is None:
            self._emit("withdraw_blocked", reason=result)
            return None
        for side in goals:
            if body.held[side] is None:
                body.engaged[side] = None
        self._emit("withdraw_planned", targets=goals, frames=len(frames))
        return frames

    def _nearest(self, side: str, objects: dict) -> str | None:
        point = self.body.pinch(side)
        best = None
        for label in self.items:
            if label in self.released or label in self.attached:
                continue
            d = float(np.linalg.norm(np.asarray(objects[label], float) - point))
            if d < he.GRAB_RADIUS_M and (best is None or d < best[0]):
                best = (d, label)
        return None if best is None else best[1]

    def frame_interval(self, state: str, events=()) -> float:
        """Retiming keeps every solved waypoint; grip events retain their timing. ``loaded_motion_rate`` (opt-in,
        CleanupSkills: 1.0): the rate while a hand holds something (the clean-up's bottles stood up and set on a tray
        spot, its broom strokes); at motion_rate the stood-up ketchup still leaned 30-46 deg as it went down and was
        let go off the tray (in a solo run)."""
        moving = self.natural is not None and state in ("moving", "returning") and not events
        if not moving:
            return IK_DT
        loaded = getattr(self, "loaded_motion_rate", None)
        return IK_DT / (loaded if loaded is not None and self.attached else self.motion_rate)

    def _play(self, now: float, frames: list | None, events: list, state: str) -> None:
        if frames is None:
            self.failed = "empty-hand withdrawal could not be planned"
            ScriptedPickPlaceHuman.block(self, self.failed, now)
            return
        self.play_dt = self.frame_interval(state, events)
        self.frames, self.events = list(frames), sorted(events)
        self.play_t0, self.k_frame, self.state = now, 0, state
        if not self.frames and state == "returning":
            self.state = "done"
        self.from_target = self.target.copy()
        if self.natural is not None:
            self.natural.on_play(len(self.frames))
        if state == "moving":
            for side in ("l", "r"):
                if self.body.held[side] is None and self.body.engaged[side] is not None:
                    label = self._nearest(side, self.objects_h())
                    if label is None:
                        allowed = getattr(self, "allowed", None)
                        if allowed is None:
                            allowed = self.items
                        objects = self.objects_h()
                        label = next(
                            (
                                n
                                for n in allowed
                                if n in objects
                                and n not in self.released
                                and n not in self.attached
                                and np.linalg.norm(objects[n][:2] - self.body.engaged[side][:2]) < 0.03
                            ),
                            None,
                        )
                    if label is not None:
                        self._disable_contacts(side, label)

    def _advance(self, now: float) -> None:
        u = (now - self.play_t0) / self.play_dt
        if self.natural is not None:
            self.natural.advance(u)
        while self.events and self.events[0][0] + (1 if self.events[0][1] == "attach" else 0) <= u + 1e-9:
            _, kind, side, label = self.events.pop(0)
            try:
                if kind == "attach":
                    self._attach(side, label)
                else:
                    self.validate_release(label)
                    self._detach(label)
            except InteractionBlocked as exc:
                self.block(str(exc), now)
                return
            if kind != "attach":
                self.released.append(label)
                self.last_release_t = now - self.t0
                self.pending_restore[(side, label)] = float(self.data.time) + RETREAT_TIMEOUT_S
        if u >= len(self.frames):
            self.target = self.frames[-1].copy()
            self.k_frame = len(self.frames)
            if self.state == "returning" and not getattr(self, "standing_clear", False) and self.withdraw_targets(
                    measured=True):
                if (u - len(self.frames)) * self.play_dt < he.SETTLE_STEPS * IK_DT:
                    return
                self.failed = "empty-hand withdrawal did not clear the workspace"
                self._emit("withdraw_blocked", reason=self.failed, **self._withdraw_shortfall())
                ScriptedPickPlaceHuman.block(self, self.failed, now)
                return
            self.frames, self.events = [], []
            self.state = "done" if self.state == "returning" else "idle"
            self.next_ask = now
            return
        u = max(u, 0.0)
        k = int(math.floor(u))
        a = self.from_target if k == 0 else self.frames[k - 1]
        b = self.frames[k]
        s = u - k
        self.target = (1 - s) * a + s * b
        self.k_frame = k

    def _hand_pose(self, side: str):
        b = self.hand_body[side]
        return self.data.xpos[b].copy(), self.data.xmat[b].reshape(3, 3).copy()

    def measured_pinch(self, side: str) -> np.ndarray:
        """Current wrist pose plus the active grasp offset, in world metres."""
        offset = (
            self.body.grasp_offset(side)
            if self.body.grasp_offset
            else self.body.ik.hands[side].at(self.body.closure[side])[0]
        )
        p, rotation = self._hand_pose(side)
        return p + rotation @ offset

    def validate_attach(self, side: str, label: str) -> None:
        target = self.frame.world_point(self.objects_h()[label])
        gap = float(np.linalg.norm(self.measured_pinch(side) - target))
        if not np.isfinite(gap) or gap > he.GRAB_RADIUS_M:
            raise InteractionBlocked(f"grasp rejected: actual hand is {gap * 100:.1f} cm from {label}")
        self.validate_attachment_access(side, label)

    def validate_attachment_access(self, side: str, label: str) -> None:
        """Shared ownership/interaction rules, independent of grasp geometry."""
        existing = self.attached.get(label)
        if existing is not None and existing[0] != side:
            raise InteractionBlocked(f"grasp rejected: {label} is already held by the other hand")
        guard = getattr(self, "interaction_guard", None)
        reason = guard(side, label) if guard is not None else None
        if reason:
            raise InteractionBlocked(str(reason))

    def validate_release(self, label: str) -> None:
        check = self.release_checks.get(label)
        reason = check() if check is not None else None
        if reason:
            raise InteractionBlocked(str(reason))

    def _attach(self, side: str, label: str, *, manage_contacts: bool = True) -> None:
        self.validate_attach(side, label)
        self._bind_attachment(side, label, manage_contacts=manage_contacts)

    def _bind_attachment(self, side: str, label: str, *, manage_contacts: bool = True) -> None:
        """Bind a validated primary grasp, or its already defined carried group."""
        p, R = self._hand_pose(side)
        b = self.body_id[label]
        rel_p = R.T @ (self.data.xpos[b] - p)
        rel_R = R.T @ self.data.xmat[b].reshape(3, 3)
        self.attached[label] = (side, rel_p, rel_R)
        if manage_contacts:
            self._disable_contacts(side, label)
            self.pending_restore.pop((side, label), None)
        self._emit("scripted_human_attach", hand=side, item=label)

    def _detach(self, label: str) -> None:
        held = self.attached.pop(label, None)
        if held is None:
            return
        adr, dof = self.free[label]
        self.data.qvel[dof : dof + 6] = 0.0
        self._emit("scripted_human_release", hand=held[0], item=label)

    def _carry(self) -> None:
        for label, (side, rel_p, rel_R) in self.attached.items():
            p, R = self._hand_pose(side)
            adr, dof = self.free[label]
            self.data.qpos[adr : adr + 3] = p + R @ rel_p
            self.data.qpos[adr + 3 : adr + 7] = _quat_wxyz(R @ rel_R)
            self.data.qvel[dof : dof + 6] = 0.0

    def _mark(self, geoms, bits) -> None:
        for g in np.asarray(geoms, int).tolist():
            if g not in self.saved_bits:
                self.saved_bits[g] = (int(self.model.geom_contype[g]), int(self.model.geom_conaffinity[g]))
            if self.saved_bits[g] == (1, 1):
                self.model.geom_contype[g], self.model.geom_conaffinity[g] = bits
            else:
                self.model.geom_conaffinity[g] = 0

    def _unmark(self, geoms) -> None:
        for g in np.asarray(geoms, int).tolist():
            if g in self.saved_bits:
                self.model.geom_contype[g], self.model.geom_conaffinity[g] = self.saved_bits.pop(g)

    def _disable_contacts(self, side: str, label: str) -> None:
        if (side, label) in self.contacts_off:
            return
        self.contacts_off.add((side, label))
        self._mark(self.hand_geoms[side], HAND_BITS)
        self._mark(self.item_geoms[label], ITEM_BITS)

    def _enable_contacts(self, side: str, label: str) -> None:
        self.contacts_off.discard((side, label))
        self.pending_restore.pop((side, label), None)
        if not any(s == side for s, _ in self.contacts_off):
            self._unmark(self.hand_geoms[side])
        if not any(n == label for _, n in self.contacts_off):
            self._unmark(self.item_geoms[label])

    def _clearance(self, side: str, label: str) -> float:
        h, p = self.hand_geoms[side], self.item_geoms[label]
        if not len(h) or not len(p):
            return np.inf
        gap = np.linalg.norm(self.data.geom_xpos[h][:, None, :] - self.data.geom_xpos[p][None, :, :], axis=2)
        gap -= self.model.geom_rbound[h][:, None] + self.model.geom_rbound[p][None, :]
        return float(gap.min())

    def _restore_contacts(self, now: float) -> None:
        for (side, label), deadline in list(self.pending_restore.items()):
            if label in self.attached:
                continue
            if self._contacts_can_resume(side, label, now, deadline):
                self._enable_contacts(side, label)
        for side, label in list(self.contacts_off):
            if label not in self.attached and (side, label) not in self.pending_restore:
                if self.body is not None and self.body.held[side] != label and self.state == "moving":
                    engaged = self.body.engaged[side]
                    target = self.objects_h()[label]
                    if engaged is None or np.linalg.norm(engaged[:2] - target[:2]) > 0.05:
                        self.pending_restore[(side, label)] = now + RETREAT_TIMEOUT_S

    def _contacts_can_resume(self, side: str, label: str, now: float, deadline: float) -> bool:
        """Restore after retreat, or after the grace period only if shapes are separated."""
        if self._clearance(side, label) >= RETREAT_M:
            return True
        if now < deadline:
            return False
        from cooke.evaluation.native_distance import closest_native_geom_gap

        return (
            closest_native_geom_gap(
                self.model, self.data, self.hand_geoms[side], self.item_geoms[label], distmax=RETREAT_M
            )
            >= 0
        )

    def _emit(self, kind: str, **fields) -> None:
        self.log.append(dict(kind=kind, time=float(self.data.time), **fields))

    def human_finished(self, settle_s: float = 1.0) -> bool:
        """No item held and the last release ``settle_s`` ago (human_partner.HumanPartner.finished: 250 physics steps
        of 4 ms after the last release)."""
        if self.attached or self.t0 is None:
            return False
        if self.last_release_t is None:
            return True
        return float(self.data.time) - self.t0 >= self.last_release_t + settle_s

    def holder(self, item: str) -> str | None:
        return "human" if item in self.attached else None

    def summary(self, success=None) -> dict:
        out = dict(
            task="scripted pick and place",
            mode="eef_abs",
            body="human",
            provider=dict(provider="scripted", model="scripted", effort="none"),
            goal=self.goal,
            decisions=len(self.decisions),
            llm_calls=len(self.decisions),
            gave_up=self.gave_up,
            stopped_by_harness=None,
            errors=0,
            latency_s=dict(mean=0.0, max=0.0),
            tokens=dict(input=0, cached_input=0, cache_write=0, output=0, reasoning=0),
            items=list(self.items),
            container=self.container,
            released=list(self.released),
            slowdown=self.slowdown,
            solve_s=round(self.solve_s, 2),
            deviations=[*he.HUMAN_DEVIATIONS, *DEVIATIONS],
            results=self.history,
            success=success,
        )
        if self.natural is not None:
            out["human_style"] = self.natural.report()
        return out

    def agent_entry(self) -> dict:
        """agent_usage entry (utils/agent_usage.py): a scripted agent, its decisions, no cost."""
        from cooke.utils.agent_usage import agent_entry

        rows = [dict(latency_s=0.0, meta={}) for _ in self.decisions]
        return agent_entry(self.summary(), rows)

    def write_logs(self, folder: Path, success=None) -> Path:
        """RoboDojo's ``model_policy/layout_<n>/human/`` files: trace.jsonl (decision and result rows, t from the
        start), summary.json, instructions.txt, tool_schema.json (the interface the stand-in answers)."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        results = list(self.history)
        for d in self.decisions:
            rows.append(d)
            while results and results[0]["t"] <= round(d["t_issue"], 1) + 1e-9:
                rows.append(dict(kind="result", **results.pop(0)))
        rows += [dict(kind="result", **r) for r in results]
        with (folder / "trace.jsonl").open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, default=float) + "\n")
        (folder / "summary.json").write_text(json.dumps(self.summary(success), indent=1, default=float))
        table_z = self.table[0] if getattr(self, "table", None) else RD_TABLE_TOP
        limits = he.human_bounds((0.0, STAND_Y), table_z)
        (folder / "instructions.txt").write_text(he.human_system_message(he.human_notes(table_z, (0.0, STAND_Y))))
        (folder / "tool_schema.json").write_text(json.dumps(he.act_schema(limits), indent=1))
        return folder

    def metadata(self) -> dict:
        return dict(
            items=list(self.items),
            container=self.container,
            slowdown=self.slowdown,
            first_look_s=FIRST_LOOK,
            ik_dt=IK_DT,
            grip_s=he.GRIP_SECONDS * self.slowdown,
            source="robodojo human_eef.standin_targets + LiveHuman (ported), human_planner, human_retarget.Gr1Ik",
            deviations=DEVIATIONS,
        )


def task_spec(config: dict) -> dict:
    """The scenario's ``task:`` section (a scene-only file): {kind, items, container, human_items, robot_goal,
    human_goal}; empty without one."""
    return dict(config.get("task") or {})


def human_items(config: dict, model, data, reach_m: float = DEFAULT_REACH_M) -> tuple[list[str], str]:
    """(the human's items, the container) of a scene-only scenario: ``task.human_items`` / ``task.container`` when the
    file gives them, else the free objects within ``reach_m`` of the GR1's stance (nearest first) and the object whose
    name or asset says basket."""
    task = task_spec(config)
    objects = config.get("objects") or {}
    container = task.get("container") or next(
        (n for n, s in objects.items() if "basket" in n or "basket" in str((s or {}).get("asset", ""))), None
    )
    if container is None:
        raise ValueError("--gr1-control scripted needs a container: task.container or an object named basket")
    if task.get("human_items"):
        return [str(n) for n in task["human_items"]], str(container)
    base = np.array([float(data.qpos[model.joint(n).qposadr[0]]) for n in BASE_JOINTS[:2]])
    near = []
    for name in objects:
        if name == container or mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{PREFIX}{name}_free") < 0:
            continue
        d = float(np.linalg.norm(data.xpos[model.body(PREFIX + name).id][:2] - base))
        if d <= reach_m:
            near.append((d, name))
    if not near:
        raise ValueError(f"--gr1-control scripted: no free object within {reach_m} m of the GR1 (task.human_items)")
    return [name for _, name in sorted(near)], str(container)


def build_scripted_human(controller, config: dict, slowdown: float = 1.0) -> ScriptedPickPlaceHuman:
    """--gr1-control scripted: the plug-in for ``controller.gr1_autopilot`` (teleop_gr1_mujoco.py)."""
    model, data = controller.mj_model, controller.mj_data
    mujoco.mj_forward(model, data)
    items, container = human_items(config, model, data)
    objects = config.get("objects") or {}
    driver = ScriptedPickPlaceHuman(
        model,
        data,
        items,
        container,
        offsets=object_offsets({n: objects.get(n) for n in [*items, container]}),
        slowdown=slowdown,
        goal=task_spec(config).get("human_goal") or he.HUMAN_GOAL,
        controller=controller,
    )
    driver.specs = {n: objects.get(n) or {} for n in [*items, container]}
    from cooke.human.natural_human import apply_style

    return apply_style(driver, config)


__all__ = ["ScriptedPickPlaceHuman", "HumanFrame", "build_scripted_human", "human_eye_pose", "human_items"]
