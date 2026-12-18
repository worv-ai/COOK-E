"""Opt-in natural motion for the scripted GR1 human (``human_style: natural``).

The scripted human (human/scripted_human.py, RoboDojo's stand-in body) by default keeps its feet still, takes
every item with the right hand and holds every item with RoboDojo's top pinch, whose frame turns the palm outward
with the thumb behind the fingers (a fully pronated, awkward hand). With ``human_style: natural`` this module changes
three things, each the way a person standing at a counter does it:

1. **Small stance steps.** Before a reach whose target is far to one side of the working shoulder or beyond a
   comfortable reach, the GR1 base takes a short minimum-jerk step (a few cm up to ``MAX_STEP`` m, turning a few
   degrees toward the target), with real footsteps (RoboDojo's gait: the feet step after the pelvis, lifted swings,
   planted in between), only when a reach cannot be completed from the current stance. The step never brings the
   body into fixtures (actual torso/leg geometry checked in H) and keeps base
   speed under ``MAX_SPEED``. A feasible reach keeps its current stance; failed reaches try checked standing poses.
2. **Natural hand orientation per grasp.** Small items (fruit, a yogurt cup): a top pinch with the palm down, fingers
   forward and down, thumb on the inner side (toward the body midline), the forearm turned a little toward thumb-up.
   Flat items (coasters, plates): the same, fingers steeper. Upright items taller than they are wide (cans, cups,
   bottles): a side power grasp (HandShapes ``power``) with the palm toward the item from the person's side, thumb up,
   fingers wrapped round it; approached from the side (a hover point beside the item, not above it) and carried
   upright. Never thumb-down.
3. **Arm choice like a person.** The hand on the item's side of the body (the nearer shoulder, no crossing of the
   midline); an item near the midline goes to the hand on the container's side; arms switch freely between items and
   the hand not working is released to hang relaxed (RoboDojo's free-arm relaxation).

Switch: scenario ``task: {human_style: natural}`` (also read from ``probe:``), or the environment variable
``SCRIPTED_HUMAN_STYLE=natural`` (``scene_episode.py --human-style natural`` sets it). Default ``default``: the
scripted human is unchanged (every hook in scripted_human.py is a no-op while ``driver.natural`` is None).
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import functools
import math
import os
import re

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from cooke.robot import eef_interface as ex
from cooke.human import human_eef as he
from cooke.human.human_planner import hand_path, reach_duration
from cooke.human.human_retarget import _frame, base_transform

STYLES = ("default", "natural")
ENV_STYLE = "SCRIPTED_HUMAN_STYLE"


SHOULDER_X = 0.127
LATERAL_OK = 0.10
MEDIAL_OK = 0.18
LATERAL_KEEP = 0.04
COMFORT_REACH = 0.47
MAX_STEP = 0.20
HOME_RADIUS = 0.25
STANCE_MARGIN = 0.005
REACH_SKIN_OVERLAP_M = 0.012
TOUCHING_M = 0.001
MAX_TURN = math.radians(10.0)
TURN_GAIN = 0.35
MIN_CHANGE = 0.03
MIN_TURN = 0.10
MAX_SPEED = 0.85
MIN_STEP_S = 0.32
SWING_LIFT_GAIN = 2.5
SWAY_M = 0.012
SWAY_PERIOD_S = 6.0
SWAY_FADE_IN_S, SWAY_FADE_OUT_S = 1.5, 0.4
TOP_TILT_DEG = 45.0
TILT_RANGE = (25.0, 70.0)
FLAT_EXTRA_DEG = 5.0
SHOULDER_Z = 0.364
THUMB_UP_ROLL_DEG = 5.0
SIDE_PALM_DEG = 45.0
SIDE_DROP_NEAR = 0.04
LOOSE_M = 0.04
SIDE_REACH = 0.58
RISE_TOWARD = 0.5
RISE_BEHIND = 0.07
SOLID_RISE_BEHIND = 0.15
SIDE_ABOVE = 0.18
SIDE_HOVER = 0.09
FLAT_H = 0.03
SIDE_MIN_H = 0.075
SIDE_ASPECT = 1.15
SIDE_WIDTH = (0.03, 0.095)
UPRIGHT_WORDS = ("can", "cup", "bottle", "mug", "glass", "jar")
MIDLINE = 0.06
POSTURE_CAPS = True
POSTURE_PULL = False
WRIST_CAPS = True
CAP_DEG = {
    "wrist_pitch": (-35.0, 35.0),
    "wrist_roll": (-20.0, 20.0),
    "shoulder_roll": (-60.0, 0.0),
    "shoulder_pitch": (-130.0, 30.0),
}
REACH_NEUTRAL_DEG = {"shoulder_pitch": -45.0, "shoulder_roll": -15.0, "shoulder_yaw": 0.0, "elbow_pitch": -45.0,
                     "wrist_roll": 0.0, "wrist_pitch": 0.0}  # fmt: skip
REACH_POSTURE = (0.10, 0.15, 0.25, 0.03, 0.12, 0.10, 0.03, 0.003, 0.05, 0.05)


def style_of(config: dict | None) -> str:
    """The scenario's human style: ``SCRIPTED_HUMAN_STYLE`` if set, else ``task.human_style`` / ``probe.human_style``,
    else ``default``."""
    style = os.environ.get(ENV_STYLE, "").strip()
    if not style:
        config = config or {}
        for key in ("task", "probe"):
            value = (config.get(key) or {}).get("human_style")
            if value:
                style = str(value)
                break
    style = style or "default"
    if style not in STYLES:
        raise ValueError(f"human_style must be one of {STYLES}, not {style!r}")
    return style


def apply_style(driver, config: dict | None):
    """Set ``driver.style`` from the scenario (the natural motion is built when the driver starts)."""
    driver.style = style_of(config)
    return driver


def left_of(direction) -> np.ndarray:
    """The horizontal unit vector to the left of a horizontal direction (z up)."""
    d = np.array([float(direction[0]), float(direction[1]), 0.0])
    d /= max(np.linalg.norm(d), 1e-9)
    return np.array([-d[1], d[0], 0.0])


def choose_side(item_lateral: float, container_lateral: float | None = None, previous: str | None = None) -> str:
    """'l' or 'r': the hand on the item's side of the body (lateral > 0 is the person's left); near the midline the
    container's side, else the previous hand, else the right."""
    if item_lateral > MIDLINE:
        return "l"
    if item_lateral < -MIDLINE:
        return "r"
    if container_lateral is not None and abs(container_lateral) > 0.02:
        return "l" if container_lateral > 0 else "r"
    return previous or "r"


def grasp_kind(extents, name: str = "") -> str:
    """'flat', 'side' or 'top' from an item's (x, y, z) extents (z up) and its name / asset (an upright can, cup,
    bottle, mug or glass at least 6 cm tall is taken from the side even when squat)."""
    ex_, ey, ez = (float(v) for v in extents)
    narrow = min(ex_, ey)
    if ez < FLAT_H:
        return "flat"
    upright = any(word in UPRIGHT_WORDS for word in re.split(r"[^a-z]+", str(name).lower()))
    if upright and ez >= 0.06 and SIDE_WIDTH[0] <= narrow <= SIDE_WIDTH[1]:
        return "side"
    if ez >= SIDE_MIN_H and ez >= SIDE_ASPECT * narrow and SIDE_WIDTH[0] <= narrow <= SIDE_WIDTH[1]:
        return "side"
    return "top"


def finger_tilt_deg(horizontal: float, below: float) -> float:
    """Finger tilt below horizontal for an item ``horizontal`` m out and ``below`` m under the shoulder."""
    return float(np.clip(math.degrees(math.atan2(below, max(horizontal, 1e-6))), *TILT_RANGE))


def top_frame(side: str, reach_dir, tilt_deg: float = TOP_TILT_DEG, roll_deg: float = THUMB_UP_ROLL_DEG):
    """Wrist rotation (H) of a palm-down pinch: fingers (hand -z) along ``reach_dir`` tilted down, palm (hand -x) down
    turned ``roll_deg`` toward the midline, so the thumb (hand +y right / -y left) is on the inner side, a bit up."""
    d = np.array([float(reach_dir[0]), float(reach_dir[1]), 0.0])
    d /= max(np.linalg.norm(d), 1e-9)
    t, a = math.radians(tilt_deg), math.radians(roll_deg)
    fingers = math.cos(t) * d + math.sin(t) * np.array([0.0, 0.0, -1.0])
    medial = left_of(d) * (1.0 if side == "r" else -1.0)
    palm = math.cos(a) * np.array([0.0, 0.0, -1.0]) + math.sin(a) * medial
    palm -= np.dot(palm, fingers) * fingers
    palm /= np.linalg.norm(palm)
    hz, hx = -fingers, -palm
    return np.column_stack([hx, np.cross(hz, hx), hz])


def side_palm(side: str, reach_dir, palm_deg: float = SIDE_PALM_DEG) -> np.ndarray:
    """Side grasp palm normal (H, horizontal): from the reach direction turned ``palm_deg`` toward the midline."""
    d = np.array([float(reach_dir[0]), float(reach_dir[1]), 0.0])
    d /= max(np.linalg.norm(d), 1e-9)
    medial = left_of(d) * (1.0 if side == "r" else -1.0)
    a = math.radians(palm_deg)
    return math.cos(a) * d + math.sin(a) * medial


def side_frame(side: str, reach_dir, handle_axis_hand, palm_deg: float = SIDE_PALM_DEG) -> np.ndarray:
    """Wrist rotation (H) of a side power grasp of an upright item: the hand's handle axis (index -> little finger)
    straight down (so the thumb is up) and the palm (hand -x) facing ``side_palm``."""
    return (
        _frame(np.array([0.0, 0.0, -1.0]), side_palm(side, reach_dir, palm_deg))
        @ _frame(np.asarray(handle_axis_hand, float), np.array([-1.0, 0.0, 0.0])).T
    )


def plan_stance(target, side: str, home, current, ok=None, *, forward_room=0.0) -> np.ndarray | None:
    """The stance (pelvis x, y, yaw in H) for a reach of ``side`` to ``target`` (H), or None to stay.

    ``home`` / ``current``: (x, y, yaw) stances; H's forward is the home stance's +x axis of the pelvis (yaw), the
    worktop edge is at ``edge_y`` in H (the person stands at larger y). ``ok(stance) -> bool`` rejects a stance that
    would hit a fixture (the step is halved until it fits). The step sideways brings the working shoulder within
    LATERAL_KEEP of the target when it is more than LATERAL_OK beside it; forward only as far as the worktop allows,
    when the target is beyond COMFORT_REACH; the stance turns a little toward the target."""
    home, current = np.asarray(home, float), np.asarray(current, float)
    fwd = np.array([math.cos(home[2]), math.sin(home[2])])
    left = np.array([-fwd[1], fwd[0]])
    rel = np.asarray(target[:2], float) - home[:2]
    ahead, lateral = float(rel @ fwd), float(rel @ left)
    cur = current[:2] - home[:2]
    cur_ahead, cur_lat = float(cur @ fwd), float(cur @ left)
    shoulder = SHOULDER_X if side == "l" else -SHOULDER_X
    dx = lateral - (cur_lat + shoulder)
    new_lat = cur_lat
    outward = 1.0 if side == "l" else -1.0

    def tolerance(offset):
        return LATERAL_OK if offset * outward >= 0 else MEDIAL_OK

    if abs(lateral - shoulder) <= tolerance(lateral - shoulder):
        if abs(cur_lat) > MIN_CHANGE:
            new_lat = 0.0
    elif abs(dx) > tolerance(dx):
        new_lat = cur_lat + dx - math.copysign(LATERAL_KEEP, dx)
    new_lat = float(np.clip(new_lat, -MAX_STEP, MAX_STEP))
    room = max(0.0, float(forward_room))
    reach = math.hypot(ahead, lateral - (new_lat + shoulder))
    new_ahead = float(np.clip(reach - COMFORT_REACH, 0.0, room)) if reach > COMFORT_REACH else 0.0
    if abs(new_ahead - cur_ahead) < MIN_CHANGE and new_ahead > 0:
        new_ahead = cur_ahead
    bearing = math.atan2(lateral - new_lat, max(ahead - new_ahead, 0.05))
    yaw = float(np.clip(TURN_GAIN * bearing, -MAX_TURN, MAX_TURN))
    if abs(new_lat) < 1e-9 and new_ahead == 0.0 and abs(lateral - shoulder) <= LATERAL_OK:
        yaw = 0.0
    for _ in range(4):
        candidates = [(new_ahead, new_lat, yaw), (min(new_ahead, max(cur_ahead, 0.0)), new_lat, yaw)]
        for ahead_c, lat_c, yaw_c in candidates:
            stance = current.copy()
            stance[:3] = [*(home[:2] + ahead_c * fwd + lat_c * left), home[2] + yaw_c]
            if ok is None or ok(stance):
                break
        else:
            new_ahead, new_lat, yaw = new_ahead / 2, cur_lat + (new_lat - cur_lat) / 2, yaw / 2
            continue
        break
    else:
        return None
    if np.linalg.norm(stance[:2] - current[:2]) < MIN_CHANGE and abs(stance[2] - current[2]) < MIN_TURN:
        return None
    return stance


def min_jerk(n: int) -> np.ndarray:
    s = np.linspace(0.0, 1.0, max(int(n), 2))
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def step_frames(distance: float, turn: float, slowdown: float, dt: float, max_speed: float | None = None) -> int:
    """Frames of a stance change: at least MIN_STEP_S, peak speed under MAX_SPEED (or ``max_speed``: a walk along the
    table, cooke_sandwich_skills) and 1 rad/s turning."""
    speed = MAX_SPEED if max_speed is None else max_speed
    t = max(MIN_STEP_S, 1.875 * distance / speed, 1.875 * abs(turn) / 1.0) * slowdown
    return int(math.ceil(t / dt))


def _keeps_margin(method):
    """A NaturalMotion move run inside its margin_kept (a start already inside the fixture margin)."""

    @functools.wraps(method)
    def kept(self, *args, **kwargs):
        with self.margin_kept():
            return method(self, *args, **kwargs)

    return kept


def cap_range(name: str) -> tuple[float, float] | None:
    """The cap (radians) on a GR1 arm joint ``l_*`` / ``r_*``, or None."""
    side, _, joint = name.partition("_")
    if side not in ("l", "r") or joint not in CAP_DEG:
        return None
    lo, hi = (math.radians(v) for v in CAP_DEG[joint])
    if side == "l" and joint == "shoulder_roll":
        lo, hi = -hi, -lo
    return lo, hi


def cap_posture(ik, capped_for=None) -> None:
    """Cap the arm joints of this Gr1Ik instance (its solve bounds) and, while an arm works, pull it toward
    REACH_NEUTRAL_DEG with REACH_POSTURE (the free arm still relaxes toward the hanging rest pose). ``ik.wrist_free``
    (set by a skill while it tilts the held item) lifts the wrist caps for that move: tipping a slice flat with the
    wrist capped needed a 26-56 deg lean."""
    from cooke.human import human_retarget as hr

    if getattr(ik, "posture_capped", False):
        return
    limits, step = ik._limits, ik.step

    def capped_limits(names):
        lo, hi = limits(names)
        for k, name in enumerate(names):
            if name == "torso_waist_pitch" and hasattr(ik, "skill_lean_limit"):
                hi[k] = min(hi[k], math.radians(ik.skill_lean_limit))
            if name == "torso_waist_pitch" and getattr(ik, "back_lean_limit", None) is not None:
                lo[k] = max(lo[k], -math.radians(ik.back_lean_limit))
            waist_cap = (getattr(ik, "waist_caps", None) or {}).get(name)
            if waist_cap is not None:
                lo[k], hi[k] = max(lo[k], -math.radians(waist_cap)), min(hi[k], math.radians(waist_cap))
            cap = cap_range(name)
            if name[:1] not in getattr(ik, "capped_now", "lr"):
                cap = None
            free = getattr(ik, "wrist_free", False) or not WRIST_CAPS
            if cap is not None and free and "wrist" in name:
                cap = None
            if cap is not None:
                lo[k], hi[k] = max(lo[k], cap[0]), min(hi[k], cap[1])
                if lo[k] > hi[k]:
                    lo[k] = hi[k] = 0.5 * (lo[k] + hi[k])
        return lo, hi

    def reach_step(
        side, target_world, R_target_world, offset, closure, also=None, *, required_rotations=(), accuracy=None
    ):
        sides = [side] + ([also[0]] if also is not None else [])
        ik.capped_now = "".join(s for s in sides if capped_for is None or capped_for(s))
        if not POSTURE_PULL:
            return step(
                side,
                target_world,
                R_target_world,
                offset,
                closure,
                also=also,
                required_rotations=required_rotations,
                **({"accuracy": accuracy} if accuracy else {}),
            )
        saved_rest = {}
        for s in sides:
            for joint, deg in REACH_NEUTRAL_DEG.items():
                adr = ik._qadr(f"{s}_{joint}")
                saved_rest[adr] = ik.rest[adr]
                value = math.radians(deg)
                ik.rest[adr] = -value if (s == "l" and joint == "shoulder_roll") else value
        saved_posture = hr.IK_POSTURE
        hr.IK_POSTURE = np.asarray(REACH_POSTURE, float)
        try:
            return step(
                side,
                target_world,
                R_target_world,
                offset,
                closure,
                also=also,
                required_rotations=required_rotations,
                **({"accuracy": accuracy} if accuracy else {}),
            )
        finally:
            hr.IK_POSTURE = saved_posture
            for adr, value in saved_rest.items():
                ik.rest[adr] = value

    ik._limits, ik.step, ik.posture_capped = capped_limits, reach_step, True


def outward_foot_swing(feet, distance):
    """Add lateral clearance only while a foot is lifted; keep planted targets."""
    from cooke.human.human_retarget import STEP_LIFT

    result = {side: path.copy() for side, path in feet.items()}
    for side, path in result.items():
        lift = np.clip((path[:, 2] - path[0, 2]) / STEP_LIFT, 0., 1.)
        lift = np.sqrt(lift)
        left = np.column_stack([-np.sin(path[:, 3]), np.cos(path[:, 3])])
        path[:, :2] += (1. if side == "l" else -1.) * distance * lift[:, None] * left
    return result


def assist_foot_spacing(model, names, frames, max_angle_deg=3.):
    """Screen played leg poses, adding bounded hip/ankle roll during a step.

    The relative-leg conversion can lose clearance present in the foot targets.
    Counter-rotating ankles keeps the small abduction from simply rolling the
    soles sideways. Endpoints and the input path are unchanged. This is explicit
    human stance assistance: planted feet may move laterally during the step.
    """
    frames = np.asarray(frames, float)
    data = mujoco.MjData(model)
    adr = np.array([model.joint(name).qposadr[0] for name in names], dtype=int)
    geoms = [model.geom(name).id for name in ("geom_left_A1_col", "geom_right_A1_col")]
    changed = [(names.index(f"{side}_leg_{joint}_roll"), sign * direction)
               for side, sign in (("l", 1.), ("r", -1.))
               for joint, direction in (("hip", 1.), ("ankle", -1.))]
    envelope = np.sin(np.linspace(0., np.pi, len(frames))) ** 2
    envelope[[0, -1]] = 0.
    trials = []
    for angle in (0., .5, 1., 1.5, 2., 3.):
        if angle > max_angle_deg:
            continue
        candidate = frames.copy()
        for column, sign in changed:
            candidate[:, column] += sign * math.radians(angle) * envelope
        if any(np.any(candidate[:, column] < model.joint(names[column]).range[0])
               or np.any(candidate[:, column] > model.joint(names[column]).range[1])
               for column, _ in changed):
            trials.append(dict(angle_deg=angle, joint_limit=True))
            continue
        gap = .01
        for row in candidate:
            data.qpos[adr] = row
            mujoco.mj_kinematics(model, data)
            gap = min(gap, float(mujoco.mj_geomDistance(model, data, *geoms, .01, None)))
        trials.append(dict(angle_deg=angle, gap_mm=round(1000 * gap, 3)))
        if gap >= .003:
            return candidate, dict(angle_deg=angle, gap_mm=1000 * gap, trials=trials)
    raise ValueError(f"no collision-clear assisted foot spacing within {max_angle_deg:g} degrees: {trials}")


class NaturalMotion:
    """Natural stance, grasp and arm choice for a started ScriptedPickPlaceHuman (``driver.natural``)."""

    kept_margin = None
    kept_skin = None
    skin_relaxed = False

    def __init__(self, driver):
        from cooke.human import scripted_human as sh

        self.sh = sh
        self.d = driver
        body = driver.body
        self.body = body
        self.home_T = body.T.copy()
        self.home = self._stance_of(body.T)
        self.base0 = np.asarray(driver.hold_base, float).copy()
        self.legs0 = np.asarray(driver.hold_legs, float).copy()
        model, data = driver.model, driver.data
        supported = len(self.base0) > 3 and (
            abs(self.base0[3]) > 0.005 or (len(self.base0) > 4 and abs(self.base0[4]) > math.radians(3))
        )
        if supported:
            home_q = model.key_qpos[model.key("home").id]
            drives = home_q[driver.base_adr]
            self.home[3] -= self.base0[3] - drives[3]
            pitch = math.atan2(-body.T[2, 0], math.hypot(body.T[0, 0], body.T[1, 0]))
            home_pitch = pitch - (self.base0[4] - drives[4] if len(drives) > 4 else 0.0)
            self.home_T = base_transform(self.home[0], self.home[1], self.home[3], self.home[2])
            c, ss = math.cos(home_pitch), math.sin(home_pitch)
            self.home_T[:3, :3] = self.home_T[:3, :3] @ np.array([[c, 0, ss], [0, 1, 0], [-ss, 0, c]])
            self.base0[3:] = drives[3:]
            self.legs0 = home_q[driver.leg_adr].copy()
        self.pelvis0 = data.xpos[model.body("base").id].copy()
        self.yaw0 = float(self.home[2])
        self.kind = {"l": "top", "r": "top"}
        self.width = {"l": 0.05, "r": 0.05}
        self.item = {"l": None, "r": None}
        self.upright = {"l": False, "r": False}
        self.last_side = None
        self.pending = None
        self.playing = None
        self.support_pose = None
        self.pending_support = None
        self.support_origin = None
        self.steps: list[dict] = []
        self.extents_cache: dict = {}
        self.index_pinches = {}
        self.bowl_grasps = {}
        self.carried_grasps = {}
        self.fixtures = self._fixture_boxes()
        self.stance_geoms = np.array(
            [
                g
                for g in range(body.ik.m.ngeom)
                if (body.ik.m.geom_contype[g] or body.ik.m.geom_conaffinity[g])
                and any(
                    token in body.ik.m.body(int(body.ik.m.geom_bodyid[g])).name
                    for token in ("whole_body", "torso_", "head_", "thigh_", "shank_", "foot_")
                )
            ],
            dtype=int,
        )
        from cooke.human.avatar_video import VIDEO_AVATAR
        from cooke.human.gr1_human_avatar import body_bounds

        self.skin_bounds = body_bounds(body.ik.m, VIDEO_AVATAR)
        if supported:
            self.sync_support(final=True)
        body.grasp_frame = self.grasp_frame
        body.finger_pose = self.finger_pose
        body.grasp_offset = self.grasp_offset
        body.ik.back_lean_limit = getattr(driver, "back_lean_limit", None)
        body.ik.waist_caps = getattr(driver, "waist_caps", None)
        if POSTURE_CAPS:
            cap_posture(body.ik, capped_for=self.capped)

    @staticmethod
    def _stance_of(T) -> np.ndarray:
        return np.array([T[0, 3], T[1, 3], math.atan2(T[1, 0], T[0, 0]), T[2, 3]])

    def stance(self) -> np.ndarray:
        return self._stance_of(self.body.T)

    def pelvis_pitch(self) -> float:
        return math.atan2(-self.body.T[2, 0], math.hypot(self.body.T[0, 0], self.body.T[1, 0]))

    def pelvis_transform(self, stance, pitch=None):
        T = base_transform(float(stance[0]), float(stance[1]), float(stance[3]), float(stance[2]))
        pitch = self.pelvis_pitch() if pitch is None else float(pitch)
        c, s = math.cos(pitch), math.sin(pitch)
        T[:3, :3] = T[:3, :3] @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        return T

    def set_stance(self, stance, *, pitch=None) -> None:
        self.body.T = self.pelvis_transform(stance, pitch)
        self.body.ik.set_base(self.body.T)

    def base_q(self, stance, pitch=None) -> np.ndarray:
        """World base joint targets (gr1_mobile_x, y, yaw) that put the pelvis at ``stance`` (H)."""
        frame = self.d.frame
        dyaw = float(stance[2] - self.yaw0)
        pelvis_w = frame.world_point(np.array([stance[0], stance[1], 0.0]))
        c, s = math.cos(dyaw), math.sin(dyaw)
        rel = self.pelvis0[:2] - self.base0[:2]
        rot = np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1]])
        base = [pelvis_w[0] - rot[0], pelvis_w[1] - rot[1], self.base0[2] + dyaw]
        if len(self.base0) >= 4:
            base.append(self.base0[3] + stance[3] - self.home[3])
        elif abs(stance[3] - self.home[3]) > 1e-6:
            raise ValueError("This model has no vertical pelvis actuator")
        pitch = self.pelvis_pitch() if pitch is None else float(pitch)
        home_pitch = math.atan2(-self.home_T[2, 0], math.hypot(self.home_T[0, 0], self.home_T[1, 0]))
        if len(self.base0) == 5:
            base.append(self.base0[4] + pitch - home_pitch)
        elif abs(pitch - home_pitch) > 1e-6:
            raise ValueError("This model has no pelvis pitch actuator")
        return np.array(base)

    def near_home(self, stance) -> bool:
        """Natural steps only around the home stance: a task plugin that walked the person elsewhere (HABIT
        table_service's side table) owns where they stand."""
        return float(np.linalg.norm(np.asarray(stance[:2]) - self.home[:2])) <= HOME_RADIUS

    def _fixture_boxes(self):
        """World AABBs (as H boxes) of static collision geoms near the stance that a step could walk into: not the
        GR1 or movable props; includes the worktop slab and nearby fixtures below 1.0 m."""
        model, data = self.d.model, self.d.data
        gr1 = set(self.sh._subtree(model, model.body("base").id).tolist())
        root = model.body("base").id
        while model.body_parentid[root] != 0:
            root = model.body_parentid[root]
        gr1 |= set(self.sh._subtree(model, root).tolist())
        boxes = []
        frame = self.d.frame
        for g in range(model.ngeom):
            b = int(model.geom_bodyid[g])
            if (
                b in gr1
                or model.body_dofnum[model.body_rootid[b]] > 0
                or b == 0
                and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE
            ):
                continue
            if (
                not (model.geom_contype[g] or model.geom_conaffinity[g])
                or model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE
            ):
                continue
            R = data.geom_xmat[g].reshape(3, 3)
            centre = data.geom_xpos[g] + R @ model.geom_aabb[g][:3]
            half = np.abs(R) @ model.geom_aabb[g][3:]
            c = frame.point(centre)
            hh = np.abs(frame.R) @ half
            lo, hi = c - hh, c + hh
            if hi[2] < 0.05 or lo[2] > 1.0:
                continue
            if np.linalg.norm(c[:2] - self.home[:2]) > 1.5:
                continue
            boxes.append((lo, hi))
        return boxes

    def stance_ok(self, stance, pitch=None, *, detail=None) -> bool:
        """Measured pelvis, torso and leg geometry must clear fixed fixtures.

        Solver geometry is pelvis-local; fixtures and candidate stance are in H.
        Arms/hands retain the shared ContactPolicy instead of this body check.
        """
        depth = getattr(self.d, "depth_steps", None)
        if depth and float(stance[1]) < self.d.table[1] + float(depth["edge_gap"]) - 1e-6:
            return False
        margin = STANCE_MARGIN if self.kept_margin is None else self.kept_margin
        ik, gs = self.body.ik, self.stance_geoms
        T = self.pelvis_transform(stance, pitch)
        R = np.einsum("ij,njk->nik", T[:3, :3], ik.d.geom_xmat[gs].reshape(-1, 3, 3))
        centres = ik.d.geom_xpos[gs] @ T[:3, :3].T + T[:3, 3] + np.einsum("nij,nj->ni", R, ik.m.geom_aabb[gs, :3])
        half = np.einsum("nij,nj->ni", np.abs(R), ik.m.geom_aabb[gs, 3:]) + margin
        lo, hi = centres - half, centres + half
        for blo, bhi in self.fixtures:
            hits = np.flatnonzero(np.all((lo < bhi) & (hi > blo), axis=1))
            if len(hits):
                if detail is not None:
                    g = gs[hits[0]]
                    detail.update(
                        body=ik.m.body(int(ik.m.geom_bodyid[g])).name,
                        body_box=[lo[hits[0]].tolist(), hi[hits[0]].tolist()],
                        fixture=[np.asarray(blo).tolist(), np.asarray(bhi).tolist()],
                    )
                return False
        if not self.fixtures or self.skin_relaxed:
            return True
        if self.kept_skin is not None:
            return True
        gaps = self._skin_gaps(T) + self._skin_slack()
        if detail is not None and not np.all(gaps >= margin):
            detail.update(avatar_gap_m=float(np.min(gaps)))
        return bool(np.all(gaps >= margin))

    def _skin_slack(self) -> float:
        """Added to the skin-hull gaps before the margin test: a reach profile (Canapé) may press the skin hull up to
        REACH_SKIN_OVERLAP_M into a fixture at the full STANCE_MARGIN (the GR1 collision boxes keep their own margin)."""
        return STANCE_MARGIN + REACH_SKIN_OVERLAP_M if getattr(self.d, "reach_profile", None) else 0.0

    def _skin_gaps(self, T):
        from cooke.human.gr1_human_avatar import body_fixture_gaps

        ik = self.body.ik
        ids, _ = self.skin_bounds
        if not len(ids):
            return np.zeros(0)
        skin_R = np.einsum("ij,njk->nik", T[:3, :3], ik.d.xmat[ids].reshape(-1, 3, 3))
        positions = ik.d.xpos[ids] @ T[:3, :3].T + T[:3, 3]
        low, high = np.array(self.fixtures).transpose(1, 0, 2)
        return body_fixture_gaps(self.skin_bounds, positions, skin_R, low, high)

    def skin_gap(self, stance, pitch=None) -> float:
        """The skin-hull gap stance_ok tests against the margin (the reach profile's overlap budget added)."""
        if not getattr(self, "fixtures", None) or not len(self.skin_bounds[0]):
            return math.inf
        return float(np.min(self._skin_gaps(self.pelvis_transform(stance, pitch)))) + self._skin_slack()

    def clearance(self, stance, pitch=None) -> float:
        """The least gap (m) stance_ok measures between the body and the fixtures; negative inside one."""
        ik, gs = self.body.ik, self.stance_geoms
        T = self.pelvis_transform(stance, pitch)
        R = np.einsum("ij,njk->nik", T[:3, :3], ik.d.geom_xmat[gs].reshape(-1, 3, 3))
        centres = ik.d.geom_xpos[gs] @ T[:3, :3].T + T[:3, 3] + np.einsum("nij,nj->ni", R, ik.m.geom_aabb[gs, :3])
        half = np.einsum("nij,nj->ni", np.abs(R), ik.m.geom_aabb[gs, 3:])
        gap = min((float(np.maximum(blo - centres - half, centres - half - bhi).max(axis=1).min())
                   for blo, bhi in self.fixtures), default=math.inf)  # fmt: skip
        skin = self._skin_gaps(T) if self.fixtures and not self.skin_relaxed else np.zeros(0)
        if skin.size:
            gap = min(gap, float(np.min(skin)) + self._skin_slack())
        return gap

    @contextmanager
    def margin_kept(self):
        """A move that starts inside the fixture margin keeps the clearance it starts with as its margin.

        Tracking left Canapé's human 1.0 mm from the worktop after a step planned at the margin's edge (H+R Argon
        seed 1: his right thigh under the slab's edge, 4.5 mm at 90.0 s, 1.0 mm from 90.6 s). Every
        reach, step and standing-pose search from there was refused at its own start, and he stood still for the
        last 60 s. So for that move he may go anywhere but nearer a fixture than he stands (forward_room still keeps
        the full margin). A start just touching a fixture (up to TOUCHING_M inside) is kept the same way: the shared-
        space guard froze his base where it had overshot the planned stance by 10.6 mm, 0.0 mm into the worktop, and
        every replan was refused at its own start (an Opus run, 73.4-136 s); deeper inside one, nothing changes."""
        if self.kept_margin is not None or self.kept_skin is not None or not getattr(self, "fixtures", None):
            yield
            return
        start = self.stance()
        kept, kept_skin = None, None
        if not self.stance_ok(start):
            skin = self.skin_gap(start) if getattr(self.d, "reach_profile", None) else math.inf
            if skin < STANCE_MARGIN:
                kept_skin = skin - 1e-6
                self.kept_skin = kept_skin
            self.skin_relaxed = kept_skin is not None
            try:
                gap = STANCE_MARGIN if self.stance_ok(start) else self.clearance(start) - 1e-6
            finally:
                self.skin_relaxed = False
            if -TOUCHING_M < gap < STANCE_MARGIN:
                kept = gap
        if kept is None and kept_skin is None:
            self.kept_skin = None
            yield
            return
        self.kept_margin = kept
        self.d._emit("stance_margin_kept", stance=start.tolist(), margin_m=kept, skin_margin_m=kept_skin)
        try:
            yield
        finally:
            self.kept_margin, self.kept_skin = None, None

    def forward_room(self, origin=None):
        """First obstruction along the forward standing corridor, in metres. Measured at the full margin also inside
        margin_kept: a step forward is never planned into the margin."""
        origin = self.home if origin is None else np.asarray(origin, float)
        fwd = np.r_[np.cos(self.home[2]), np.sin(self.home[2]), 0.0, 0.0]
        room = 0.0
        kept, self.kept_margin = self.kept_margin, None
        kept_skin, self.kept_skin = self.kept_skin, None
        try:
            for distance in np.linspace(0.0, MAX_STEP, max(2, int(np.ceil(MAX_STEP / 0.01)) + 1)):
                if not self.stance_ok(origin + distance * fwd):
                    break
                room = float(distance)
        finally:
            self.kept_margin, self.kept_skin = kept, kept_skin
        return room

    def depth_search(self, base: dict, attempt, new, start_stance, travel: float, depth: dict) -> dict:
        """Depth steps (opt-in, the driver's ``depth_steps``): a small step toward the worktop or back from it instead
        of bending the trunk, forward or back. ``base`` is the reach as planned (``attempt(target)``
        runs it with the stance going to ``target``). When its end bends the trunk more than ``lean_ok`` deg either
        way (or misses), the stance is tried at the ``grid`` depths (m ahead of the home stance, the edge rule's
        ``edge_gap`` from the worktop), nearest the planned one first: the first within ``lean_ok`` is kept, else the
        one bending least if by ``gain`` deg. A reach that needs no step, from a stance stepped in or back, goes back
        to the home depth. Returns the kept try.

        (Solo, every reach over 12 deg tried at -8..+8 cm: a far target 0.47-0.75 m ahead bent 17-20 deg at
        home and 7-11 at +8 cm; a near low one 0.24-0.45 m ahead, over the tray or a side plate, flipped between +26
        and -10..-25 deg at home and stood nearly upright at -8 cm.)"""
        home = self.home
        fwd = np.array([math.cos(home[2]), math.sin(home[2])])
        ref = np.asarray(new if new is not None else start_stance, float)
        now = float((ref[:2] - home[:2]) @ fwd)
        lean_ok = float(depth["lean_ok"])

        def failed(tried):
            return bool(tried["far"] or tried.get("turned") or tried.get("geometry"))

        if failed(base) or abs(base["lean"]) > lean_ok:
            tries = sorted((float(x) for x in depth["grid"]), key=lambda x: abs(x - now))
        elif abs(now) > MIN_CHANGE and travel > 0.05:
            tries = [0.0]
        else:
            return base
        best = base
        for target_depth in tries:
            if abs(target_depth - now) < MIN_CHANGE:
                continue
            stance = ref.copy()
            stance[:2] = ref[:2] + (target_depth - now) * fwd
            if not self.stance_ok(stance):
                continue
            tried = attempt(stance)
            if failed(tried):
                continue
            if abs(tried["lean"]) <= lean_ok:
                return tried
            if failed(best) or abs(tried["lean"]) < abs(best["lean"]) - float(depth["gain"]):
                best = tried
        return best

    def extents(self, label: str) -> np.ndarray:
        """An item's (x, y, z) extents in H axes (its collision geoms)."""
        d = self.d
        geoms = d.item_geoms.get(label) if hasattr(d, "item_geoms") else None
        if geoms is None or not len(geoms):
            return np.array([0.06, 0.06, 0.06])
        axes = d.frame.R.T
        return np.array([self.sh.geom_extent_along(d.model, d.data, geoms, axes[:, k]) for k in range(3)])

    def classify(self, side: str, label: str | None, dest=None) -> None:
        """The grasp for ``label`` in the ``side`` hand (kept while that hand works on it). A side grasp holds the
        item at the far side of the hand, so it is used only when the item and its destination (``dest``, H; HABIT:
        the step's spot) are within SIDE_REACH of the shoulder; farther, the palm-down top pinch (a side-held can
        over a far basket needed the trunk bent past MAX_LEAN)."""
        if label != self.item[side]:
            self.carried_grasps.pop(side, None)
        if label is None:
            self.kind[side], self.item[side], self.upright[side] = "top", None, False
            return
        if self.item[side] == label:
            return
        e = self.extents(label)
        self.item[side] = label
        spec = (getattr(self.d, "specs", None) or {}).get(label) or {}
        kind = grasp_kind(e, f"{label} {spec.get('asset', '')}")
        self.upright[side] = kind == "side"
        if kind == "side":
            if dest is None:
                dest = self._habit_dest()
            points = [p for p in (self.d.objects_h().get(label), dest) if p is not None]
            if any(self.shoulder_distance(side, p) > SIDE_REACH for p in points):
                kind = "top"
        self.kind[side] = kind
        self.width[side] = float(min(e[0], e[1]))

    def shoulder_distance(self, side: str, point) -> float:
        T = self.body.T
        shoulder = T[:3, 3] + T[:3, 1] * (SHOULDER_X if side == "l" else -SHOULDER_X)
        return float(np.linalg.norm(np.asarray(point[:2], float) - shoulder[:2]))

    def _habit_dest(self):
        """HABIT: the playing step's destination spot (H), else None."""
        current = getattr(self.d, "current", None)
        if not isinstance(current, dict) or current.get("at") is None or not hasattr(self.d, "spot_h"):
            return None
        try:
            return self.d.spot_h(current["at"])
        except Exception:
            return None

    def lateral(self, point) -> float:
        """Sideways offset (left > 0) of ``point`` from the home stance's midline (where the person normally stands:
        arm choice does not flip because a step went sideways)."""
        T = self.home_T
        return float(np.dot(np.asarray(point[:3], float) - T[:3, 3], T[:3, 1]))

    def side_for(self, label: str, objects: dict, container=None) -> str:
        cont = None
        if container is not None and container in objects:
            cont = self.lateral(objects[container])
        return choose_side(self.lateral(objects[label]), cont, self.last_side)

    def going_for(self, side: str, label: str) -> None:
        """A skill's own reach (not the stand-in's) names the item it goes for: an upright bottle lifts the posture
        caps from the first frame (SqueezeSauce's reach ran capped until the grip closed: 7-9 mm into the worktop)."""
        spec = (getattr(self.d, "specs", None) or {}).get(label) or {}
        self.upright[side] = grasp_kind(self.extents(label), f"{label} {spec.get('asset', '')}") == "side"

    def capped(self, side: str) -> bool:
        """The posture caps apply to this arm when a step solves it, except the empty arm going off the worktop back
        to rest (standin_targets' withdraw) and while a hand handles an upright bottle. (A capped empty arm going back to rest put its fingers 13-19 mm into the worktop;
        a capped arm near a bottle swept the mustard over.)"""
        return (
            not any(self.upright.values())
            and side != getattr(self, "withdraw_side", None)
            and side not in getattr(self, "withdraw_rotations", {})
        )

    def reach_dir(self, side: str, point) -> np.ndarray:
        """Horizontal direction from the working shoulder to ``point`` (H); straight ahead when it is very near."""
        T = self.body.T
        shoulder = T[:3, 3] + T[:3, 1] * (SHOULDER_X if side == "l" else -SHOULDER_X)
        d = np.asarray(point[:3], float) - shoulder
        d[2] = 0.0
        if np.linalg.norm(d) < 0.08:
            return T[:3, 0].copy()
        return d / np.linalg.norm(d)

    def adopt_grasp(self, side: str, item: str) -> None:
        """Continue a measured grasp made by another motion executor."""
        d, body = self.d, self.body
        if item not in d.attached or d.attached[item][0] != side:
            raise ValueError("A measured attachment is required to continue a grasp")
        wrist, rotation = d._hand_pose(side)
        pinch = d.measured_pinch(side)
        shapes = body.ik.shapes[side]
        fingers = np.array([d.data.qpos[d.model.joint(shapes.prefix + n).qposadr[0]] for n in shapes.names])
        self.classify(side, item)
        self.bowl_grasps.pop(side, None)
        self.carried_grasps[side] = dict(
            rotation=d.frame.rotation(rotation),
            offset=rotation.T @ (pinch - wrist),
            closed=fingers,
            opened=shapes.open.copy(),
        )
        body.held[side], body.gripper[side], body.closure[side] = item, 0.0, 1.0
        body.engaged[side] = d.frame.point(pinch)

    def grasp_frame(self, side: str, point):
        """(wrist rotation in H, grasp point offset in the wrist frame) for ``side`` at ``point``."""
        body = self.body
        if side in getattr(self, "withdraw_rotations", {}):
            return self.withdraw_rotations[side], self.grasp_offset(side)
        if side in self.carried_grasps:
            grasp = self.carried_grasps[side]
            return grasp["rotation"], grasp["offset"]
        if side in self.bowl_grasps:
            return self.bowl_grasps[side][0], self.grasp_offset(side)
        kind = self.kind[side]
        d = self.reach_dir(side, point)
        if kind == "side":
            shapes = body.ik.shapes[side]
            R = side_frame(side, d, shapes.axes("power")[0])
            return R, self.grasp_offset(side)
        R = top_frame(side, d, self.finger_tilt(side, point) + (FLAT_EXTRA_DEG if kind == "flat" else 0.0))
        return R, self.grasp_offset(side)

    def finger_tilt(self, side: str, point) -> float:
        """Top pinch finger tilt (deg below horizontal): along the line from the shoulder to the target, as a
        relaxed arm points the hand (steep for a near, low item, flatter far out), within TILT_RANGE."""
        T = self.body.T
        shoulder = T[:3, 3] + T[:3, 1] * (SHOULDER_X if side == "l" else -SHOULDER_X) + np.array([0, 0, SHOULDER_Z])
        d = np.asarray(point[:3], float) - shoulder
        return finger_tilt_deg(float(np.linalg.norm(d[:2])), float(-d[2]))

    def grasp_offset(self, side: str) -> np.ndarray:
        body = self.body
        if side in self.carried_grasps:
            return self.carried_grasps[side]["offset"]
        if side in self.bowl_grasps:
            return self.index_pinches[side].at(body.closure[side])[0]
        if self.kind[side] == "side":
            return body.ik.shapes[side].at("power", body.closure[side], self.width[side])[0]
        return body.ik.hands[side].at(body.closure[side])[0]

    def finger_pose(self, side: str):
        body = self.body
        if side in self.carried_grasps:
            grasp = self.carried_grasps[side]
            return grasp["opened"] + body.closure[side] * (grasp["closed"] - grasp["opened"])
        if side in self.bowl_grasps:
            pinch = self.index_pinches[side]
            return body.ik.shapes[side].from_pinch(pinch.names, pinch.joints(body.closure[side]))
        if self.kind[side] == "side":
            return body.ik.shapes[side].joints("power", body.closure[side], self.width[side])
        return body.closure[side]

    def standin_targets(self, objects: dict, todo: list, drops: list) -> dict:
        """human_eef.standin_targets with the natural arm and grasp: the hand on the item's side, a side grasp from
        beside an upright item."""
        body = self.body
        if not todo:
            return {}
        item = todo[0]
        holding = [s for s in ("l", "r") if body.held[s] is not None]
        side = holding[0] if holding else getattr(self.d, "force_side", None)
        side = side or self.side_for(item, objects, getattr(self.d, "container", None))
        hand = "left" if side == "l" else "right"
        other = "r" if side == "l" else "l"
        goals = self.d.withdraw_targets((other,))
        if goals:
            name = "left" if other == "l" else "right"
            out = {f"{name}_{axis}": value for axis, value in goals[other].items()}
            first = self._targets_for(side, hand, item, objects, drops)
            if first and not any(k.endswith("_gripper") for k in first):
                out.update(first)
                self.withdrawing = other
            self.withdraw_side = other
            return out
        self.withdraw_side = None
        return self._targets_for(side, hand, item, objects, drops)

    def _targets_for(self, side: str, hand: str, item: str, objects: dict, drops: list) -> dict:
        body = self.body
        here = body.pinch(side)
        if body.held[side] is not None:
            drop = np.asarray(drops[0], float).copy()
            if self.kind[side] == "side":
                toward = body.T[:3, 3] - drop
                toward[2] = 0.0
                drop += SIDE_DROP_NEAR * toward / max(np.linalg.norm(toward), 1e-9)
            if np.linalg.norm(here[:2] - drop[:2]) > 0.02:
                if here[2] < drop[2] - 0.03:
                    return {f"{hand}_z": float(drop[2])}
                return {f"{hand}_x": float(drop[0]), f"{hand}_y": float(drop[1]), f"{hand}_z": float(drop[2])}
            return {f"{hand}_gripper": 1.0}
        self.classify(side, item, dest=drops[0] if drops else None)
        self.last_side = side
        p = np.asarray(objects[item][:3], float)
        near = np.linalg.norm(here[:2] - p[:2])
        if self.kind[side] == "side":
            key = (side, item)
            last = getattr(self, "side_last", {}).get(key)
            done = getattr(self, "side_done", {}).get(key)
            if last is not None and getattr(self, "refused", 0) == 0:
                done = last
            self.side_done = {key: done}
            palm = side_palm(side, self.reach_dir(side, p))
            hover = p - SIDE_HOVER * palm
            hover[2] = p[2] + 0.01
            if done is None and here[2] < p[2] + 0.06 and near > 0.05:
                if not self.under_worktop(here):
                    self.side_last = {key: "raise"}
                self.loose = side
                return self._rise(hand, here, p, p[2] + SIDE_ABOVE)
            if done in (None, "raise") and np.linalg.norm(here[:2] - hover[:2]) > 0.05:
                self.side_last = {key: "above"}
                self.loose = side
                return {
                    f"{hand}_x": float(hover[0]),
                    f"{hand}_y": float(hover[1]),
                    f"{hand}_z": float(p[2] + SIDE_ABOVE),
                }
            if done in (None, "raise", "above"):
                self.side_last = {key: "hover"}
                self.loose = side
                return {f"{hand}_x": float(hover[0]), f"{hand}_y": float(hover[1]), f"{hand}_z": float(hover[2])}
            if done == "hover":
                self.side_last = {key: "in"}
                self.loose = side
                return {f"{hand}_x": float(p[0]), f"{hand}_y": float(p[1]), f"{hand}_z": float(p[2])}
            self.side_last = {}
            return {f"{hand}_gripper": 0.0}
        if near > 0.02:
            floor = float(getattr(self.d, "hover_floor", None) or -np.inf)
            if here[2] < max(p[2] + 0.06, floor - 0.02) and near > 0.05:
                return self._rise(hand, here, p, max(p[2] + 0.10, floor))
            hover = max(p[2] + 0.08, floor)
            return {f"{hand}_x": float(p[0]), f"{hand}_y": float(p[1]), f"{hand}_z": float(hover)}
        if here[2] - p[2] > 0.015:
            return {f"{hand}_x": float(p[0]), f"{hand}_y": float(p[1]), f"{hand}_z": float(p[2])}
        return {f"{hand}_gripper": 0.0}

    def under_worktop(self, here) -> bool:
        """The hand (H pinch point) is below a solid worktop's top and not behind its edge: under the slab, or in it.
        Only a solid worktop (``solid_worktop``: a reach profile, Canapé) has an inside under the slab; the other tasks'
        worktop is the slab alone, and their rise and approach stay as they were."""
        if not getattr(self.d, "solid_worktop", False):
            return False
        top, edge = self.d.table
        return bool(here[2] < top and here[1] <= edge + 0.02)

    def _rise(self, hand: str, here, p, z: float) -> dict:
        """The stand-in's first lift of a low hand: straight up when it is over the worktop; from the hanging hand
        (behind the edge) forward and up in front of the body toward the item, still behind the edge (a straight
        lift beside the hip raised the elbow out to the side). A hand under the worktop first comes out level to
        behind the edge, at its own height; the lift is the next move: straight up from there went through the slab
        (Canapé: an idle hand carried 10-25 cm under the worktop by a trunk twist or a step, lifted for the next
        reach)."""
        edge = self.d.table[1]
        if self.under_worktop(here):
            return {f"{hand}_x": float(here[0]), f"{hand}_y": float(edge + RISE_BEHIND), f"{hand}_z": float(here[2])}
        if here[1] <= edge + 0.02:
            return {f"{hand}_z": float(z)}
        x = float(here[0] + RISE_TOWARD * (p[0] - here[0]))
        behind = SOLID_RISE_BEHIND if getattr(self.d, "solid_worktop", False) and here[2] < self.d.table[0] else RISE_BEHIND
        y = float(max(edge + behind, min(here[1], p[1])))
        return {f"{hand}_x": x, f"{hand}_y": y, f"{hand}_z": float(z)}

    def hand_for_step(self, step: dict, item_point=None, dest_point=None) -> str:
        """HABIT: the hand for a step by the item's side (H), else the destination's side, else the previous hand."""
        item_lat = self.lateral(item_point) if item_point is not None else 0.0
        dest_lat = self.lateral(dest_point) if dest_point is not None else None
        if item_point is not None and abs(item_lat) > MIDLINE:
            side = choose_side(item_lat)
        else:
            side = choose_side(dest_lat if dest_lat is not None else 0.0, None, self.last_side)
        self.last_side = side
        return side

    def prepare_bowl_hand(self, side: str) -> None:
        """Build the thumb/index family once, outside the live candidate selection."""
        from cooke.human.bowl_pinch import IndexPinch

        if side not in self.index_pinches:
            self.index_pinches[side] = IndexPinch(
                self.body.model, side, compact=getattr(self.d, "compact_bowl_fingers", False))

    @_keeps_margin
    def stance_frames(
        self, target, side: str, max_step: float = MAX_STEP, goal=None, max_speed=None, *, purpose="reach",
        fractions=(1.0, 0.5, 0.25), required=False,
    ):  # fmt: skip
        """Step before reaching, keeping the arms at their current body-relative pose.

        Uses the existing lifted-foot gait and actuator targets. A failed foot
        solve refuses the step; it must never silently turn into a base glide.
        ``goal``: a stance the caller planned (a walk along the table, human_skills) instead of plan_stance's
        small step; ``max_speed``: its peak base speed (default MAX_SPEED). ``fractions``: the parts of the way tried
        in turn when the path check refuses the whole step ((1.0,): the whole step or none; the default is unchanged).
        ``required`` (the Sandwich task's change; False everywhere else): a planned step that no safe
        standing pose or gait path allows raises instead of silently reaching from where he stands.
        """
        global MAX_STEP
        start = self.stance()
        if goal is None:
            old_limit = MAX_STEP
            try:
                MAX_STEP = max_step
                goal = plan_stance(target, side, self.home, start, self.stance_ok, forward_room=self.forward_room())
                if goal is None and required:
                    proposed = plan_stance(target, side, self.home, start, forward_room=self.forward_room())
                    if proposed is not None:
                        raise ValueError("no safe standing pose for the required approach")
                profile = getattr(self.d, "reach_profile", None)
                if profile:
                    from cooke.tasks.canape.reaching import stance_goal

                    goal = stance_goal(
                        profile, target, self.home, start, self.d.table[1], self.stance_ok, goal,
                        purpose=purpose, hand=self.d.frame.point(self.d.measured_pinch(side)), table_z=self.d.table[0],
                    )
            finally:
                MAX_STEP = old_limit
        if goal is None:
            return []
        goal = np.asarray(goal, float)
        self.pending = None
        for fraction in fractions:
            candidate = start + fraction * (goal - start)
            n = step_frames(
                float(np.linalg.norm(candidate[:2] - start[:2])),
                float(candidate[2] - start[2]),
                self.d.slowdown,
                self.sh.IK_DT,
                max_speed,
            )
            stances = start + min_jerk(n + 1)[1:, None] * (candidate - start)
            legs = self._legs(stances)
            frames = [self.body.joints() for _ in stances]
            try:
                self._check_path(stances, frames, legs)
            except ValueError:
                continue
            goal = candidate
            break
        else:
            if required:
                raise ValueError("no safe footstep path for the required approach")
            return []
        self.pending = (np.array([self.base_q(s) for s in stances]), legs)
        self.set_stance(goal)
        for s in "lr":
            if self.body.engaged[s] is not None:
                self.body.engaged[s] = self.body.pinch(s).copy()
        self.steps.append(dict(start=start.tolist(), to=goal.tolist(), frames=n, footsteps=True))
        return frames

    def _retreat(self, by_hand) -> bool:
        """Every moving hand is empty and comes back from the worktop (H: its edge lies toward -y)."""
        held = getattr(self.body, "held", None)
        return bool(by_hand) and held is not None and all(
            held[s] is None and float(axes["y"]) >= float(self.body.pinch(s)[1]) - 1e-3
            for s, axes in by_hand.items() if s in ("l", "r"))

    def _back_stances(self, start):
        """Stances straight behind ``start`` (3-12 cm, facing the same way) whose corridor stance_ok allows."""
        back = -np.array([math.cos(start[2]), math.sin(start[2])])
        out = []
        for d in (0.03, 0.06, 0.09, 0.12):
            pose = np.r_[start[:2] + d * back, start[2:]]
            if all(self.stance_ok(start + u * (pose - start)) for u in np.linspace(0.0, 1.0, 9)[1:]):
                out.append(pose)
        return out

    def _relaxed_stances(self, goals, start, relaxed: bool):
        """reach_stances, searched with the skin hull checked (False) or the GR1 boxes alone (True)."""
        self.skin_relaxed, kept = relaxed, self.kept_skin
        if relaxed:
            self.kept_skin = None
        try:
            return self.reach_stances(goals, start)
        finally:
            self.skin_relaxed, self.kept_skin = False, kept

    def reach_stances(self, goals, start):
        """Alternative standing poses within the existing reach/fixture bounds."""
        anchor = self.home if self.near_home(start) else start
        side = max(goals, key=lambda s: np.linalg.norm(goals[s] - self.body.pinch(s)))
        target = goals[side]
        room = self.forward_room(anchor)
        ideal = plan_stance(target, side, anchor, start, self.stance_ok, forward_room=room)
        candidates = [] if ideal is None else [ideal, (start + ideal) / 2]
        forward = np.array([math.cos(anchor[2]), math.sin(anchor[2])])
        left = np.array([-forward[1], forward[0]])
        for lateral in (-MAX_STEP, 0.0, MAX_STEP):
            for ahead in (0.0, room / 2, room):
                candidates.append(np.r_[anchor[:2] + lateral * left + ahead * forward, anchor[2], start[3]])
        valid = []
        for pose in candidates:
            if np.linalg.norm(pose - start) < 1e-4 or any(np.linalg.norm(pose - p) < 1e-4 for p in valid):
                continue
            if all(self.stance_ok(start + u * (pose - start)) for u in np.linspace(0.0, 1.0, 9)):
                valid.append(pose)
        return sorted(valid, key=lambda p: float(np.linalg.norm(p[:2] - start[:2])))

    @_keeps_margin
    def move(self, by_hand: dict, objects: dict):
        """Reach from the current stance first; change stance only for a failed reach."""
        self.skin_relaxed = False
        body = self.body
        saved, start = body.save(), self.stance().copy()
        attributes = ("kind", "width", "item", "upright", "last_side", "loose", "withdrawing", "withdraw_side")
        saved_attributes = {key: deepcopy(getattr(self, key)) for key in attributes if hasattr(self, key)}
        forced = getattr(self.d, "stance_goal", None)

        def restore():
            body.restore(saved)
            self.set_stance(start)
            mujoco.mj_kinematics(body.ik.m, body.ik.d)
            self.pending = None
            for key in attributes:
                if key in saved_attributes:
                    setattr(self, key, deepcopy(saved_attributes[key]))
                else:
                    self.__dict__.pop(key, None)

        options = [(side, axes["poses"]) for side, axes in by_hand.items() if axes.get("poses")]
        if len(options) > 1:
            raise ValueError("pose alternatives currently require one moving hand")
        attempts_at_stance = []
        if options:
            side, poses = options[0]
            for index, pose in enumerate(poses):
                restore()
                self.d.stance_goal = forced
                self.reach_failure = None
                self.d.wrist_rotation[side] = np.asarray(pose["rotation"], float)
                candidate = dict(
                    by_hand,
                    **{
                        side: {
                            **{k: v for k, v in by_hand[side].items() if k != "poses"},
                            **{k: pose[k] for k in ex.POSITION_AXES},
                        }
                    },
                )
                try:
                    result = self._move(candidate, objects)
                except (ValueError, RuntimeError):
                    continue
                if result[0] is not None:
                    self.d._emit("placement_pose", hand=side, target=pose, attempts=index + 1)
                    return result
                failure = deepcopy(self.reach_failure)
                if failure:
                    error = max(
                        max(failure["residual_m"].values()) / he.UNREACHABLE_M,
                        max(failure["orientation_error_deg"].values(), default=0.0) / 5.0,
                    )
                    attempts_at_stance.append((error, candidate, pose))
            restore()
            if attempts_at_stance:
                _, by_hand, pose = min(attempts_at_stance, key=lambda row: row[0])
                self.d.wrist_rotation[side] = np.asarray(pose["rotation"], float)
        self.reach_failure = None
        try:
            result = self._move(by_hand, objects)
        except (ValueError, RuntimeError) as exc:
            restore()
            self.d.stance_goal = forced
            return None, None, f"Standing movement could not be planned: {exc}"
        if result[0] is not None:
            return result
        if self.reach_failure is None or forced is not None or getattr(self.d, "hold_stance", False):
            restore()
            self.d.stance_goal = forced
            return result
        failure = deepcopy(self.reach_failure)
        goals = {s: np.asarray(p) for s, p in failure["targets"].items()}
        attempts = 1
        from cooke.human import human_retarget as hr

        position_weight = hr.IK_POSITION
        passes = (False, True) if getattr(self.d, "reach_profile", None) and len(self.skin_bounds[0]) else (False,)
        backward = len(passes) > 1 and self._retreat(by_hand)

        def stances(relaxed):
            found = self._relaxed_stances(goals, start, relaxed)
            return found + self._back_stances(start) if backward and not relaxed else found

        tried = []
        try:
            hr.IK_POSITION = max(position_weight, 10.0)
            for relaxed, stance in ((r, s) for r in passes for s in stances(r)):
                if any(np.linalg.norm(stance - p) < 1e-4 for p in tried):
                    continue
                tried.append(stance)
                self.skin_relaxed = relaxed
                restore()
                self.d.stance_goal = None
                self.reach_failure = None
                attempts += 1
                try:
                    retry = self._move(by_hand, objects, stance_override=stance)
                except (ValueError, RuntimeError) as exc:
                    failure["foot_error"] = str(exc)
                    continue
                if retry[0] is not None:
                    self.reach_failure = None
                    self.d._emit("reach_replanned", attempts=attempts, stance=stance.tolist())
                    if relaxed:
                        self.d._emit("reach_pressed_to_worktop", stance=stance.tolist(), skin_gap_m=self.skin_gap(stance))
                    return retry
        finally:
            hr.IK_POSITION = position_weight
            self.skin_relaxed = False
        restore()
        self.d.stance_goal = forced
        failure["attempts"] = attempts
        self.reach_failure = failure
        return None, None, result[2] + f" No feasible reach after {attempts} standing-pose plans."

    def _move(self, by_hand: dict, objects: dict, *, stance_override=None):
        """ScriptedPickPlaceHuman._move with a stance step under the reach and the natural grasp."""
        d, body = self.d, self.body
        release_deltas = getattr(self, "release_deltas", {})
        self.release_deltas = {}
        saved = body.save()
        saved_T = body.T.copy()
        frames, stances = [], []
        want = getattr(d, "want", None) or {}
        for side in ("l", "r"):
            label = body.held[side] or want.get(side)
            if label is not None and label in getattr(d, "body_id", {}):
                self.classify(side, label)
            elif body.held[side] is None and side in by_hand and want.get(side) is None and self.item[side] is None:
                self.kind[side] = "top"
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
                body.engaged[side] = body.engaged[side]
        arm_frames = 0
        step = None
        planned_step = False
        if goals:
            movers = [s for s in goals if s != getattr(self, "withdrawing", None)] or list(goals)
            self.withdrawing = None
            lead = max(movers, key=lambda s: float(np.linalg.norm(goals[s][:2] - starts[s][:2])))
            travel = float(np.linalg.norm(goals[lead][:2] - starts[lead][:2]))
            start_stance = self.stance()
            new = None
            planned_step = False
            forced = getattr(d, "stance_goal", None)
            if stance_override is not None:
                new = np.asarray(stance_override, float).copy()
            elif forced is not None:
                d.stance_goal = None
                if not self.stance_ok(np.asarray(forced, float)):
                    return None, None, "a side step there would run into a fixture. The person did not move."
                new = np.asarray(forced, float).copy()
            elif (
                getattr(d, "proactive_steps", False)
                and not getattr(self, "_skip_step", False)
                and not getattr(d, "hold_stance", False)
                and travel > 0.05
                and self.near_home(start_stance)
            ):
                new = plan_stance(goals[lead], lead, self.home, start_stance, self.stance_ok, forward_room=0.0)
                if new is not None:
                    new[2] = float(self.home[2])
                    if np.linalg.norm(new[:2] - start_stance[:2]) < MIN_CHANGE or not self.stance_ok(new):
                        new = None
                planned_step = new is not None
            distance = max(
                (
                    float(np.linalg.norm(goals[s] - starts[s]))
                    if "via" not in by_hand[s]
                    else float(
                        np.linalg.norm(np.asarray(by_hand[s]["via"]) - starts[s])
                        + np.linalg.norm(goals[s] - np.asarray(by_hand[s]["via"]))
                    )
                )
                for s in goals
            )
            unloaded = not any(body.held.values())
            duration = reach_duration(distance) * float(getattr(d, "empty_reach_scale", 0.5))
            if not unloaded:
                angle = max(
                    math.acos(
                        float(
                            np.clip(
                                (np.trace(body._target_frame(s, goals[s])[0] @ body.hand_rotation(s).T) - 1) / 2, -1, 1
                            )
                        )
                    )
                    for s in goals
                )
                duration = max(0.20, 1.875 * distance / 1.00, 1.875 * angle / 2.5)
                legacy = getattr(d, "loaded_reach_legacy", False)
                if legacy is True or (legacy and any(n in legacy for n in body.held.values() if n is not None)):
                    duration = max(reach_duration(distance), 1.875 * angle / 2.0)
            wrist_targets = getattr(d, "wrist_rotation", {})
            turns = {}
            for side in goals:
                if wrist_targets.get(side) is None or side in getattr(d, "carried_turn", {}):
                    continue
                start_rotation = d.frame.rotation(d._hand_pose(side)[1])
                target_rotation = wrist_targets[side].copy()
                delta = Rotation.from_matrix(target_rotation @ start_rotation.T).as_rotvec()
                turns[side] = (start_rotation, target_rotation, delta)
                duration = max(duration, 1.875 * float(np.linalg.norm(delta)) / 2.5)
            n0 = max(2, int(math.ceil(duration * d.slowdown / self.sh.IK_DT)))
            if turns:
                turn_time = max(1.875 * float(np.linalg.norm(delta)) / 2.5 for _, _, delta in turns.values())
                n0 = max(n0, int(math.ceil(turn_time * d.slowdown / d.frame_interval("moving"))))
            for side, turn in getattr(d, "carried_turn", {}).items():
                if side in goals:
                    from cooke.tasks.canape.reaching import wrist_turn_duration

                    seconds = wrist_turn_duration(turn["start"], turn["target"])
                    n0 = max(n0, int(math.ceil(seconds * d.slowdown / self.sh.IK_DT)))
            if getattr(d, "carried_path", None) is not None:
                n0 = max(n0, int(math.ceil(d.carried_path.duration_s * d.slowdown / self.sh.IK_DT)))
            if getattr(d, "straight_reach", False) and travel < 0.04:
                vertical_speed = 0.24 if unloaded else 0.20
                n0 = max(n0, int(math.ceil(distance / vertical_speed / self.sh.IK_DT)))
            grasp_turns = {}
            if getattr(d, "smooth_grasp_motion", False):
                live_pace = getattr(d, "live_pace", False)
                speed = 0.12 if getattr(d, "slow_approach", False) else 0.22
                turn_speed = 0.6 if getattr(d, "slow_approach", False) else 1.0
                if getattr(d, "natural_motion_pace", False) and not getattr(d, "precision_reach", False):
                    speed = 0.20 if getattr(d, "slow_approach", False) else 0.30
                    turn_speed = 0.9 if getattr(d, "slow_approach", False) else 1.2
                if getattr(d, "hybrid_free_transit", False):
                    speed, turn_speed = 0.45, 1.8
                if not live_pace:
                    n0 = max(n0, int(math.ceil(1.875 * distance / speed / self.sh.IK_DT)))
                for s in goals:
                    if s in self.bowl_grasps:
                        target_R, closure = self.bowl_grasps[s]
                        start_R = body.hand_rotation(s)
                        angle = Rotation.from_matrix(target_R @ start_R.T).magnitude()
                        if live_pace:
                            n0 = max(n0, int(math.ceil(1.875 * angle / 2.5 * d.slowdown / d.frame_interval("moving"))))
                        else:
                            n0 = max(n0, int(math.ceil(1.875 * angle / turn_speed / self.sh.IK_DT)))
                        grasp_turns[s] = (Slerp([0, 1], Rotation.from_matrix([start_R, target_R])), target_R, closure)
            start_errors = {
                side: float(np.degrees(Rotation.from_matrix(body.hand_rotation(side) @ initial.T).magnitude()))
                for side, (initial, _, _) in turns.items()
            }
            loose, self.loose = getattr(self, "loose", None), None
            required = () if getattr(d, "soft_wrist_turns", False) else turns

            accuracy = {side: axes["accuracy"] for side, axes in by_hand.items() if axes.get("accuracy")}

            def solve_clear(points):
                points = {s: np.asarray(p, float).copy() for s, p in points.items()}
                for _ in range(he.SETTLE_STEPS):
                    body.solve(points, rotations=required, **({"accuracy": accuracy} if accuracy else {}))
                    deficits = {}
                    for side in points:
                        clearance = by_hand[side].get("payload_clearance")
                        if clearance is None:
                            continue
                        rotation = body.hand_rotation(side)
                        wrist = body.pinch(side) - rotation @ body.grasp_offset(side)
                        low = (np.asarray(clearance["vertices"]) @ rotation.T)[:, 2].min() + wrist[2]
                        gap = float(clearance["floor"]) - low
                        if gap > 0.001:
                            deficits[side] = gap
                    if not deficits:
                        return points, True
                    for side, gap in deficits.items():
                        points[side][2] += gap
                return points, False

            def wrist_errors():
                return {
                    side: float(Rotation.from_matrix(body.hand_rotation(side) @ target.T).magnitude())
                    for side, (_, target, _) in turns.items()
                }

            def attempt(target, fresh=True):
                """The reach with the stance going to ``target`` (None: staying). ``fresh``: from the state the move
                started in (the opt-in depth steps try several stances, depth_search)."""
                if fresh:
                    body.restore((saved[0].copy(), *(dict(x) for x in saved[1:])))
                    body.T = saved_T.copy()
                    body.ik.set_base(body.T)
                    mujoco.mj_kinematics(body.ik.m, body.ik.d)
                tried_frames, tried_stances, n, nb, stance_path = [], [], n0, 0, None
                aims = {s: np.asarray(p, float).copy() for s, p in goals.items()}
                if target is not None:
                    nb = step_frames(float(np.linalg.norm(target[:2] - start_stance[:2])),
                                     float(target[2] - start_stance[2]), d.slowdown, self.sh.IK_DT)  # fmt: skip
                    n = max(n, nb)
                    stance_path = start_stance + min_jerk(n + 1)[1:, None] * (target - start_stance)
                    nb = n
                paths = {
                    s: (
                        hand_path(starts[s], aims[s], n + 1, body.table, via=by_hand[s]["via"])[1:]
                        if "via" in by_hand[s]
                        else (
                            starts[s] + min_jerk(n + 1)[1:, None] * (aims[s] - starts[s])
                            if getattr(d, "straight_reach", False)
                            else hand_path(starts[s], aims[s], n + 1, body.table)[1:]
                        )
                    )
                    for s in aims
                }
                rotation_paths = {
                    side: Rotation.from_rotvec(min_jerk(n + 1)[1:, None] * delta).as_matrix() @ initial
                    for side, (initial, _, delta) in turns.items()
                }
                for side, path in rotation_paths.items():
                    clearance = by_hand[side].get("payload_clearance")
                    if clearance is None:
                        continue
                    vertices = np.asarray(clearance["vertices"], float)
                    offset = body.grasp_offset(side)
                    lows = np.einsum("kij,vj->kvi", path, vertices)[:, :, 2].min(axis=1)
                    pinch_z = np.einsum("kij,j->ki", path, offset)[:, 2]
                    paths[side][:, 2] = np.maximum(paths[side][:, 2], float(clearance["floor"]) + pinch_z - lows)
                if getattr(d, "reach_profile", None):
                    d.reach_rotation = {s: body.hand_rotation(s).copy() for s in aims if body.held[s] is None}
                geometry_failure = False
                try:
                    for k in range(n):
                        for side, path in rotation_paths.items():
                            wrist_targets[side] = path[k]
                        if target is not None:
                            self.set_stance(stance_path[k])
                        if grasp_turns:
                            u = (k + 1) / n
                            u = u * u * u * (10 + u * (-15 + 6 * u))
                            for s, (interp, _, closure) in grasp_turns.items():
                                self.bowl_grasps[s] = (interp(u).as_matrix(), closure)
                        if getattr(d, "reach_profile", None):
                            d.reach_progress = (k + 1) / n
                        for side, turn in getattr(d, "carried_turn", {}).items():
                            if (turn.get("lock_achieved_at_end") and not turn.get("locked")
                                    and d.reach_progress >= turn.get("end_progress", 1.0)):
                                achieved = body.hand_rotation(side).copy()
                                turn.update(start=achieved, target=achieved, locked=True)
                                d.wrist_rotation[side] = achieved.copy()
                                d._emit("slice_planned_orientation_locked", side=side, scope="planned_fk",
                                        rotation_h=achieved.tolist(), progress=d.reach_progress)
                        carried_path = getattr(d, "carried_path", None)
                        if carried_path is None:
                            solved, clear = solve_clear({s: paths[s][k] for s in aims})
                        else:
                            targets = {s: carried_path.goal(body, s, (k + 1) / n) for s in aims}
                            solved, clear = {**aims, **carried_path.solve(body, targets)}, True
                        if k == n - 1:
                            aims = solved
                        if not clear or not self.stance_ok(self.stance()):
                            geometry_failure = True
                            break
                        tried_frames.append(body.joints())
                        tried_stances.append(self.stance())
                finally:
                    for side, (_, rot_target, _) in turns.items():
                        wrist_targets[side] = rot_target
                    for s, (_, target_R, closure) in grasp_turns.items():
                        self.bowl_grasps[s] = (target_R, closure)
                settle_limit = max(he.SETTLE_STEPS, body.ik.settle_limit)
                for k in range(settle_limit):
                    if k >= he.SETTLE_STEPS and not body.ik.step_limited:
                        break
                    carried_path = getattr(d, "carried_path", None)
                    arrival = carried_path.arrival_goals(aims) if carried_path is not None else aims
                    if all(
                        self.sh.position_error(body.pinch(s), arrival[s], by_hand[s])
                        < min(0.005, accuracy.get(s, {}).get("position_m", 0.005))
                        for s in aims
                    ) and all(
                        angle < accuracy.get(s, {}).get("rotation_rad", math.radians(5))
                        for s, angle in (wrist_errors() if required else {}).items()
                    ):
                        break
                    if carried_path is None:
                        aims, clear = solve_clear(aims)
                    else:
                        aims.update({s: carried_path.goal(body, s, 1.0) for s in aims})
                        aims.update(carried_path.solve(body, aims))
                        clear = True
                    if not clear:
                        geometry_failure = True
                        break
                    tried_frames.append(body.joints())
                    tried_stances.append(self.stance())
                carried_path = getattr(d, "carried_path", None)
                if carried_path is not None:
                    aims = carried_path.arrival_goals(aims)
                    if carried_path.geometry is not None:
                        feature = carried_path.feature(carried_path.geometry(body))
                        d._emit("slice_path_planned", scope="planned_fk",
                                feature_h=feature.tolist(), target_h=carried_path.target.tolist(),
                                error_m=(feature - carried_path.target).tolist(), bias_h=carried_path.bias.tolist(),
                                frames=len(tried_frames),
                                joint_step_backtracks=carried_path.joint_step_backtracks)
                tried_misses = {s: self.sh.position_error(body.pinch(s), aims[s], by_hand[s]) for s in aims}
                rotations = wrist_errors()
                geometry_failure |= not self.stance_ok(self.stance())
                return dict(target=target, nb=nb, n=n, frames=tried_frames, stances=tried_stances, misses=tried_misses,
                            far=[s for s, miss in tried_misses.items()
                                 if miss > (self.sh.CLEARANCE_TOLERANCE_M if "clearance" in by_hand[s]
                                            else accuracy.get(s, {}).get(
                                                "position_m", LOOSE_M if s == loose else he.UNREACHABLE_M))],
                            turned=[s for s, angle in rotations.items() if required
                                    and angle > accuracy.get(s, {}).get("rotation_rad", math.radians(5))],
                            rotations=rotations, goals=aims, lean=body.lean_deg(), geometry=geometry_failure,
                            state=body.save(), T=body.T.copy())  # fmt: skip

            chosen = attempt(new, fresh=False)
            depth = getattr(d, "depth_steps", None)
            if depth and forced is None and stance_override is None and not getattr(d, "hold_stance", False):
                chosen = self.depth_search(chosen, attempt, new, start_stance, travel, depth)
                body.restore(chosen["state"])
                body.T = chosen["T"].copy()
                body.ik.set_base(body.T)
                mujoco.mj_kinematics(body.ik.m, body.ik.d)
            new, nb = chosen["target"], chosen["nb"]
            if new is not None:
                step = dict(start=start_stance.tolist(), to=new.tolist(), frames=nb)
            for side, (initial, target, delta) in turns.items():
                d._emit(
                    "wrist_trajectory",
                    hand=side,
                    duration_s=chosen["n"] * self.sh.IK_DT,
                    turn_deg=float(np.degrees(np.linalg.norm(delta))),
                    start_ik_error_deg=start_errors[side],
                    start_wrist=initial.tolist(),
                    target_wrist=target.tolist(),
                )
            frames, stances, misses, far, lean = (chosen[k] for k in ("frames", "stances", "misses", "far", "lean"))
            goals, rotations, turned_far = chosen["goals"], chosen["rotations"], chosen["turned"]
            geometry_failure = chosen["geometry"]
            if far or turned_far or lean > he.MAX_LEAN_DEG or geometry_failure:
                self.reach_failure = dict(
                    targets={s: p.tolist() for s, p in goals.items()},
                    residual_m=misses,
                    orientation_error_deg={s: math.degrees(a) for s, a in rotations.items()},
                    lean_deg=float(lean),
                )
                body.restore(saved)
                body.T = saved_T
                body.ik.set_base(saved_T)
                mujoco.mj_kinematics(body.ik.m, body.ik.d)
                side = far[0] if far else turned_far[0] if turned_far else max(goals, key=lambda s: misses[s])
                hand = "left" if side == "l" else "right"
                why = (
                    "the body or carried object would intersect a fixture"
                    if geometry_failure
                    else (
                        f"the body ends {misses[side] * 100:.1f} cm from the target"
                        if far
                        else (
                            f"the wrist ends {math.degrees(rotations[side]):.1f} degrees from the commanded orientation"
                            if turned_far
                            else f"it needs the trunk bent {lean:.0f} deg, more than a person leans over a table"
                        )
                    )
                )
                self.refused = getattr(self, "refused", 0) + 1
                return (
                    None,
                    None,
                    f"{hand} hand pose unreachable ({why}). This motion was not executed.",
                )
            for side in goals:
                body.engaged[side] = goals[side]
            self.refused = 0
            arm_frames = len(frames)
        events, notes, grip_frames = [], [], 0
        grips = {side: float(axes["gripper"]) for side, axes in by_hand.items() if "gripper" in axes}
        if grips:
            targets = {}
            for side, value in grips.items():
                closing = value < 0.5
                if closing and body.held[side] is None:
                    label = d._nearest(side, objects)
                    if label is None:
                        targets[side] = 1.0 if self.kind[side] != "side" else 0.6
                        notes.append(f"the {'left' if side == 'l' else 'right'} hand closed on nothing")
                    else:
                        self.classify(side, label)
                        if side in self.bowl_grasps:
                            targets[side] = self.bowl_grasps[side][1]
                        elif self.kind[side] == "side":
                            targets[side] = 1.0
                        else:
                            axis_world = d.frame.world_rotation(body.hand_rotation(side))[:, 1]
                            width = self.sh.geom_extent_along(d.model, d.data, d.item_geoms[label], axis_world) or 0.05
                            targets[side] = body.ik.hands[side].closure_for(width)
                        body.held[side] = label
                elif not closing and body.held[side] is not None:
                    events.append((len(frames), "release", side, body.held[side]))
                    body.held[side] = None
                    delta = float(np.clip(release_deltas.get(side, .08), .02, .08))
                    targets[side] = max(0.0, self.bowl_grasps[side][1] - delta) if side in self.bowl_grasps else 0.0
                else:
                    opened = max(0.0, self.bowl_grasps[side][1] - 0.08) if side in self.bowl_grasps else 0.0
                    targets[side] = body.closure[side] if closing else opened
                body.gripper[side] = value
            n = int(round(he.GRIP_SECONDS * d.slowdown / self.sh.IK_DT))
            start = dict(body.closure)
            for k in range(1, n + 1):
                for side, target in targets.items():
                    body.closure[side] = start[side] + (target - start[side]) * k / n
                body.solve({s: body.engaged[s] for s in targets if body.engaged[s] is not None})
                frames.append(body.joints())
                stances.append(self.stance())
            grip_frames = n
            for side in targets:
                label = body.held[side]
                if label is not None and label not in d.attached and not any(e[3] == label for e in events):
                    events.append((len(frames) - 1, "attach", side, label))
                if targets[side] == 0.0 and body.held[side] is None:
                    self.item[side] = None
        if not frames:
            frames.append(body.joints())
            stances.append(self.stance())
        try:
            self._set_pending(stances, step, frames)
        except ValueError as exc:
            body.restore(saved)
            body.T = saved_T
            body.ik.set_base(saved_T)
            mujoco.mj_kinematics(body.ik.m, body.ik.d)
            if planned_step and not getattr(self, "_skip_step", False):
                self._skip_step = True
                try:
                    return self._move(by_hand, objects, stance_override=stance_override)
                finally:
                    self._skip_step = False
            return None, None, str(exc)
        play_dt = d.frame_interval("gripping" if grip_frames else "moving", events)
        steps = int(math.ceil((arm_frames + grip_frames) * play_dt * ex.CONTROL_HZ)) or 1
        text = ex.accepted_text(steps, grip_frames, bool(goals)) + (" " + "; ".join(notes) + "." if notes else "")
        return frames, events, text

    def crouch_frames(self, height: float, duration_s: float = 2.0, *, pitch: float = 0.0, feet=None):
        """Change pelvis height over planted feet through the normal playback path."""
        from cooke.human.gr1_mobile_base import MAX_CROUCH_M, MAX_PELVIS_PITCH

        self.pending = None
        self.pending_support = None
        if len(self.d.base_names) < 4:
            raise ValueError("This model has no vertical pelvis actuator")
        if not 0 <= pitch <= MAX_PELVIS_PITCH:
            raise ValueError("Requested pelvis pitch is outside the supported hinge range")
        if pitch and len(self.d.base_names) != 5:
            raise ValueError("This model has no pelvis pitch actuator")
        start = self.stance()
        self.d._emit(
            "posture_input",
            preview=feet is not None,
            stance=start.tolist(),
            pelvis_pitch=self.pelvis_pitch(),
            goal_height=height,
            goal_pitch=pitch,
            upper_joints=self.body.joints().tolist(),
            measured_feet=self._measured_feet().tolist(),
            predicted_feet=None if feet is None else {s: np.asarray(p).tolist() for s, p in feet.items()},
        )
        if not self.home[3] - MAX_CROUCH_M <= height <= self.home[3] + 1e-6:
            raise ValueError("Requested pelvis height is outside the supported crouch range")
        goal = start.copy()
        goal[3] = height
        dt = self.d.frame_interval("moving")
        duration_s = max(float(duration_s), 1.875 * abs(height - start[3]) / 0.25)
        count = max(2, int(math.ceil(duration_s / dt)))
        blend = min_jerk(count + 1)[1:]
        stances = start + blend[:, None] * (goal - start)
        pitches = self.pelvis_pitch() + blend * (pitch - self.pelvis_pitch())
        legs = self._planted_legs(stances, pitches, feet=feet)
        frames = [self.body.joints().copy() for _ in stances]
        self._check_path(stances, frames, legs, pitches, payload=True)
        self.pending = (np.array([self.base_q(s, p) for s, p in zip(stances, pitches)]), legs)
        self.set_stance(goal, pitch=pitch)
        self.pending_support = dict(height=height, pitch=pitch, feet=self._measured_feet())
        return frames

    def _planted_legs(self, stances, pitches=None, *, feet=None):
        """Absolute leg poses at each actual pelvis height, with fixed world feet."""
        from cooke.human.human_retarget import FOOT_BODY

        body, ik = self.body, self.body.ik
        saved, transform = ik.d.qpos.copy(), body.T.copy()
        adr = np.array([ik._qadr(n) for n in self.d.leg_names])
        if feet is None:
            feet = {}
            for side in "lr":
                bid = self.d.model.body(FOOT_BODY[side]).id
                position = self.d.frame.point(self.d.data.xpos[bid])
                rotation = self.d.frame.rotation(self.d.data.xmat[bid].reshape(3, 3))
                feet[side] = np.r_[position, math.atan2(rotation[1, 0], rotation[0, 0])]
        out, worst = [], 0.0
        try:
            ik.d.qpos[adr] = self.d.hold_legs
            if pitches is None:
                pitches = np.full(len(stances), self.pelvis_pitch())
            for stance, pitch in zip(stances, pitches):
                ik.set_base(self.pelvis_transform(stance, pitch))
                errors = ik.legs(feet, posture_weight=0.001, max_iterations=50)
                for side, error in errors.items():
                    worst = max(worst, error["position_m"])
                    if (
                        error["position_m"] > 0.005
                        or error["rotation_rad"] > math.radians(3)
                        or not error["within_limits"]
                    ):
                        raise ValueError(f"{side} planted foot IK failed at pelvis z={stance[3]:.3f}: {error}")
                out.append(ik.d.qpos[adr].copy())
        finally:
            ik.d.qpos[:] = saved
            ik.set_base(transform)
            mujoco.mj_kinematics(ik.m, ik.d)
        self.d._emit("planted_feet", maximum_position_error_m=worst, frames=len(out))
        return np.asarray(out)

    def _payload_geometry(self):
        """Current held collision bounds in wrist coordinates and obstacle boxes in H."""
        from cooke.kitchen.props import geom_points

        d = self.d
        payloads, obstacles = [], list(self.fixtures)
        for item, geoms in d.item_geoms.items():
            points = geom_points(d.model, d.data, geoms)
            if not len(points):
                continue
            if item in d.attached:
                side = d.attached[item][0]
                wrist, rotation = d._hand_pose(side)
                payloads.append((item, side, (points - wrist) @ rotation))
            else:
                points = (points - d.frame.base) @ d.frame.R.T + d.frame.offset
                obstacles.append((points.min(axis=0), points.max(axis=0)))
        return payloads, obstacles

    def _check_path(self, stances, frames, legs, pitches=None, *, payload=False):
        """Check the combined trunk, gait and base poses that will be played."""
        ik = self.body.ik
        saved = ik.d.qpos.copy()
        leg_adr = np.array([ik._qadr(n) for n in self.d.leg_names])
        carried, obstacles = self._payload_geometry() if payload else ([], [])
        from cooke.kitchen.props import geom_points

        loose = []
        for item, geoms in self.d.item_geoms.items():
            if item in self.d.attached:
                continue
            points = geom_points(self.d.model, self.d.data, geoms)
            if len(points):
                points = (points - self.d.frame.base) @ self.d.frame.R.T + self.d.frame.offset
                loose.append((item, points.min(0), points.max(0)))
        feet = [g for g in self.stance_geoms if "foot_" in ik.m.body(int(ik.m.geom_bodyid[g])).name]
        try:
            for k, stance in enumerate(stances):
                ik.d.qpos[self.body.qadr] = frames[k]
                ik.d.qpos[leg_adr] = self.d.hold_legs if legs is None else legs[k]
                mujoco.mj_kinematics(ik.m, ik.d)
                pitch = None if pitches is None else pitches[k]
                conflict = {}
                if not self.stance_ok(stance, pitch, detail=conflict):
                    self.d._emit(
                        "posture_collision",
                        waypoint=k,
                        stance=np.asarray(stance).tolist(),
                        pitch=self.pelvis_pitch() if pitch is None else float(pitch),
                        **conflict,
                    )
                    raise ValueError("human body would intersect a fixture along the movement")
                T = self.pelvis_transform(stance, pitch)
                for g in feet if legs is not None else ():
                    rotation = T[:3, :3] @ ik.d.geom_xmat[g].reshape(3, 3)
                    centre = T[:3, :3] @ ik.d.geom_xpos[g] + T[:3, 3] + rotation @ ik.m.geom_aabb[g, :3]
                    extent = np.abs(rotation) @ ik.m.geom_aabb[g, 3:]
                    for item, low, high in loose:
                        if np.all((centre - extent < high - 0.002) & (centre + extent > low + 0.002)):
                            raise ValueError(f"human foot would step on {item} along the movement")
                for item, side, vertices in carried:
                    wrist = ik.m.body(side + "_hand_pitch").id
                    rotation = T[:3, :3] @ ik.d.xmat[wrist].reshape(3, 3)
                    point = T[:3, :3] @ ik.d.xpos[wrist] + T[:3, 3]
                    points = vertices @ rotation.T + point
                    lo, hi = points.min(axis=0), points.max(axis=0)
                    if lo[2] < -0.002 or any(
                        np.all((lo < b_hi - 0.002) & (hi > b_lo + 0.002)) for b_lo, b_hi in obstacles
                    ):
                        raise ValueError(
                            f"carried {item} would intersect the floor or an obstacle during pelvis motion"
                        )
                if abs(stance[3] - self.home[3]) > 1e-4 or abs(self.pelvis_pitch() if pitch is None else pitch) > 1e-4:
                    for g in self.stance_geoms:
                        name = ik.m.body(int(ik.m.geom_bodyid[g])).name
                        if "foot_" in name:
                            continue
                        R = T[:3, :3] @ ik.d.geom_xmat[g].reshape(3, 3)
                        centre = T[:3, :3] @ ik.d.geom_xpos[g] + T[:3, 3] + R @ ik.m.geom_aabb[g, :3]
                        low = centre[2] - (np.abs(R) @ ik.m.geom_aabb[g, 3:])[2]
                        if low < -0.002:
                            raise ValueError(f"human {name} would intersect the floor while crouching")
        finally:
            ik.d.qpos[:] = saved
            mujoco.mj_kinematics(ik.m, ik.d)

    def _set_pending(self, stances: list, step, frames) -> None:
        self.pending = None
        stances = np.asarray(stances, float)
        base = np.array([self.base_q(s) for s in stances])
        legs = None
        moving = len(stances) > 1 and np.max(np.abs(stances - self.stance())) > 1e-4
        if moving:
            self.pending = None
            legs = self._legs(stances)
        self._check_path(stances, frames, legs)
        if step is not None:
            step["footsteps"] = legs is not None
            self.steps.append(dict(t=round(float(self.d.data.time) - (self.d.t0 or 0.0), 2), **step))
            self.d._emit("natural_step", **step)
        self.pending = (base, legs)

    def _legs(self, stances: np.ndarray) -> np.ndarray:
        """Leg joint targets per frame (RoboDojo's footsteps on the solver's GR1, as habit table_service's)."""
        from cooke.human.human_retarget import STAND_DIP, gait

        body, ik = self.body, self.body.ik
        z = float(self.home_T[2, 3])
        if self.support_pose is not None:
            return self._planted_legs(stances)
        feet, _ = gait(stances[:, :3], body.model, self.sh.IK_DT, z)
        for side in ("l", "r"):
            lift = feet[side][:, 2] - feet[side][0, 2]
            feet[side][:, 2] = feet[side][0, 2] + SWING_LIFT_GAIN * np.maximum(lift, 0.0)
        adr = np.array([ik._qadr(n) for n in self.d.leg_names])
        saved, T = ik.d.qpos.copy(), body.T.copy()
        out = []
        try:
            first = None
            for k in range(len(stances)):
                ik.set_base(base_transform(stances[k, 0], stances[k, 1], z - STAND_DIP, stances[k, 2]))
                ik.legs({side: feet[side][k] for side in ("l", "r")})
                q = ik.d.qpos[adr].copy()
                first = q if first is None else first
                out.append(q)
        finally:
            ik.d.qpos[:] = saved
            ik.set_base(T)
            mujoco.mj_kinematics(ik.m, ik.d)
        start = self.legs0
        rel = [start + (q - out[0]) for q in out]
        end_rel = rel[-1] - start
        fade = np.linspace(0.0, 1.0, len(rel))[:, None]
        played = np.asarray(rel) - fade * end_rel
        if getattr(self.d, "assist_foot_spacing", False):
            played, report = assist_foot_spacing(body.model, self.d.leg_names, played)
            self.d.fruit_motion_diagnostics.append(dict(
                phase=getattr(self.d, "phase_name", ""), assisted_foot_spacing=report))
        return played

    def _measured_feet(self):
        return np.array([self.d.data.xpos[self.d.model.body(side + "_foot_roll").id] for side in "lr"])

    def sync_support(self, *, final=False):
        """Reconcile support mode with the actual pose after reset/replay, without moving it."""
        stance, pitch = self.stance(), self.pelvis_pitch()
        neutral = abs(stance[3] - self.home[3]) <= 0.005 and abs(pitch) <= math.radians(3)
        if not neutral:
            self.support_pose = dict(height=stance[3], pitch=pitch, feet=self._measured_feet())
        elif final:
            self.support_pose = None
            self.lock_pelvis(True)
            self.restore_support()

    def restore_support(self):
        """Retire a posture's motion envelope only after measured neutral arrival."""
        if self.support_origin is not None:
            self.d.motion_lean_deg = self.support_origin["lean"]
            self.d.motion_wrist_free = self.support_origin["wrist"]
            self.support_origin = None

    def complete_support(self):
        """Return measured arrival errors, and retire a neutral support goal only on arrival."""
        if self.support_pose is None:
            return True, {}
        goal = self.support_pose
        base = self.d.model.body("base").id
        point = self.d.frame.point(self.d.data.xpos[base])
        rotation = self.d.frame.rotation(self.d.data.xmat[base].reshape(3, 3))
        pitch = math.atan2(-rotation[2, 0], math.hypot(rotation[0, 0], rotation[1, 0]))
        error = dict(
            height_m=abs(point[2] - goal["height"]),
            pitch_rad=abs(pitch - goal["pitch"]),
            feet_m=float(np.linalg.norm(self._measured_feet() - goal["feet"], axis=1).max()),
        )
        arrived = error["height_m"] <= 0.005 and error["feet_m"] <= 0.005 and error["pitch_rad"] <= math.radians(3)
        if arrived and abs(goal["height"] - self.home[3]) < 1e-6 and abs(goal["pitch"]) < 1e-6:
            self.support_pose = None
            self.lock_pelvis(True)
            self.restore_support()
        return arrived, error

    def lock_pelvis(self, locked: bool) -> None:
        """Change the native hinge constraint only at an admitted execution boundary."""
        from .gr1_mobile_base import pelvis_lock

        eq = pelvis_lock(self.d.model)
        if eq is not None:
            self.d.data.eq_active[eq] = bool(locked)

    def on_play(self, n_frames: int) -> None:
        """A move starts playing: its base / leg frames (if they belong to it)."""
        pending, self.pending = self.pending, None
        support, self.pending_support = self.pending_support, None
        if pending is not None and len(pending[0]) == n_frames:
            self.playing = pending
            if support is not None:
                self.support_pose = support
            if pending[0].shape[1] >= 5 and support is not None:
                self.lock_pelvis(False)
            self.from_base = np.asarray(self.d.hold_base, float).copy()
            self.from_legs = np.asarray(self.d.hold_legs, float).copy()
        else:
            self.playing = None

    def advance(self, u: float) -> None:
        """Base and leg targets at play time ``u`` (frames, as _advance interpolates the joint frames)."""
        if self.playing is None:
            return
        base, legs = self.playing
        n = len(base)
        if u >= n:
            self.d.hold_base = base[-1].copy()
            if legs is not None:
                self.d.hold_legs = legs[-1].copy()
            self.playing = None
            return
        k = int(math.floor(max(u, 0.0)))
        s = max(u, 0.0) - k
        a = self.from_base if k == 0 else base[k - 1]
        self.d.hold_base = (1 - s) * a + s * base[k]
        if legs is not None:
            la = self.from_legs if k == 0 else legs[k - 1]
            self.d.hold_legs = (1 - s) * la + s * legs[k]

    def _sway_legs(self) -> np.ndarray | None:
        """Leg joint change for the pelvis SWAY_M to the left over planted feet (the legs absorb it: a weight
        shift, no step), solved once on the solver's GR1 with the soft-knee trick of _legs."""
        from cooke.human.human_retarget import STAND_DIP, gait

        body, ik = self.body, self.body.ik
        z = float(self.home_T[2, 3])
        home = self.home
        shifted = home.copy()
        shifted[:2] += SWAY_M * self.home_T[:2, 1]
        stances = np.array([home, shifted])
        feet, _ = gait(stances[:, :3], body.model, self.sh.IK_DT, z)
        adr = np.array([ik._qadr(n) for n in self.d.leg_names])
        saved, T = ik.d.qpos.copy(), body.T.copy()
        out = []
        try:
            for k, st in enumerate(stances):
                ik.set_base(base_transform(st[0], st[1], z - STAND_DIP, st[2]))
                ik.legs({side: feet[side][0] for side in ("l", "r")})
                out.append(ik.d.qpos[adr].copy())
        finally:
            ik.d.qpos[:] = saved
            ik.set_base(T)
            mujoco.mj_kinematics(ik.m, ik.d)
        return out[1] - out[0]

    def overlay(self, hold: dict) -> None:
        """While the person stands idle (no move playing): a slow side-to-side weight shift of the pelvis over
        planted feet (SWAY_M, period SWAY_PERIOD_S), faded in over SWAY_FADE_IN_S and out within SWAY_FADE_OUT_S
        when a move starts; written on top of the held base and leg targets (the plan is not changed)."""
        if getattr(self.d, "hold_stance", False) or self.support_pose is not None:
            self._sway_env = 0.0
            return
        now = float(self.d.data.time)
        dt = now - getattr(self, "_sway_t", now)
        self._sway_t = now
        idle = self.playing is None and not self.d.frames and self.d.state != "waiting"
        env = getattr(self, "_sway_env", 0.0)
        env = min(1.0, env + dt / SWAY_FADE_IN_S) if idle else max(0.0, env - dt / SWAY_FADE_OUT_S)
        self._sway_env = env
        if env <= 0.0:
            return
        if getattr(self, "_sway_dq", None) is None:
            try:
                self._sway_dq = self._sway_legs()
            except Exception as exc:
                self.d._emit("natural_sway_off", error=f"{type(exc).__name__}: {exc}")
                self._sway_dq = np.zeros(len(self.d.leg_names))
                self._sway_env = 0.0
                return
        phase = 2 * math.pi * (now - (self.d.t0 or 0.0)) / SWAY_PERIOD_S
        u = env * math.sin(phase)
        shifted = self.stance().copy()
        shifted[:2] += u * SWAY_M * self.stance_left()
        if not self.stance_ok(shifted):
            return
        left_world = self.d.frame.R.T @ np.array([*self.stance_left(), 0.0])
        names = self.sh.BASE_JOINTS
        hold[names[0]] = float(hold[names[0]] + u * SWAY_M * left_world[0])
        hold[names[1]] = float(hold[names[1]] + u * SWAY_M * left_world[1])
        for name, dq in zip(self.d.leg_names, self._sway_dq):
            hold[name] = float(hold[name] + u * dq)

    def stance_left(self) -> np.ndarray:
        yaw = float(self.stance()[2])
        return np.array([-math.sin(yaw), math.cos(yaw)])

    def report(self) -> dict:
        return dict(style="natural", steps=self.steps, last_side=self.last_side)


__all__ = [
    "ENV_STYLE",
    "NaturalMotion",
    "STYLES",
    "apply_style",
    "choose_side",
    "grasp_kind",
    "plan_stance",
    "side_frame",
    "style_of",
    "top_frame",
]
