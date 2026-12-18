"""Retarget RoboDojo's recorded Franka partner trajectory onto a human (GR1 + Shadow hands wearing the human avatar).

Runs in the xr-robotics env (MuJoCo, Placo, the avatar bundle); the Isaac side only replays the result.
Steps:

1. Franka FK: RoboDojo's own panda.urdf at the support arm's root pose gives the gripper's grasp point (panda_hand plus
   the 0.1034 m TCP offset), approach axis (hand z) and finger closing axis (hand y) for every waypoint of
   Assets/Traj/RoboDojo/<task>/...pkl.
2. Grasp events: the finger opening closes (attach the object at the end of closing) and reopens (release). The pkl's
   ``aim_label`` names the object of each hold; its width along the closing axis comes from the eval layout (category,
   instance, orientation) and the object's metadata.json bounding box.
3. Pinch: the human hand is GR1's wrist carrying a Shadow hand (gr1_end_effectors, as in teleop --end_effector dex).
   Fingers interpolate from the relaxed pose (closure 0) to a fitted thumb-index-middle pinch (closure 1); for each hold
   the closure whose fingertip-pad gap equals the object's width is chosen, and the fingers close and reopen in step
   with the Franka's fingers (touching when the Franka's gap reaches that width).
4. GR1 IK: the human stands behind the Franka's spot facing the table. Damped least squares over waist (yaw, pitch,
   roll) and the arm on the side of the hold's release point puts the pinch centre on the Franka's grasp point, the
   thumb-to-fingers axis along the Franka's closing axis and the wrist-to-pinch direction along its approach; the idle
   arm relaxes, the head looks at the target, joint speed is capped.
5. FK of every avatar-carrying body (fingers included) -> world poses per waypoint, saved as clip.npz with the holds.

The avatar geometry (body-local textured pieces, Gr1HumanAvatar.mirror_geoms) is exported once per avatar; a bundle
with avatar_dex.npz (every Rocketbox avatar) skins the Shadow fingers, so the human's fingers visibly close.
"""

import json
import pickle
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation

from cooke.human.hand_shapes import HandShapes
from cooke.utils.path_utils import ASSET_PATH

REPO_DIR = Path(__file__).resolve().parents[2]
RD_ASSETS = REPO_DIR / "third_party" / "RoboDojo" / "Assets"
GR1_SCENE = Path(ASSET_PATH) / "fourier" / "gr1_robosuite" / "scene_gr1.xml"
DEFAULT_AVATAR = Path(ASSET_PATH) / "fourier" / "rocketbox" / "Male_Adult_01"
CLIP_VERSION = 12

FRANKA_ROOT_POS = np.array([0.0, 0.6, 0.765])
FRANKA_ROOT_WXYZ = np.array([0.707, 0.0, 0.0, -0.707])
FRANKA_TCP = 0.1034
FRANKA_OPEN = 0.04
FRANKA_OPEN_WIDTH = 0.039

WAIST = ("torso_waist_yaw", "torso_waist_pitch", "torso_waist_roll")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "wrist_yaw", "wrist_roll", "wrist_pitch")
HAND_BODY = {"l": "l_hand_pitch", "r": "r_hand_pitch"}
REST = {
    "l_shoulder_roll": 0.12,
    "r_shoulder_roll": -0.12,
    "l_elbow_pitch": -0.35,
    "r_elbow_pitch": -0.35,
    "l_wrist_yaw": 1.3,
    "r_wrist_yaw": -1.3,
}
SIDE_RANGE = {"l_wrist_yaw": (-0.1, 3.1), "r_wrist_yaw": (-3.1, 0.1)}
HUMAN_RANGE = {
    "wrist_pitch": (-1.2, 1.2),
    "wrist_roll": (-0.45, 0.45),
    "shoulder_yaw": (-1.4, 1.4),
    "elbow_pitch": (-2.6, -0.2),
}
IK_POSITION = 2.0
IK_ORIENTATION = 0.35
IK_POSTURE = np.array([0.10, 0.15, 0.25, 0.012, 0.12, 0.10, 0.008, 0.003, 0.03, 0.03])
IK_STOPS = 0.2
IK_SMOOTH = 0.05
LEG = ("hip_roll", "hip_yaw", "hip_pitch", "knee_pitch", "ankle_pitch", "ankle_roll")
FOOT_BODY = {"l": "l_foot_roll", "r": "r_foot_roll"}
STEP_LENGTH = 0.14
STEP_TURN = 0.35
STEP_LIFT = 0.035
WALK_DIP = 0.04
STAND_DIP = 0.012
RECOVER_ERROR = 0.025
GAZE_MIN_AHEAD = 0.25
FINGER_SPEED = 4.0
OFFSET_SPEED = 0.3
FINGER_TILT_DEG = 55.0

RELAXED = {
    **{f"{f}J{k}": v for f in ("FF", "MF", "RF", "LF") for k, v in ((3, 0.25), (2, 0.35), (1, 0.25))},
    "LFJ5": 0.1,
    **{"THJ5": 0.35, "THJ4": 0.45, "THJ3": 0.0, "THJ2": 0.1, "THJ1": 0.2},
}
PINCH_FINGERS = {
    **{f"{f}J{k}": v for f in ("FF", "MF") for k, v in ((3, 0.9), (2, 0.9), (1, 0.5))},
    **{f"{f}J{k}": v for f in ("RF", "LF") for k, v in ((3, 1.0), (2, 1.2), (1, 0.6))},
    "LFJ5": 0.2,
}
THUMB = ("THJ5", "THJ4", "THJ3", "THJ2", "THJ1")
TIP = 0.024
PAD = 0.006


IK_OBSTACLE = 4.0
OBSTACLE_MARGIN = 0.003
IDLE_RETREAT_SPEED = 0.8
IDLE_TOP_WEIGHT = 40.0
IDLE_RETREAT_SIDE = 0.24
IDLE_RETREAT_BACK = -0.06


@dataclass
class Box:
    """A keep-out box in the RoboDojo world: the table top, a basket's floor or wall."""

    centre: np.ndarray
    R: np.ndarray
    half: np.ndarray

    def distance(self, p: np.ndarray) -> tuple[float, np.ndarray]:
        """Signed distance from world point ``p`` (negative inside) and its gradient (unit, world)."""
        q = self.R.T @ (p - self.centre)
        d = np.abs(q) - self.half
        outside = np.maximum(d, 0.0)
        if outside.any():
            n = outside * np.sign(q)
            norm = float(np.linalg.norm(n))
            return norm, self.R @ (n / norm)
        k = int(np.argmax(d))
        n = np.zeros(3)
        n[k] = np.sign(q[k]) or 1.0
        return float(d[k]), self.R @ n


@dataclass
class Counter(Box):
    """A worktop that is a solid counter down to the box's bottom: its top ``slab`` metres are the worktop, the rest
    is the cabinet under it. A point in the slab leaves through the nearest face, as from a Box; a point under the
    slab leaves only sideways, never up through the slab. As a plain Box, a hand 15 cm under the top and 40 cm in
    from the edge was sent up (its nearest face): the idle arm, lifted forward, went deeper in under the worktop
    (Canapé solo seed 0, 6.0-6.4 s: 9 -> 25 cm)."""

    slab: float = 0.05

    def distance(self, p: np.ndarray) -> tuple[float, np.ndarray]:
        q = self.R.T @ (p - self.centre)
        d = np.abs(q) - self.half
        if np.any(d > 0.0):
            return super().distance(p)
        up = int(np.argmax(np.abs(self.R[2])))
        if p[2] < self.centre[2] + abs(self.R[2, up]) * self.half[up] - self.slab:
            d[up] = -np.inf
        k = int(np.argmax(d))
        n = np.zeros(3)
        n[k] = np.sign(q[k]) or 1.0
        return float(d[k]), self.R @ n

    def top(self) -> float:
        """World height of the worktop's top face."""
        up = int(np.argmax(np.abs(self.R[2])))
        return float(self.centre[2] + abs(self.R[2, up]) * self.half[up])

    def over(self, p: np.ndarray, radius: float = 0.0) -> bool:
        """Whether a sphere at world point ``p`` is over the worktop's footprint (within ``radius`` of it)."""
        q = self.R.T @ (p - self.centre)
        up = int(np.argmax(np.abs(self.R[2])))
        return all(abs(q[k]) <= self.half[k] + radius for k in range(3) if k != up)


class BoxBatch:
    """The keep-out boxes of one solve as arrays, for ``nearest``: the same result as
    ``min((box.distance(p) for box in boxes), key=lambda dn: dn[0])``, bit for bit. A vectorised pass over every box
    only shortlists the boxes within NEAREST_SLACK of the smallest distance; those are then measured with
    ``Box.distance`` itself in the original order, so the chosen box (the first of equals), its distance and its normal
    are the scalar loop's. (docs/runtime_speed.md "Further opportunities": the Python sphere x box loop was ~half of a
    Cleanup person's IK time, 5.7 M ``Box.distance`` calls in 40 simulated seconds, as profiled.) A box with its own
    ``distance`` (a Counter, whose inside distance can be below the plain box formula) is always measured exactly, so
    the result stays the scalar loop's with Canapé's worktop too."""

    def __init__(self, boxes):
        self.boxes = list(boxes)
        self.centre = np.array([b.centre for b in self.boxes], dtype=float)
        self.Rt = np.array([np.asarray(b.R).T for b in self.boxes], dtype=float)
        self.half = np.array([b.half for b in self.boxes], dtype=float)
        self.exact = np.array([type(b).distance is not Box.distance for b in self.boxes], dtype=bool)

    def nearest(self, p: np.ndarray) -> tuple[float, np.ndarray]:
        q = np.einsum("bij,bj->bi", self.Rt, p - self.centre)
        d = np.abs(q) - self.half
        outside = np.maximum(d, 0.0)
        dist = np.where(outside.any(axis=1), np.sqrt((outside * outside).sum(axis=1)), d.max(axis=1))
        best = None
        for i in np.flatnonzero((dist <= dist.min() + NEAREST_SLACK) | self.exact):
            dn = self.boxes[i].distance(p)
            if best is None or dn[0] < best[0]:
                best = dn
        return best

    def nearest_many(self, points) -> list[tuple[float, np.ndarray]]:
        """``nearest`` for every point (rows of ``points``) with one vectorised pass over all points x all boxes."""
        P = np.asarray(points, dtype=float)
        q = np.einsum("bij,sbj->sbi", self.Rt, P[:, None, :] - self.centre[None])
        d = np.abs(q) - self.half[None]
        outside = np.maximum(d, 0.0)
        dist = np.where(outside.any(axis=2), np.sqrt((outside * outside).sum(axis=2)), d.max(axis=2))
        near = (dist <= dist.min(axis=1, keepdims=True) + NEAREST_SLACK) | self.exact[None]
        out = []
        for s, p in enumerate(P):
            best = None
            for i in np.flatnonzero(near[s]):
                dn = self.boxes[i].distance(p)
                if best is None or dn[0] < best[0]:
                    best = dn
            out.append(best)
        return out


NEAREST_SLACK = 1e-9


def hand_spheres(model: mujoco.MjModel, side: str) -> list[tuple[int, np.ndarray, float]]:
    """Spheres (body id, offset in the body frame, radius) covering one hand and its forearm: the fingertips and middle
    phalanges, the thumb, the palm, the wrist and three along the forearm."""
    prefix = f"{side}h_"
    out = []
    for finger in ("ff", "mf", "rf", "lf", "th"):
        out.append((model.body(f"{prefix}{finger}distal").id, np.array([0.0, 0.0, 0.6 * TIP]), 0.010))
        out.append((model.body(f"{prefix}{finger}middle").id, np.zeros(3), 0.010))
    out.append((model.body(f"{prefix}palm").id, np.array([0.0, 0.0, 0.035]), 0.015))
    out.append((model.body(HAND_BODY[side]).id, np.zeros(3), 0.028))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    elbow = model.body(f"{side}_lower_arm_pitch").id
    R, p = data.xmat[elbow].reshape(3, 3), data.xpos[elbow]
    wrist = R.T @ (data.xpos[model.body(HAND_BODY[side]).id] - p)
    for fraction in (0.35, 0.6, 0.85):
        out.append((elbow, wrist * fraction, 0.035))
    return out


@dataclass
class Placement:
    """Human base (GR1 pelvis) in the RoboDojo world: standing on the floor behind the table, facing -y."""

    x: float = 0.0
    y: float = 0.70
    z: float = 1.08
    yaw_deg: float = -90.0

    def transform(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("z", self.yaw_deg, degrees=True).as_matrix()
        T[:3, 3] = (self.x, self.y, self.z)
        return T


def base_transform(x: float, y: float, z: float, yaw: float) -> np.ndarray:
    """World transform of the GR1 pelvis (base) at (x, y, z) turned ``yaw`` rad about world z."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    T[:3, 3] = (x, y, z)
    return T


def gait(base: np.ndarray, model: mujoco.MjModel, dt: float, z: float) -> tuple[dict, np.ndarray]:
    """Footsteps for a pelvis path: world foot targets per waypoint and the pelvis height offset.

    ``base`` is (N, 3) x, y, yaw. Wherever the pelvis travels (more than 3 cm or 0.08 rad over a stretch of motion),
    the feet step after it alternately, leading with the foot on the side it moves toward; each swing goes to that
    foot's place under the pelvis one step ahead (the last two to the final stance), with a lifted arc. Between steps
    a foot stays planted in the world. The pelvis dips WALK_DIP while stepping. Returns ({side: (N, 4) x y z yaw},
    (N,) z offsets).
    """
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    rest = {s: data.xpos[model.body(FOOT_BODY[s]).id].copy() for s in ("l", "r")}

    def nominal(b, side):
        R = Rotation.from_euler("z", b[2]).as_matrix()
        p = R @ rest[side] + np.array([b[0], b[1], z])
        return np.array([p[0], p[1], p[2], b[2]])

    n = len(base)
    feet = {s: np.tile(nominal(base[0], s), (n, 1)) for s in ("l", "r")}
    z_off = np.full(n, -STAND_DIP)
    speed = np.r_[0.0, np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1) + 0.15 * np.abs(np.diff(base[:, 2]))] / dt
    moving = np.flatnonzero(speed > 0.01)
    intervals = []
    if len(moving):
        for run in np.split(moving, np.flatnonzero(np.diff(moving) > int(0.3 / dt)) + 1):
            intervals.append((int(run[0]) - 1 if run[0] else 0, int(run[-1]) + 1))
    current = {s: feet[s][0].copy() for s in ("l", "r")}
    last = 0
    for a, b in intervals:
        b = min(b, n)
        for s in ("l", "r"):
            feet[s][last:a] = current[s]
        last = a
        travel = np.linalg.norm(base[b - 1, :2] - base[a, :2])
        turn = abs(base[b - 1, 2] - base[a, 2])
        if travel < 0.03 and turn < 0.08:
            continue
        k = max(2, int(np.ceil(max(travel / STEP_LENGTH, turn / STEP_TURN))) + 1)
        span = (b - a) / k
        left = Rotation.from_euler("z", base[a, 2]).as_matrix()[:2, 1]
        side = "l" if np.dot(base[b - 1, :2] - base[a, :2], left) >= 0 else "r"
        lead = side
        for j in range(k):
            s0, s1 = a + int(round(j * span)), a + int(round((j + 1) * span))
            reach_ahead = 1.5 if side == lead else 0.5
            ahead = b - 1 if j >= k - 2 else min(b - 1, s1 + int(span * reach_ahead))
            start, goal = current[side].copy(), nominal(base[ahead], side)
            u = np.linspace(0.0, 1.0, max(s1 - s0, 1))
            u = 10 * u**3 - 15 * u**4 + 6 * u**5
            swing = start + (goal - start) * u[:, None]
            swing[:, 2] += STEP_LIFT * np.sin(np.pi * u)
            other = "r" if side == "l" else "l"
            feet[side][s0:s1] = swing
            feet[other][s0:s1] = current[other]
            current[side] = goal
            side = other
        ramp = np.clip(np.minimum(np.arange(b - a), np.arange(b - a)[::-1]) / max(0.25 / dt, 1), 0, 1)
        z_off[a:b] = -STAND_DIP - (WALK_DIP - STAND_DIP) * (3 * ramp**2 - 2 * ramp**3)
        last = b
    for s in ("l", "r"):
        feet[s][last:] = current[s]
    return feet, z_off


@dataclass
class Hold:
    attach: int
    release: int
    label: str
    hand: str
    grasp_point: list
    closing_axis: list
    width: float = 0.04
    closure: float = 0.0
    centre: bool = True
    carry_offset: list | None = None


def gr1_dex_model() -> mujoco.MjModel:
    """Fixed-base GR1 with Shadow hands on both wrists (the teleop's --end_effector dex model)."""
    from cooke.human.gr1_end_effectors import gr1_scene_with_tools

    with gr1_scene_with_tools(str(GR1_SCENE), "dex") as (path, _configs):
        return mujoco.MjModel.from_xml_path(path)


def trajectory_path(task: str, eval_seed: int, layout: int) -> Path:
    """The Franka trajectory RoboDojo replays for this layout (imitate_sorting_sequence: per eval seed and layout)."""
    per_layout = RD_ASSETS / "Traj" / "RoboDojo" / task / str(eval_seed) / f"{layout}.pkl"
    if per_layout.is_file():
        return per_layout
    raise FileNotFoundError(
        f"{per_layout} not found. Only imitate_sorting_sequence stores one trajectory per layout; make_kong picks "
        "Traj/RoboDojo/make_kong/{0..3}.pkl at run time from the pushed tile and is not supported yet."
    )


def load_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    data = pickle.loads(path.read_bytes())
    steps = [step for segment in data["joint_path"] for step in segment]
    q = np.array([s["support_arm0_joint_state"]["position"] for s in steps], dtype=np.float64)
    width = np.array([s["support_ee0_joint_state"]["position"][0] for s in steps], dtype=np.float64)
    return q, width, data


def franka_grasp_path(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World grasp point (N, 3) and hand rotation (N, 3, 3) of the support Franka for joint positions q (N, 7)."""
    import placo

    urdf = (RD_ASSETS / "Robots" / "franka" / "panda.urdf").read_text()
    urdf = re.sub(r"<(visual|collision)\b.*?</\1>", "", urdf, flags=re.S)
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "robot.urdf").write_text(urdf)
        robot = placo.RobotWrapper(str(Path(folder) / "robot.urdf"), placo.Flags.ignore_collisions)
    T_base = np.eye(4)
    T_base[:3, :3] = Rotation.from_quat(np.roll(FRANKA_ROOT_WXYZ, -1)).as_matrix()
    T_base[:3, 3] = FRANKA_ROOT_POS
    points, rotations = np.zeros((len(q), 3)), np.zeros((len(q), 3, 3))
    for i, joints in enumerate(q):
        for k, value in enumerate(joints):
            robot.set_joint(f"panda_joint{k + 1}", value)
        robot.update_kinematics()
        T = T_base @ robot.get_T_world_frame("panda_hand")
        rotations[i] = T[:3, :3]
        points[i] = T[:3, 3] + T[:3, :3] @ [0.0, 0.0, FRANKA_TCP]
    return points, rotations


def grasp_events(width: np.ndarray, labels: list[str]) -> list[tuple[int, int, str]]:
    """(attach, release, label) per closing of the gripper: attach once closing ends, release when it reopens."""
    closed = width < FRANKA_OPEN_WIDTH
    edges = np.flatnonzero(np.diff(closed.astype(np.int8)))
    events = []
    for k in range(0, len(edges) - 1, 2):
        start, opens = edges[k] + 1, edges[k + 1] + 1
        attach = start + int(np.argmin(width[start:opens]))
        label = labels[len(events)] if len(events) < len(labels) else None
        events.append((attach, opens, label))
    return events


def object_width(task: str, eval_seed: int, layout: int, label: str, axis_world: np.ndarray) -> float | None:
    """Extent of a layout object's bounding box along a world axis (resting orientation from the eval layout)."""
    path = RD_ASSETS / "Eval_Layout" / "RoboDojo" / "arx_x5" / str(eval_seed) / f"{task}_{layout}.json"
    records = json.loads(path.read_text())
    for kind in ("Rigid", "Geometry", "Dynamic"):
        for category, entries in (records.get(kind) or {}).items():
            for entry in entries if isinstance(entries, list) else [entries]:
                if not isinstance(entry, dict) or entry.get("label") != label:
                    continue
                folder = RD_ASSETS / "Object" / "RoboDojo" / kind / category / f"{int(entry['category_idx']):05d}"
                meta = json.loads((folder / "metadata.json").read_text())
                geometry = meta["geometry"] if isinstance(meta["geometry"], dict) else json.loads(meta["geometry"])
                corners = np.asarray(
                    geometry.get("hull_points") or geometry["aligned_bbox"]["vertices"], dtype=np.float64
                )
                corners *= np.asarray(entry.get("scale") or [1.0, 1.0, 1.0])
                w, x, y, z = entry.get("default_ori") or [1.0, 0.0, 0.0, 0.0]
                world = Rotation.from_quat([x, y, z, w]).apply(corners)
                along = world @ (axis_world / np.linalg.norm(axis_world))
                return float(along.max() - along.min())
    return None


class PinchHand:
    """One Shadow hand: finger joint values per closure, and the pinch geometry in the wrist frame."""

    def __init__(self, model: mujoco.MjModel, side: str, samples: int = 101):
        self.m, self.side = model, side
        self.prefix = "lh_" if side == "l" else "rh_"
        self.d = mujoco.MjData(model)
        self.wrist = model.body(HAND_BODY[side]).id
        self.names = list(RELAXED)
        self.qadr = np.array([model.jnt_qposadr[model.joint(self.prefix + j).id] for j in self.names])
        self.open = np.array([RELAXED[j] for j in self.names])
        self.pinch = np.array([PINCH_FINGERS.get(j, RELAXED[j]) for j in self.names])
        self._fit_thumb()
        self.c = np.linspace(0.0, 1.0, samples)
        rows = [self._geometry(c) for c in self.c]
        self.gap, self.center, self.opposition, self.reach = (np.array(x) for x in zip(*rows))

    def joints(self, closure: float) -> np.ndarray:
        return self.open + float(np.clip(closure, 0.0, 1.0)) * (self.pinch - self.open)

    def _tip(self, name: str) -> np.ndarray:
        b = self.m.body(self.prefix + name).id
        return self.d.xpos[b] + self.d.xmat[b].reshape(3, 3)[:, 2] * TIP

    def _tips(self, q: np.ndarray):
        self.d.qpos[:] = 0.0
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self._tip("thdistal"), (self._tip("ffdistal") + self._tip("mfdistal")) / 2

    def _fit_thumb(self) -> None:
        """Thumb joints that bring the thumb tip onto the index/middle tips of the pinch pose."""
        thumb = [self.names.index(j) for j in THUMB]
        bounds = [tuple(self.m.jnt_range[self.m.joint(self.prefix + j).id]) for j in THUMB]

        def cost(x):
            q = self.pinch.copy()
            q[thumb] = x
            thumb_tip, finger_tip = self._tips(q)
            return float(np.sum((thumb_tip - finger_tip) ** 2))

        starts = [(0.5, 1.0, 0.0, 0.3, 0.3), (1.0, 1.2, 0.0, 0.5, 0.5), (-0.5, 1.0, 0.0, 0.3, 0.3)]
        best = min((minimize(cost, x0, bounds=bounds, method="L-BFGS-B") for x0 in starts), key=lambda r: r.fun)
        self.pinch[thumb] = best.x
        self.pinch_residual = float(np.sqrt(best.fun))

    def _geometry(self, closure: float):
        """Pad gap, pinch centre, thumb->fingers unit axis and wrist->centre unit direction (wrist frame)."""
        thumb_tip, finger_tip = self._tips(self.joints(closure))
        R, p = self.d.xmat[self.wrist].reshape(3, 3), self.d.xpos[self.wrist]
        center = R.T @ ((thumb_tip + finger_tip) / 2 - p)
        axis = R.T @ (finger_tip - thumb_tip)
        gap = float(np.linalg.norm(axis)) - 2 * PAD
        return gap, center, axis / max(np.linalg.norm(axis), 1e-9), center / max(np.linalg.norm(center), 1e-9)

    def closure_for(self, width: float) -> float:
        """Least closure whose pad gap is at most the object width (fully open if it is wider than the open hand)."""
        index = int(np.argmax(self.gap <= width)) if np.any(self.gap <= width) else len(self.c) - 1
        if self.gap[0] <= width:
            return 0.0
        return float(self.c[index])

    def at(self, closure: float):
        k = int(round(float(np.clip(closure, 0.0, 1.0)) * (len(self.c) - 1)))
        return self.center[k], self.opposition[k], self.reach[k]


def _frame(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    e1 = primary / np.linalg.norm(primary)
    e2 = secondary - np.dot(secondary, e1) * e1
    e2 /= max(np.linalg.norm(e2), 1e-9)
    return np.column_stack([e1, e2, np.cross(e1, e2)])


class Gr1Ik:
    """Least-squares IK on GR1's waist and one arm at a time, with human posture preferences and a joint speed cap."""

    def __init__(self, model: mujoco.MjModel, placement: Placement, dt: float, max_speed: float = 2.5):
        self.m, self.d = model, mujoco.MjData(model)
        self.T_world_base = placement.transform()
        self.R_wb, self.t_wb = self.T_world_base[:3, :3], self.T_world_base[:3, 3]
        self.max_speed = float(max_speed)
        self.max_step = self.max_speed * dt
        self.step_limited = False
        self.settle_limit = 0
        self.rest = np.zeros(model.nq)
        for name, value in REST.items():
            self.rest[self._qadr(name)] = value
        self.d.qpos[:] = self.rest
        self.chains = {side: [*WAIST, *(f"{side}_{j}" for j in ARM)] for side in ("l", "r")}
        self.head = ("head_yaw", "head_pitch")
        self.hands = {side: PinchHand(model, side) for side in ("l", "r")}
        self.shapes = {side: HandShapes(model, side) for side in ("l", "r")}
        self.spheres = {side: hand_spheres(model, side) for side in ("l", "r")}
        self.obstacles: list[Box] = []
        self.idle_keep_out = False
        self.trunk_keep_out = None
        for side in ("l", "r"):
            self.set_fingers(side, 0.0)

    def _qadr(self, name: str) -> int:
        return int(self.m.jnt_qposadr[self.m.joint(name).id])

    def set_base(self, T_world_base: np.ndarray) -> None:
        """Move the pelvis (a mobile human): targets and output poses are taken relative to this from now on."""
        self.T_world_base = T_world_base
        self.R_wb, self.t_wb = T_world_base[:3, :3], T_world_base[:3, 3]

    def legs(self, feet: dict, *, posture_weight: float = 0.01, max_iterations: int = 20) -> dict:
        """Put each foot (ankle) on its world target {side: (x, y, z, yaw)}, sole flat: 6-joint least squares per leg."""
        errors = {}
        for side, target in feet.items():
            names = [f"{side}_leg_{j}" for j in LEG]
            qa = np.array([self._qadr(n) for n in names])
            da = np.array([self._dadr(n) for n in names])
            lo, hi = self._limits(names)
            lo[3] = max(
                lo[3], 0.08
            )
            body = self.m.body(FOOT_BODY[side]).id
            p = self.R_wb.T @ (np.asarray(target[:3]) - self.t_wb)
            R_t = self.R_wb.T @ Rotation.from_euler("z", target[3]).as_matrix()
            q0 = self.d.qpos[qa].copy()

            def residual(q):
                self.d.qpos[qa] = q
                mujoco.mj_kinematics(self.m, self.d)
                R = self.d.xmat[body].reshape(3, 3)
                rot = Rotation.from_matrix(R @ R_t.T).as_rotvec()
                return np.concatenate([self.d.xpos[body] - p, 0.2 * rot, posture_weight * q])

            def jacobian(q):
                self.d.qpos[qa] = q
                mujoco.mj_kinematics(self.m, self.d)
                mujoco.mj_comPos(self.m, self.d)
                jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
                mujoco.mj_jac(self.m, self.d, jp, jr, self.d.xpos[body], body)
                return np.vstack([jp[:, da], 0.2 * jr[:, da], posture_weight * np.eye(len(qa))])

            fit = least_squares(residual, np.clip(q0, lo, hi), jac=jacobian, bounds=(lo, hi), max_nfev=max_iterations)
            self.d.qpos[qa] = fit.x
            mujoco.mj_kinematics(self.m, self.d)
            errors[side] = dict(
                position_m=float(np.linalg.norm(self.d.xpos[body] - p)),
                rotation_rad=float(Rotation.from_matrix(self.d.xmat[body].reshape(3, 3) @ R_t.T).magnitude()),
                within_limits=bool(np.all(fit.x >= lo - 1e-9) and np.all(fit.x <= hi + 1e-9)),
                at_limits=[name for name, q, a, b in zip(names, fit.x, lo, hi) if min(q - a, b - q) < 1e-4],
            )
        mujoco.mj_kinematics(self.m, self.d)
        return errors

    def _dadr(self, name: str) -> int:
        return int(self.m.jnt_dofadr[self.m.joint(name).id])

    def _limits(self, names):
        """GR1's ranges, narrowed to a human's for the shoulder rotation, elbow and wrist (HUMAN_RANGE)."""
        ids = [self.m.joint(n).id for n in names]
        lo, hi = self.m.jnt_range[ids, 0].copy(), self.m.jnt_range[ids, 1].copy()
        for k, name in enumerate(names):
            human = SIDE_RANGE.get(name) or (HUMAN_RANGE.get(name[2:]) if name[:2] in ("l_", "r_") else None)
            if human is not None:
                lo[k], hi[k] = max(lo[k], human[0]), min(hi[k], human[1])
            extra = getattr(self, "extra_joint_limits", {}).get(name)
            if extra is not None:
                lo[k], hi[k] = max(lo[k], extra[0]), min(hi[k], extra[1])
                if lo[k] >= hi[k]:
                    raise ValueError(f"empty additional IK range for {name}")
        return lo, hi

    def set_fingers(self, side: str, closure) -> None:
        """A pinch closure (float), or a full finger pose in HandShapes order (array)."""
        if np.ndim(closure):
            self.d.qpos[self.shapes[side].qadr] = closure
        else:
            self.d.qpos[self.shapes[side].qadr] = self.finger_vector(side, closure)

    def finger_vector(self, side: str, closure: float) -> np.ndarray:
        hand = self.hands[side]
        return self.shapes[side].from_pinch(hand.names, hand.joints(closure))

    def point(self, side: str, offset: np.ndarray) -> np.ndarray:
        body = self.m.body(HAND_BODY[side]).id
        return self.d.xpos[body] + self.d.xmat[body].reshape(3, 3) @ offset

    def step(
        self, side, target_world, R_target_world, offset, closure, also=None, *, required_rotations=(), accuracy=None
    ) -> None:
        """One waypoint: the active arm + waist put ``offset`` (wrist frame) on the target, wrist toward R_target.

        A bounded least-squares pose per waypoint, warm-started from the last: the pinch point dominates, the wrist
        orientation is a soft preference unless its side is in ``required_rotations``. Explicit rotations are
        compared with position at their respective tolerances. A person's posture preferences are weighted terms: an upright, square trunk that bends forward
        before it twists, and arm joints away from their stops. Joint limits are bounds of the solve (HUMAN_RANGE).
        If that warm start stays far off (a local minimum against the stops) the rest posture is tried as a seed too.
        The joint speed cap then turns any jump into a quick, visible re-posture.
        ``also`` = (side, target, R_target, offset, closure) of the other hand when both work at once: one solve over
        the trunk and both arms, so the trunk serves both hands; otherwise the free arm relaxes toward rest.
        ``accuracy`` maps hands to position_m/rotation_rad tolerances. Goal costs
        and seed acceptance use these units; posture and joint bounds stay intact.
        """
        tasks = [(side, target_world, R_target_world, offset)] + ([also[:4]] if also is not None else [])
        accuracy = accuracy or {}
        position_tolerances = [accuracy.get(t[0], {}).get("position_m", RECOVER_ERROR) for t in tasks]
        rotation_tolerances = [accuracy.get(t[0], {}).get("rotation_rad", np.radians(5)) for t in tasks]
        position_weights = [IK_POSITION * RECOVER_ERROR / tol for tol in position_tolerances]
        names = [*WAIST] + [f"{t[0]}_{j}" for t in tasks for j in ARM]
        posture_weights = np.concatenate([IK_POSTURE] + [IK_POSTURE[len(WAIST) :]] * (len(tasks) - 1))
        qa = np.array([self._qadr(n) for n in names])
        da = np.array([self._dadr(n) for n in names])
        lo, hi = self._limits(names)
        goals = [
            (self.m.body(HAND_BODY[s]).id, self.R_wb.T @ (t - self.t_wb), self.R_wb.T @ R, np.asarray(o))
            for s, t, R, o in tasks
        ]
        target = goals[0][1]
        q_start = self.d.qpos[qa].copy()
        rest = np.clip(self.rest[qa], lo, hi)
        mid, span = (lo + hi) / 2, np.maximum(hi - lo, 1e-6)
        w_rot = [IK_ORIENTATION]
        required = set(required_rotations)

        def rotation_weight(k):
            if tasks[k][0] in required:
                return max(w_rot[0], position_weights[k] * position_tolerances[k] / rotation_tolerances[k])
            return w_rot[0]

        spheres = [sp for t in tasks for sp in self.spheres[t[0]]] if self.obstacles else []
        trunk = getattr(self, "trunk_keep_out", None)
        if spheres and also is None and getattr(self, "idle_keep_out", False) and (trunk is None or trunk):
            spheres += self.spheres["r" if side == "l" else "l"]
        boxes = BoxBatch(self.obstacles) if self.obstacles else None

        pose_q = None
        clearance_value = None

        def update_pose(q):
            nonlocal pose_q, clearance_value
            if pose_q is None or not np.array_equal(q, pose_q):
                self.d.qpos[qa] = q
                mujoco.mj_kinematics(self.m, self.d)
                pose_q = q.copy()
                clearance_value = None

        def clearance():
            """Per sphere: how far it sinks into the nearest keep-out box, and that box's outward normal (base)."""
            nonlocal clearance_value
            if clearance_value is not None:
                return clearance_value
            bases = []
            for body, offset, radius in spheres:
                R = self.d.xmat[body].reshape(3, 3)
                bases.append(self.d.xpos[body] + R @ offset)
            nearest = boxes.nearest_many([self.R_wb @ p_base + self.t_wb for p_base in bases])
            out = [(max(radius + OBSTACLE_MARGIN - d, 0.0), self.R_wb.T @ n, body, p_base)
                   for (body, _, radius), p_base, (d, n) in zip(spheres, bases, nearest)]  # fmt: skip
            clearance_value = out
            return out

        def residual(q):
            update_pose(q)
            rows = []
            for k, (body, goal, R_goal, off) in enumerate(goals):
                R = self.d.xmat[body].reshape(3, 3)
                rows.append(position_weights[k] * (self.d.xpos[body] + R @ off - goal))
                rows.append(rotation_weight(k) * Rotation.from_matrix(R @ R_goal.T).as_rotvec())
            stops = np.maximum(np.abs(q - mid) / (span / 2) - 0.7, 0.0) * np.sign(q - mid)
            keep_out = [IK_OBSTACLE * np.array([c[0] for c in clearance()])] if spheres else []
            return np.concatenate(
                rows + keep_out + [posture_weights * (q - rest), IK_STOPS * stops, IK_SMOOTH * (q - q_start)]
            )

        def jacobian(q):
            update_pose(q)
            mujoco.mj_comPos(self.m, self.d)
            rows = []
            for k, (body, _, _, off) in enumerate(goals):
                R = self.d.xmat[body].reshape(3, 3)
                jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
                mujoco.mj_jac(self.m, self.d, jp, jr, self.d.xpos[body] + R @ off, body)
                rows += [position_weights[k] * jp[:, da], rotation_weight(k) * jr[:, da]]
            if spheres:
                block = np.zeros((len(spheres), len(qa)))
                for k, (depth, n, body, p_base) in enumerate(clearance()):
                    if depth > 0.0:
                        jp = np.zeros((3, self.m.nv))
                        mujoco.mj_jac(self.m, self.d, jp, None, p_base, body)
                        block[k] = -IK_OBSTACLE * n @ jp[:, da]
                rows.append(block)
            inside = np.abs(q - mid) / (span / 2) > 0.7
            return np.vstack(
                rows + [np.diag(posture_weights), np.diag(IK_STOPS * inside / (span / 2)), IK_SMOOTH * np.eye(len(qa))]
            )

        def position_error(fun):
            return max(np.linalg.norm(fun[6 * k : 6 * k + 3]) / position_weights[k] for k in range(len(goals)))

        def pose_error(fun):
            errors = [
                np.linalg.norm(fun[6 * k : 6 * k + 3]) / position_weights[k] / position_tolerances[k]
                for k in range(len(goals))
            ]
            for k, task in enumerate(tasks):
                if task[0] in required:
                    errors.append(
                        np.linalg.norm(fun[6 * k + 3 : 6 * k + 6]) / rotation_weight(k) / rotation_tolerances[k]
                    )
            return max(errors)

        best, best_error = None, np.inf
        seeds = ((1.0, q_start), (1.0, rest))
        if not required:
            seeds += ((0.25, q_start), (0.25, rest))
        for weight, seed in seeds:
            w_rot[0] = IK_ORIENTATION * weight
            fit = least_squares(residual, np.clip(seed, lo, hi), jac=jacobian, bounds=(lo, hi), max_nfev=30)
            error = pose_error(fit.fun) if required or accuracy else position_error(fit.fun)
            if error < best_error - (1e-9 if required or accuracy else getattr(self, "recover_improvement_m", 0.003)):
                best, best_error = fit, error
            if best_error < (1.0 if required or accuracy else getattr(self, "recover_error_m", RECOVER_ERROR)):
                break
        self.step_limited = bool(np.any(np.abs(best.x - q_start) > self.max_step + 1e-9))
        self.settle_limit = int(np.ceil(np.max(hi - lo) / self.max_step))
        self.d.qpos[qa] = q_start + np.clip(best.x - q_start, -self.max_step, self.max_step)
        self.set_fingers(side, closure)
        if also is not None:
            self.set_fingers(also[0], also[4])
        else:
            idle = "r" if side == "l" else "l"
            qi = np.array([self._qadr(f"{idle}_{j}") for j in ARM])
            before = self._hand_points(idle)
            if self._over_top(before):
                self._idle_hand_around_top(idle)
            else:
                q_before = self.d.qpos[qi].copy()
                self.d.qpos[qi] += np.clip(self.rest[qi] - self.d.qpos[qi], -self.max_step, self.max_step)
                if self._enters_top(before, self._hand_points(idle)):
                    self.d.qpos[qi] = q_before
                    self._idle_hand_around_top(idle)
            self.set_fingers(idle, 0.0)
            self._keep_idle_clear(idle)
        self._look_at(target)
        mujoco.mj_kinematics(self.m, self.d)

    def _solid_tops(self) -> list:
        """Canapé's solid worktop (opt-in through ``idle_keep_out``): the counters whose top a hand may not pass."""
        if not (self.obstacles and getattr(self, "idle_keep_out", False)):
            return []
        return [b for b in self.obstacles if isinstance(b, Counter)]

    def _hand_points(self, side: str) -> list[tuple[np.ndarray, float]]:
        """World centre and radius of the hand's spheres (10 finger spheres, the palm, the wrist; not the forearm)."""
        if not self._solid_tops():
            return []
        mujoco.mj_kinematics(self.m, self.d)
        return [
            (self.R_wb @ (self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ o) + self.t_wb, r)
            for b, o, r in self.spheres[side][:12]
        ]

    def _over_top(self, points) -> bool:
        """Whether a hand sphere is over a solid worktop's footprint, in or above its top slab."""
        return any(b.over(p) and p[2] + r > b.top() - b.slab for b in self._solid_tops() for p, r in points)

    def _enters_top(self, before, after) -> bool:
        """Whether a step of the free arm takes a hand sphere into a solid worktop's top slab, or from over the top to
        under it in one step (a 0.1 s step can carry a hand past the 5 cm slab)."""
        for b in self._solid_tops():
            top, bottom = b.top(), b.top() - b.slab
            for (p, r), (q, _) in zip(before, after):
                if not b.over(q):
                    continue
                in_slab = q[2] - r < top and q[2] + r > bottom
                was_in_or_over = b.over(p) and p[2] + r > bottom
                dropped_through = b.over(p) and p[2] - r >= top - 0.005 and q[2] + r < top
                came_over = not b.over(p) and q[2] + r > bottom
                rising_out = was_in_or_over and p[2] - r < top and q[2] >= p[2]
                if (in_slab and not rising_out) or dropped_through or came_over:
                    return True
        return False

    def _idle_hand_around_top(self, side: str) -> None:
        """Canapé's solid worktop: the free hand goes around the top instead of through it.

        When the next task switches hands, the hand that just placed is over a plate, 15-41 cm in from the edge, and
        relaxing toward rest in joint space dropped it straight down: one 0.1 s step took it through the 5 cm top
        (Solo 1.5 seed 0 at 40.2 and 98.0 s, Pair 1.5 seed 0 at 38.1 s), the commanded pose itself in the table. A
        relaxing step that would put a hand sphere into the top (or past it) is replaced by this one: over the top, the
        palm moves level toward the hip on its side, high enough to keep the hand over the top; off the footprint, it
        goes straight down beside it. The joint relaxing resumes as soon as its step stays clear of the top."""
        tops = self._solid_tops()
        if not tops:
            return
        spheres = self.spheres[side]
        mujoco.mj_kinematics(self.m, self.d)

        def world(body, offset):
            return self.R_wb @ (self.d.xpos[body] + self.d.xmat[body].reshape(3, 3) @ offset) + self.t_wb

        over0 = [
            any(b.over(world(body, o)) and world(body, o)[2] + r > b.top() - b.slab for b in tops)
            for body, o, r in spheres
        ]
        palm_body, palm_offset, _ = spheres[10]
        p0 = world(palm_body, palm_offset)
        reach = IDLE_RETREAT_SPEED * self.max_step / max(self.max_speed, 1e-9)
        goal = p0.copy()
        if any(over0[:12]):
            lateral = IDLE_RETREAT_SIDE * (1.0 if side == "l" else -1.0)
            away = self.t_wb + self.R_wb @ np.array([IDLE_RETREAT_BACK, lateral, 0.0]) - p0
            away[2] = 0.0
            norm = float(np.linalg.norm(away))
            if norm > 1e-6:
                goal += away / norm * min(reach, norm)
            needs = [b.top() + r + 0.01 - world(body, o)[2] for k, (body, o, r) in enumerate(spheres) if over0[k]
                     for b in tops]
            lift = max(needs or [0.0])
            goal[2] += min(max(lift, 0.0), reach)
        else:
            goal[2] -= reach
        goal_base = self.R_wb.T @ (goal - self.t_wb)
        up_base = self.R_wb.T @ np.array([0.0, 0.0, 1.0])
        names = [f"{side}_{j}" for j in ARM]
        qa = np.array([self._qadr(n) for n in names])
        da = np.array([self._dadr(n) for n in names])
        lo, hi = self._limits(names)
        q_start, rest = self.d.qpos[qa].copy(), np.clip(self.rest[qa], lo, hi)

        def point(body, offset):
            return self.d.xpos[body] + self.d.xmat[body].reshape(3, 3) @ offset

        def sinks():
            out = []
            for k, (body, offset, radius) in enumerate(spheres):
                p = world(body, offset)
                if over0[k]:
                    floors = [b.top() + radius + OBSTACLE_MARGIN - p[2] for b in tops if b.over(p, radius)]
                    out.append((max(floors or [0.0]), up_base, body, point(body, offset)))
                else:
                    d, n = min((b.distance(p) for b in tops), key=lambda dn: dn[0])
                    out.append((radius + OBSTACLE_MARGIN - d, self.R_wb.T @ n, body, point(body, offset)))
            return [(max(s, 0.0), n, body, pb) for s, n, body, pb in out]

        def residual(q):
            self.d.qpos[qa] = q
            mujoco.mj_kinematics(self.m, self.d)
            return np.concatenate([
                10.0 * (point(palm_body, palm_offset) - goal_base),
                IDLE_TOP_WEIGHT * np.array([s[0] for s in sinks()]),
                0.05 * (q - rest),
            ])

        def jacobian(q):
            self.d.qpos[qa] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            jp = np.zeros((3, self.m.nv))
            mujoco.mj_jac(self.m, self.d, jp, None, point(palm_body, palm_offset), palm_body)
            block = np.zeros((len(spheres), len(qa)))
            for k, (sink, n, body, p_base) in enumerate(sinks()):
                if sink > 0.0:
                    js = np.zeros((3, self.m.nv))
                    mujoco.mj_jac(self.m, self.d, js, None, p_base, body)
                    block[k] = -IDLE_TOP_WEIGHT * n @ js[:, da]
            return np.vstack([10.0 * jp[:, da], block, 0.05 * np.eye(len(qa))])

        def sunk():
            return any(
                over0[k] and b.over(world(body, o)) and world(body, o)[2] - r < b.top() - 0.005
                for k, (body, o, r) in enumerate(spheres)
                for b in tops
            )

        fit = least_squares(residual, np.clip(q_start, lo, hi), jac=jacobian, bounds=(lo, hi), max_nfev=15)
        step = fit.x - q_start
        scale = min(1.0, self.max_step / max(float(np.max(np.abs(step))), 1e-12))
        for _ in range(5):
            self.d.qpos[qa] = q_start + scale * step
            mujoco.mj_kinematics(self.m, self.d)
            if not sunk():
                break
            scale *= 0.5
        else:
            self.d.qpos[qa] = q_start
            mujoco.mj_kinematics(self.m, self.d)

    def _keep_idle_clear(self, side: str) -> None:
        """The relaxed free arm, hanging, may swing into the table when the trunk turns its side to it: bring it out
        (keep-out spheres, else as near rest as possible), at the joint speed cap."""
        if not self.obstacles:
            return
        mujoco.mj_kinematics(self.m, self.d)
        spheres = self.spheres[side]
        boxes = BoxBatch(self.obstacles)

        def sinks():
            out = []
            for body, offset, radius in spheres:
                R = self.d.xmat[body].reshape(3, 3)
                p_base = self.d.xpos[body] + R @ offset
                d, n = boxes.nearest(self.R_wb @ p_base + self.t_wb)
                out.append((max(radius + OBSTACLE_MARGIN - d, 0.0), self.R_wb.T @ n, body, p_base))
            return out

        if max(c[0] for c in sinks()) <= 0.0:
            return
        names = [f"{side}_{j}" for j in ARM]
        qa = np.array([self._qadr(n) for n in names])
        da = np.array([self._dadr(n) for n in names])
        lo, hi = self._limits(names)
        q_start, rest = self.d.qpos[qa].copy(), np.clip(self.rest[qa], *self._limits(names))

        def residual(q):
            self.d.qpos[qa] = q
            mujoco.mj_kinematics(self.m, self.d)
            return np.concatenate([IK_OBSTACLE * np.array([c[0] for c in sinks()]), 0.1 * (q - rest)])

        def jacobian(q):
            self.d.qpos[qa] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            block = np.zeros((len(spheres), len(qa)))
            for k, (depth, n, body, p_base) in enumerate(sinks()):
                if depth > 0.0:
                    jp = np.zeros((3, self.m.nv))
                    mujoco.mj_jac(self.m, self.d, jp, None, p_base, body)
                    block[k] = -IK_OBSTACLE * n @ jp[:, da]
            return np.vstack([block, 0.1 * np.eye(len(qa))])

        fit = least_squares(residual, np.clip(q_start, lo, hi), jac=jacobian, bounds=(lo, hi), max_nfev=15)
        self.d.qpos[qa] = q_start + np.clip(fit.x - q_start, -self.max_step, self.max_step)

    def _look_at(self, target_base: np.ndarray) -> None:
        """Head yaw/pitch toward the hand target (numeric 2-DoF Gauss-Newton on the gaze direction). A target beside or
        behind the body (a hand going back to rest) is not watched: the eyes stay on the worktop ahead."""
        if target_base[0] < GAZE_MIN_AHEAD:
            target_base = np.array([0.45, 0.25 * float(target_base[1]), -0.1])
        qa = np.array([self._qadr(n) for n in self.head])
        lo, hi = self._limits(self.head)
        head = self.m.body("head_pitch").id

        def gaze_error(q):
            self.d.qpos[qa] = q
            mujoco.mj_kinematics(self.m, self.d)
            R = self.d.xmat[head].reshape(3, 3)
            direction = target_base - self.d.xpos[head]
            direction /= max(np.linalg.norm(direction), 1e-9)
            return np.cross(R[:, 0], direction)

        q = self.d.qpos[qa].copy()
        for _ in range(2):
            e = gaze_error(q)
            J = np.column_stack([(gaze_error(q + np.eye(2)[k] * 1e-4) - e) / 1e-4 for k in range(2)])
            q = np.clip(q - np.linalg.lstsq(J, e, rcond=None)[0] * 0.5, lo, hi)
        q0 = self.d.qpos[qa].copy()
        self.d.qpos[qa] = q0 + np.clip(q - q0, -self.max_step, self.max_step)

    def body_world_poses(self, body_ids: list[int]) -> np.ndarray:
        """(B, 7) x y z qw qx qy qz of the given bodies in the RoboDojo world."""
        out = np.zeros((len(body_ids), 7))
        R_base = Rotation.from_matrix(self.R_wb)
        for k, b in enumerate(body_ids):
            out[k, :3] = self.R_wb @ self.d.xpos[b] + self.t_wb
            quat = (R_base * Rotation.from_quat(np.roll(self.d.xquat[b], -1))).as_quat()
            out[k, 3:] = np.roll(quat, 1)
        return out


AVATAR_EXPORT = 4


def forearm_twist(model: mujoco.MjModel, side: str) -> dict:
    """How a forearm piece (rigid on ``<side>_lower_arm_pitch``) follows GR1's forearm roll, in that body's frame.

    GR1 rolls the forearm (pronation) with ``<side>_wrist_yaw`` at the elbow end of the forearm, but the avatar's
    forearm mesh hangs on the elbow body, so a rigid piece shows the whole roll as a twist at the wrist. Each vertex
    instead turns by the roll times its fraction of the way from the roll joint to the wrist (HumanPartner applies it).
    """
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    parent = model.body(f"{side}_lower_arm_pitch").id
    R, p = data.xmat[parent].reshape(3, 3), data.xpos[parent]
    joint = model.joint(f"{side}_wrist_yaw").id
    anchor = R.T @ (data.xanchor[joint] - p)
    span = R.T @ (data.xpos[model.body(f"{side}_hand_pitch").id] - p) - anchor
    return dict(
        joint=f"{side}_wrist_yaw",
        anchor=anchor.tolist(),
        axis=(R.T @ data.xaxis[joint]).tolist(),
        direction=(span / np.linalg.norm(span)).tolist(),
        length=float(np.linalg.norm(span)),
    )


def build_clip(
    task: str,
    eval_seed: int,
    layout: int,
    out_dir: Path,
    avatar_dir: Path,
    placement: Placement | None = None,
    physics_dt: float = 0.004,
    model: mujoco.MjModel | None = None,
    path: dict | None = None,
    obstacles: list[Box] | None = None,
) -> dict:
    """Write out_dir/clip.npz + clip.json: the human performing a gripper path for one layout.

    ``path`` (points, rotations, width, events, source) comes from human_planner for scripted tasks; without it the
    recorded Franka partner trajectory of the layout is used.
    """
    placement = placement or Placement()
    if path is None:
        traj = trajectory_path(task, eval_seed, layout)
        q, franka_width, data = load_trajectory(traj)
        points, rotations = franka_grasp_path(q)
        events = grasp_events(franka_width, list(data.get("aim_label", [])))
        source = str(traj.relative_to(REPO_DIR))
    else:
        points, rotations, franka_width = path["points"], path["rotations"], path["width"]
        events, source = path["events"], path["source"]
    side_plan = path.get("side") if path else None
    opp_plan = path.get("opp") if path else None
    reach_plan = path.get("reach") if path else None
    grip_plan = path.get("grip") if path else None
    signed_plan = path.get("signed") if path else None
    second = path.get("secondary") if path else None
    shape_plan = path.get("shape") if path else None

    model = model or gr1_dex_model()
    parts = json.loads((avatar_dir / "parts.json").read_text())
    body_names = parts["bodies"]
    body_ids = [model.body(n).id for n in body_names]
    ik = Gr1Ik(model, placement, physics_dt)
    ik.obstacles = list(obstacles or [])

    base_plan = path.get("base") if path else None
    if base_plan is None:
        base_plan = np.tile([placement.x, placement.y, np.radians(placement.yaw_deg)], (len(points), 1))
    base_plan = np.asarray(base_plan, float)
    feet, z_offset = gait(base_plan, model, physics_dt, placement.z)
    mobile = bool(np.ptp(base_plan[:, :2], axis=0).max() > 1e-6 or np.ptp(base_plan[:, 2]) > 1e-6)

    def T_at(i: int) -> np.ndarray:
        x, y, yaw = base_plan[i]
        return base_transform(x, y, placement.z + z_offset[i], yaw)

    def reach_direction(target: np.ndarray, i: int) -> np.ndarray:
        """Horizontal direction from the human toward a target, blended half and half with the facing direction."""
        T = T_at(i)
        out = np.asarray(target[:2], float) - T[:2, 3]
        out = out / max(np.linalg.norm(out), 1e-6) + T[:2, 0]
        return np.array([*out / max(np.linalg.norm(out), 1e-6), 0.0])

    holds = []
    for attach, release, label in events:
        T = T_at(release)
        release_base = T[:3, :3].T @ (points[release] - T[:3, 3])
        hand = str(side_plan[attach]) if side_plan is not None else ("l" if release_base[1] > 0 else "r")
        closing = rotations[attach][:, 1]
        axis = closing if path is not None else reach_direction(points[attach], attach)
        width = object_width(task, eval_seed, layout, label, axis) if label else None
        hold = Hold(int(attach), int(release), label, hand, points[attach].tolist(), closing.tolist())
        hold.width = float(width) if width is not None else 0.04
        hold.closure = ik.hands[hand].closure_for(hold.width)
        hold.centre = label not in (path.get("uncentred", ()) if path else ())
        hold.carry_offset = (path.get("carry_offsets") or {}).get(label) if path else None
        holds.append(hold)
    owner = np.zeros(len(points), dtype=np.int64)
    bounds = [0] + [(holds[k].release + holds[k + 1].attach) // 2 for k in range(len(holds) - 1)] + [len(points)]
    for k in range(len(holds)):
        owner[bounds[k] : bounds[k + 1]] = k

    def targets(i):
        """Arm, wrist offset (pinch centre), candidate target wrist rotations (world) and finger closure."""
        hold = holds[owner[i]] if holds else None
        side = str(side_plan[i]) if side_plan is not None else (hold.hand if hold else "l")
        hand = ik.hands[side]
        if shape_plan is not None and shape_plan[i]:
            return (side, *shape_target(ik.shapes[side], path, i))
        if grip_plan is not None and np.isfinite(grip_plan[i]):
            closure = hand.closure_for(float(grip_plan[i]))
            center, opposition, reach = hand.at(closure)
        elif hold is not None:
            center, opposition, reach = hand.at(hold.closure)
            squeeze = (FRANKA_OPEN - franka_width[i]) / max(FRANKA_OPEN - hold.width / 2, 1e-3)
            closure = float(np.clip(squeeze, 0.0, 1.0)) * hold.closure
        else:
            closure = 0.0
            center, opposition, reach = hand.at(0.0)
        if opp_plan is not None and np.all(np.isfinite(opp_plan[i])):
            signs = (1,) if signed_plan is not None and signed_plan[i] else (1, -1)
            candidates = [_frame(reach_plan[i], sign * opp_plan[i]) @ _frame(reach, opposition).T for sign in signs]
            return side, center, candidates, closure
        out = reach_direction(points[i], i)
        tilt = np.radians(FINGER_TILT_DEG)
        down = np.array([0.0, 0.0, -1.0])
        R = _frame(out, np.cos(tilt) * out + np.sin(tilt) * down) @ _frame(opposition, reach).T
        return side, center, [R], closure

    def shape_target(shapes, plan, i):
        """Wrist offset, candidate wrist rotations and finger pose of a whole-hand grip waypoint."""
        kind, width, closure = str(plan["shape"][i]), float(plan["shape_width"][i]), float(plan["shape_closure"][i])
        center, _, _ = shapes.at(kind, closure, width)
        primary, secondary = shapes.axes(kind)
        R = _frame(*np.asarray(plan["shape_axes"][i], float)) @ _frame(primary, secondary).T
        return center, [R], shapes.joints(kind, closure, width)

    def toward(now, target, max_step):
        """Move ``now`` toward ``target`` by at most ``max_step`` (per element): grips change shape smoothly."""
        if now is None:
            return np.asarray(target, float).copy()
        return now + np.clip(np.asarray(target, float) - now, -max_step, max_step)

    def rate_limited(R_previous, R_new, max_angle):
        """Turn the target wrist orientation toward R_new by at most max_angle (rad): hold changes blend in."""
        delta = Rotation.from_matrix(R_new @ R_previous.T)
        angle = delta.magnitude()
        if angle <= max_angle:
            return R_new
        return Rotation.from_rotvec(delta.as_rotvec() * (max_angle / angle)).as_matrix() @ R_previous

    def nearest(candidates, R_reference):
        return min(candidates, key=lambda R: Rotation.from_matrix(R @ R_reference.T).magnitude())

    side0, offset0, R0, c0 = targets(0)
    ik.set_base(T_at(0))
    mujoco.mj_kinematics(ik.m, ik.d)
    R0 = T_at(0)[:3, :3] @ ik.d.xmat[model.body(HAND_BODY[side0]).id].reshape(3, 3)
    max_step, ik.max_step = ik.max_step, np.inf
    for _ in range(60):
        ik.step(side0, points[0], R0, offset0, c0)
    ik.legs({s: feet[s][0] for s in feet})
    ik.max_step = max_step
    poses = np.zeros((len(points), len(body_ids), 7), dtype=np.float32)
    errors = np.zeros(len(points))
    wrist_errors = np.zeros(len(points))
    closures = np.zeros(len(points))
    waist_pitch = np.zeros(len(points))
    joint_positions = np.zeros((len(points), model.nq), dtype=np.float32)
    R_smooth = R0
    R_second = None
    fingers_now, offsets_now = {}, {}
    second_errors = np.full(len(points), np.nan)
    sink = np.zeros(len(points))
    for i in range(len(points)):
        side, offset, candidates, closure = targets(i)
        shaped = shape_plan is not None and bool(shape_plan[i])
        closure_value = float(path["shape_closure"][i]) if shaped else float(closure)
        fingers_now[side] = toward(
            fingers_now.get(side),
            closure if np.ndim(closure) else ik.finger_vector(side, closure),
            FINGER_SPEED * physics_dt,
        )
        offsets_now[side] = toward(offsets_now.get(side), offset, OFFSET_SPEED * physics_dt)
        offset, closure = offsets_now[side], fingers_now[side]
        R_smooth = rate_limited(R_smooth, nearest(candidates, R_smooth), 2.0 * physics_dt)
        T = T_at(i)
        ik.set_base(T)
        both = second is not None and np.all(np.isfinite(second["points"][i]))
        also = None
        if both:
            side2 = second["side"]
            if second.get("shape") is not None and second["shape"][i]:
                center2, (R2,), fingers2 = shape_target(ik.shapes[side2], second, i)
            else:
                hand2 = ik.hands[side2]
                closure2 = hand2.closure_for(float(second["grip"][i])) if np.isfinite(second["grip"][i]) else 0.4
                center2, opposition2, reach2 = hand2.at(closure2)
                R2 = _frame(second["reach"][i], second["opp"][i]) @ _frame(reach2, opposition2).T
                fingers2 = ik.finger_vector(side2, closure2)
            fingers_now[side2] = toward(fingers_now.get(side2), fingers2, FINGER_SPEED * physics_dt)
            offsets_now[side2] = toward(offsets_now.get(side2), center2, OFFSET_SPEED * physics_dt)
            center2, closure2 = offsets_now[side2], fingers_now[side2]
            if R_second is None:
                mujoco.mj_kinematics(ik.m, ik.d)
                R_second = T[:3, :3] @ ik.d.xmat[model.body(HAND_BODY[second["side"]]).id].reshape(3, 3)
            R_second = rate_limited(R_second, R2, 2.0 * physics_dt)
            also = (second["side"], second["points"][i], R_second, center2, closure2)
        else:
            R_second = None
        ik.step(side, points[i], R_smooth, offset, closure, also=also)
        if both:
            second_errors[i] = np.linalg.norm(
                T[:3, :3] @ ik.point(second["side"], also[3]) + T[:3, 3] - second["points"][i]
            )
        if mobile:
            ik.legs({s: feet[s][i] for s in feet})
        waist_pitch[i] = ik.d.qpos[ik._qadr("torso_waist_pitch")]
        joint_positions[i] = ik.d.qpos
        poses[i] = ik.body_world_poses(body_ids)
        errors[i] = np.linalg.norm(T[:3, :3] @ ik.point(side, offset) + T[:3, 3] - points[i])
        R_hand = T[:3, :3] @ ik.d.xmat[model.body(HAND_BODY[side]).id].reshape(3, 3)
        wrist_errors[i] = Rotation.from_matrix(R_smooth @ R_hand.T).magnitude()
        closures[i] = closure_value
        if ik.obstacles:
            depth = 0.0
            for s_ in ("l", "r"):
                for body, offset, radius in ik.spheres[s_]:
                    p_world = T[:3, :3] @ (ik.d.xpos[body] + ik.d.xmat[body].reshape(3, 3) @ offset) + T[:3, 3]
                    depth = max(depth, radius - min(box.distance(p_world)[0] for box in ik.obstacles))
            sink[i] = depth

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "clip.npz",
        poses=poses,
        franka_grasp_point=points.astype(np.float32),
        franka_grasp_quat=np.roll(Rotation.from_matrix(rotations).as_quat(), 1, axis=1).astype(np.float32),
        finger_closure=closures.astype(np.float32),
        drive_angles=(path["drives"] if path and "drives" in path else np.zeros((len(points), 0))).astype(np.float32),
        tracking_error=errors.astype(np.float32),
        wrist_error=wrist_errors.astype(np.float32),
        joint_positions=joint_positions,
        base=np.column_stack([base_plan[:, :2], placement.z + z_offset, base_plan[:, 2]]).astype(np.float32),
        forearm_twist=joint_positions[:, [ik._qadr(f"{s}_wrist_yaw") for s in ("l", "r")]].astype(np.float32),
        feet=np.stack([feet["l"], feet["r"]], axis=1).astype(np.float32),
        keep_out=sink.astype(np.float32),
    )
    hand_bodies = {s: body_names.index(HAND_BODY[s]) for s in ("l", "r") if HAND_BODY[s] in body_names}
    meta = dict(
        version=CLIP_VERSION,
        task=task,
        eval_seed=eval_seed,
        layout=layout,
        trajectory=source,
        frames=len(points),
        physics_dt=physics_dt,
        placement=placement.__dict__,
        mobile=mobile,
        twist_joints=["l_wrist_yaw", "r_wrist_yaw"],
        bodies=body_names,
        hand_body_index=hand_bodies,
        avatar_dir=str(avatar_dir),
        dex_fingers=bool(parts.get("dex_fingers")),
        pinch_residual_cm={s: round(h.pinch_residual * 100, 2) for s, h in ik.hands.items()},
        holds=[h.__dict__ for h in holds],
        drive_label=path.get("drive_label") if path else None,
        drive_joints=list(path.get("drive_joints", [])) if path else [],
        tracking_error_cm=dict(
            mean=float(errors.mean() * 100), p95=float(np.percentile(errors, 95) * 100), max=float(errors.max() * 100)
        ),
        second_hand_error_cm=(
            dict(mean=float(np.nanmean(second_errors) * 100), max=float(np.nanmax(second_errors) * 100))
            if np.isfinite(second_errors).any()
            else None
        ),
        wrist_error_deg=dict(
            mean=float(np.degrees(wrist_errors.mean())), p95=float(np.degrees(np.percentile(wrist_errors, 95)))
        ),
        max_waist_pitch_deg=float(np.degrees(waist_pitch.max())),
        keep_out_cm=dict(max=float(sink.max() * 100), frames_over_5mm=float((sink > 0.005).mean())),
    )
    (out_dir / "clip.json").write_text(json.dumps(meta, indent=1, default=float))
    return meta


