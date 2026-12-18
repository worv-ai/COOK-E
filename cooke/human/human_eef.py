"""GPT-6 Astra drives the human through the published move_eef interface, as it drives the X5 arms (robot/eef_interface.py).

``--human-policy model --human-action-mode eef_abs``: the human's two hands take absolute world-frame pinch-point
targets (``left_x`` .. ``right_gripper``), named only where they change, with the X5 run's conversation (one prompt per
turn, the last two observation turns' images, append-only blocks with explicit cache breakpoints), arrival check,
refusal-and-retry, 170-call budget and give_up. What is the human's own (HUMAN_DEVIATIONS): it sees through its eyes
(one camera), names no hand angles (the body turns the hand the way a person pinches from above), moves at a person's
pace (minimum-jerk reaches of 0.5-1.6 s) and holds what it closes on by attachment, as the scripted human does.

``LiveHuman`` turns each accepted move into avatar motion live, with the same GR1 whole-body IK the scripted clips use
(human_retarget.Gr1Ik: waist and both arms, posture preferences, keep-out boxes for the table and the basket), keeping
one IK state across moves so the avatar never jumps between them. It solves at 25 Hz and interpolates to RoboDojo's
4 ms physics steps; the clip (poses, per-hand carry frames, holds) goes to the Isaac runner, which plays it on the
avatar (human_partner.HumanPartner.start_live).
"""

import io
import json
import math
import os
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cooke.robot import eef_interface as ex
from cooke.human.human_planner import hand_path, keep_out_boxes, reach_duration, table_edge
from cooke.human.human_retarget import (
    FINGER_TILT_DEG,
    Gr1Ik,
    Placement,
    _frame,
    base_transform,
    gait,
    gr1_dex_model,
    object_width,
)

HANDS = ("left", "right")
SIDE = {"left": "l", "right": "r"}
PHYSICS_DT = 0.004
IK_DT = 0.04
SUB = int(round(IK_DT / PHYSICS_DT))
GRIP_SECONDS = 0.4
SLOWDOWN = float(os.environ.get("ROBODOJO_HUMAN_SLOWDOWN", "1") or 1)
SETTLE_STEPS = 8
UNREACHABLE_M = 0.02
MAX_LEAN_DEG = 20.0
GRAB_RADIUS_M = 0.045
IMAGE_SIZE = (640, 480)
RETRY_SECONDS = 2.0
FIRST_LOOK = 0.2
CACHE_GUARD_CALLS = 5
CACHE_GUARD_SHARE = 0.3
HUMAN_VIEW = dict(eye=(0.0, 0.56, 0.62), target=(0.0, -0.05, 0.0), fov=80.0)
CAMERAS = ("cam_human",)
HEAD_BODY = "head_pitch"
HUMAN_GOAL = "Put all the items on the table into the basket, collaborating with the robot arms."
LABELS = tuple(f"{hand}_{axis}" for hand in HANDS for axis in ("x", "y", "z", "gripper"))
GRIPPER_BOUNDS = (0.0, 1.0)

HUMAN_DEVIATIONS = [
    "the same interface as the X5 (eef_abs_x5.py: move_eef with absolute world targets named only where they change, "
    "give_up, arrival check, refusal and retry on the same observation, 170 calls, cache-friendly prompt), for a "
    "person's two hands",
    "one camera, the human's eyes (cam_human, moving with the head as it leans and turns), where the X5 has a head and "
    "two wrist cameras",
    "no hand angles: 8 dimensions (x, y, z, gripper per hand); the body turns the hand as a person pinches from above "
    "(human_retarget's top pinch, fingers forward and 55 deg down)",
    "a person's pace: minimum-jerk reaches of 0.5-1.6 s (human_planner.reach_duration), not the X5's joint step limit",
    "a closed hand holds the nearest item whose origin is within 4.5 cm of the pinch point, attached to the hand (as "
    "the scripted human holds items); an open hand lets it fall",
    "the move is solved by the GR1 whole-body IK (waist and both arms, keep-out boxes for the table and basket); a "
    "target the hand ends more than 2 cm from, or that needs the trunk bent more than 20 deg, is refused as "
    "unreachable",
]


def due(pending: dict, t: float, timing: tuple[str, float | None]) -> bool:
    """Whether a pending decision takes effect at sim time ``t`` (joins its thread when the sim must wait for it)."""
    mode, latency = timing
    thread = pending["thread"]
    if mode == "free":
        thread.join()
        return True
    if mode == "fixed":
        if t < pending["t_issue"] + latency:
            return False
        thread.join()
        return True
    if thread.is_alive():
        ahead = (t - pending["t_issue"]) - (time.time() - pending["wall_issue"])
        if ahead < 0:
            return False
        thread.join()
    return t >= pending["t_issue"] + pending["latency"]


def _jpeg(rgb: np.ndarray) -> bytes:
    from PIL import Image

    image = Image.fromarray(np.asarray(rgb, np.uint8)).resize(IMAGE_SIZE)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def frames_ready(frames: dict, cameras, t: float) -> bool:
    """Every camera's frame is in and none is black: a model view switched back on after skipped renders returns an
    all-black first pass (in one run, 3 of the human's 15 views were black and it said so)."""
    if not frames:
        return False
    present = [c for c in cameras if c in frames]
    if len(present) < len(cameras) and t <= FIRST_LOOK + 2.0:
        return False
    return bool(present) and all(float(np.asarray(frames[c]).mean()) > 2.0 for c in present)


def _nlerp(a: np.ndarray, b: np.ndarray, s: float) -> np.ndarray:
    """Normalised linear blend of wxyz quaternions (last axis), sign-aligned."""
    b = np.where((np.sum(a * b, axis=-1, keepdims=True) < 0), -b, b)
    q = (1 - s) * a + s * b
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


class LiveHuman:
    """The avatar's body, solved live: hand targets in, whole-body poses at the physics rate out."""

    def __init__(self, task: str, eval_seed: int, layout: int, avatar_dir: Path, stand_xy=(0.0, 0.70)):
        self.task, self.eval_seed, self.layout = task, eval_seed, layout
        self.model = gr1_dex_model()
        self.placement = Placement(x=float(stand_xy[0]), y=float(stand_xy[1]))
        parts = json.loads((Path(avatar_dir) / "parts.json").read_text())
        self.avatar_dir = str(avatar_dir)
        self.bodies = parts["bodies"]
        self.body_ids = [self.model.body(n).id for n in self.bodies]
        self.ik = Gr1Ik(self.model, self.placement, IK_DT)
        self.ik.obstacles = keep_out_boxes(task, eval_seed, layout)
        yaw = math.radians(self.placement.yaw_deg)
        feet, z_off = gait(
            np.tile([self.placement.x, self.placement.y, yaw], (2, 1)), self.model, IK_DT, self.placement.z
        )
        self.feet = {s: feet[s][0] for s in feet}
        self.T = base_transform(self.placement.x, self.placement.y, self.placement.z + z_off[0], yaw)
        self.ik.set_base(self.T)
        self.ik.legs(self.feet)
        mujoco.mj_kinematics(self.ik.m, self.ik.d)
        self.table = table_edge(task, eval_seed, layout)
        self.closure = {"l": 0.0, "r": 0.0}
        self.gripper = {"l": 1.0, "r": 1.0}
        self.engaged = {"l": None, "r": None}
        self.held = {"l": None, "r": None}
        self.head_camera = self._head_camera()

    def _head_camera(self) -> dict:
        """The eye camera in the head's frame: at the rest pose it is exactly HUMAN_VIEW; the runner moves
        it with the head (a world-fixed camera ended up inside the head when the person leaned over the table, and
        every view went black)."""
        k = self.bodies.index(HEAD_BODY)
        pose = self.ik.body_world_poses([self.body_ids[k]])[0]
        R = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
        top = self.table[0]
        eye = np.array([HUMAN_VIEW["eye"][0], HUMAN_VIEW["eye"][1], top + HUMAN_VIEW["eye"][2]])
        target = np.array([HUMAN_VIEW["target"][0], HUMAN_VIEW["target"][1], top + HUMAN_VIEW["target"][2]])
        return dict(
            body=HEAD_BODY,
            offset=(R.T @ (eye - pose[:3])).tolist(),
            direction=(R.T @ (target - eye)).tolist(),
        )

    def pinch(self, side: str) -> np.ndarray:
        offset = self.ik.hands[side].at(self.closure[side])[0]
        return self.T[:3, :3] @ self.ik.point(side, offset) + self.T[:3, 3]

    def hand_rotation(self, side: str) -> np.ndarray:
        body = self.model.body("l_hand_pitch" if side == "l" else "r_hand_pitch").id
        return self.T[:3, :3] @ self.ik.d.xmat[body].reshape(3, 3)

    def _target_frame(self, side: str, point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The wrist rotation of a person's top pinch at ``point`` (human_retarget.build_clip's targets) and the pinch
        centre offset in the wrist frame."""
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

    def _solve(self, goals: dict) -> None:
        """One 25 Hz IK step: ``goals`` {side: world point}, plus every other engaged hand kept where it is."""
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
            also = (other, tasks[other], R2, center2, self.closure[other])
        self.ik.step(side, tasks[side], R, center, self.closure[side], also=also)
        self.ik.legs(self.feet)
        mujoco.mj_kinematics(self.ik.m, self.ik.d)

    def _record(self) -> dict:
        return dict(
            poses=self.ik.body_world_poses(self.body_ids),
            twist=np.array([self.ik.d.qpos[self.ik._qadr(f"{s}_wrist_yaw")] for s in ("l", "r")]),
            carry={
                s: (self.pinch(s), np.roll(Rotation.from_matrix(self.hand_rotation(s)).as_quat(), 1))
                for s in ("l", "r")
            },
        )

    def move(self, by_hand: dict, objects: dict) -> tuple[dict | None, str]:
        """Plan a move_eef call: ``by_hand`` {side: {x, y, z, gripper}}, ``objects`` {label: [x y z qw qx qy qz]}.
        Returns (clip, result text) or (None, refusal text); a refused move leaves the body as it was."""
        saved = (
            self.ik.d.qpos.copy(),
            dict(self.closure),
            dict(self.gripper),
            dict(self.engaged),
            dict(self.held),
        )
        frames = [self._record()]
        starts = {s: self.pinch(s) for s in ("l", "r")}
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
            n = max(2, int(math.ceil(reach_duration(distance) * SLOWDOWN / IK_DT)))
            paths = {s: hand_path(starts[s], goals[s], n + 1, self.table)[1:] for s in goals}
            for k in range(n):
                self._solve({s: paths[s][k] for s in goals})
                frames.append(self._record())
            for _ in range(SETTLE_STEPS):
                if max(float(np.linalg.norm(self.pinch(s) - goals[s])) for s in goals) < 0.005:
                    break
                self._solve(goals)
                frames.append(self._record())
            misses = {s: float(np.linalg.norm(self.pinch(s) - goals[s])) for s in goals}
            far = [s for s, miss in misses.items() if miss > UNREACHABLE_M]
            lean = math.degrees(self.ik.d.qpos[self.ik._qadr("torso_waist_pitch")])
            if far or lean > MAX_LEAN_DEG:
                qpos, self.closure, self.gripper, self.engaged, self.held = saved
                self.ik.d.qpos[:] = qpos
                mujoco.mj_kinematics(self.ik.m, self.ik.d)
                side = far[0] if far else max(goals, key=lambda s: misses[s])
                hand = "left" if side == "l" else "right"
                why = (
                    f"the body ends {misses[side] * 100:.1f} cm from the target"
                    if far
                    else f"it needs the trunk bent {lean:.0f} deg, more than a person leans over a table"
                )
                return None, f"{hand} hand pose unreachable ({why}). The person did not move; choose another pose."
            for side in goals:
                self.engaged[side] = goals[side]
            arm_frames = len(frames) - 1
        holds, grips = [], {}
        for side in ("l", "r"):
            if self.held[side] is not None:
                holds.append(self._hold(side, self.held[side], 0, objects))
        for side, axes in by_hand.items():
            if "gripper" in axes:
                grips[side] = float(axes["gripper"])
        grip_frames = 0
        notes = []
        if grips:
            targets = {}
            for side, value in grips.items():
                closing = value < 0.5
                if closing and self.held[side] is None:
                    label = self._nearest(side, objects)
                    if label is None:
                        targets[side] = 1.0
                        notes.append(f"the {'left' if side == 'l' else 'right'} hand closed on nothing")
                    else:
                        axis = self.hand_rotation(side)[:, 1]
                        width = object_width(self.task, self.eval_seed, self.layout, label, axis) or 0.05
                        targets[side] = self.ik.hands[side].closure_for(width)
                        self.held[side] = label
                elif not closing and self.held[side] is not None:
                    hold = next(h for h in holds if h["hand"] == side)
                    hold["release"] = len(frames) * SUB
                    self.held[side] = None
                    targets[side] = 0.0
                else:
                    targets[side] = self.closure[side] if closing else 0.0
                self.gripper[side] = value
            n = int(round(GRIP_SECONDS * SLOWDOWN / IK_DT))
            start = dict(self.closure)
            for k in range(1, n + 1):
                for side, target in targets.items():
                    self.closure[side] = start[side] + (target - start[side]) * k / n
                self._solve({s: self.engaged[s] for s in targets if self.engaged[s] is not None})
                frames.append(self._record())
            grip_frames = n
            for side in targets:
                label = self.held[side]
                if label is not None and not any(h["hand"] == side for h in holds):
                    holds.append(self._hold(side, label, len(frames) * SUB - 1, objects))
        clip = self._clip(frames, holds)
        steps = int(math.ceil((arm_frames + grip_frames) * IK_DT * ex.CONTROL_HZ)) or 1
        return clip, ex.accepted_text(steps, grip_frames, bool(goals)) + (" " + "; ".join(notes) + "." if notes else "")

    def _nearest(self, side: str, objects: dict) -> str | None:
        point = self.pinch(side)
        best = None
        for label, pose in objects.items():
            if "basket" in label:
                continue
            d = float(np.linalg.norm(np.asarray(pose[:3], float) - point))
            if d < GRAB_RADIUS_M and (best is None or d < best[0]):
                best = (d, label)
        return None if best is None else best[1]

    def _hold(self, side: str, label: str, attach: int, objects: dict) -> dict:
        return dict(
            attach=int(attach),
            release=10**9,
            label=label,
            hand=side,
            grasp_point=list(np.asarray(objects[label][:3], float)),
            closing_axis=[1.0, 0.0, 0.0],
            width=0.05,
            closure=self.closure[side],
            centre=False,
            carry_offset=None,
        )

    def _clip(self, frames: list[dict], holds: list[dict]) -> dict:
        """The 25 Hz frames interpolated to physics steps: what HumanPartner.start_live plays."""
        poses, twist, carry = [], [], {s: ([], []) for s in ("l", "r")}
        for a, b in zip(frames[:-1], frames[1:]) if len(frames) > 1 else [(frames[0], frames[0])]:
            for k in range(SUB):
                s = k / SUB
                pose = np.empty_like(a["poses"])
                pose[:, :3] = (1 - s) * a["poses"][:, :3] + s * b["poses"][:, :3]
                pose[:, 3:] = _nlerp(a["poses"][:, 3:], b["poses"][:, 3:], s)
                poses.append(pose)
                twist.append((1 - s) * a["twist"] + s * b["twist"])
                for side in ("l", "r"):
                    carry[side][0].append((1 - s) * a["carry"][side][0] + s * b["carry"][side][0])
                    carry[side][1].append(_nlerp(a["carry"][side][1], b["carry"][side][1], s))
        last = frames[-1]
        poses.append(last["poses"])
        twist.append(last["twist"])
        for side in ("l", "r"):
            carry[side][0].append(last["carry"][side][0])
            carry[side][1].append(last["carry"][side][1])
        return dict(
            poses=np.asarray(poses, np.float32),
            forearm_twist=np.asarray(twist, np.float32),
            carry_pos_l=np.asarray(carry["l"][0], np.float32),
            carry_quat_l=np.asarray(carry["l"][1], np.float32),
            carry_pos_r=np.asarray(carry["r"][0], np.float32),
            carry_quat_r=np.asarray(carry["r"][1], np.float32),
            meta=dict(
                bodies=self.bodies,
                holds=holds,
                avatar_dir=self.avatar_dir,
                twist_joints=["l_wrist_yaw", "r_wrist_yaw"],
                head_camera=self.head_camera,
            ),
        )

    def save(self, clip: dict, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {k: v for k, v in clip.items() if k != "meta"}
        np.savez(folder / "clip.npz", **arrays)
        meta = dict(clip["meta"], frames=len(clip["poses"]))
        (folder / "clip.json").write_text(json.dumps(meta, default=float))
        return folder


def human_bounds(stand_xy, table_z: float) -> dict:
    limits = {}
    for hand in HANDS:
        limits[f"{hand}_x"] = (round(stand_xy[0] - 0.9, 3), round(stand_xy[0] + 0.9, 3))
        limits[f"{hand}_y"] = (round(stand_xy[1] - 0.9, 3), round(stand_xy[1] + 0.3, 3))
        limits[f"{hand}_z"] = (round(table_z - 0.065, 3), round(table_z + 0.9, 3))
        limits[f"{hand}_gripper"] = GRIPPER_BOUNDS
    return limits


def human_notes(table_z: float, stand_xy) -> str:
    return f"""Your two hands, prefixed left_ and right_. You stand at the table at world
(x, y) = ({stand_xy[0]:.2f}, {stand_xy[1]:.2f}) facing world -y, so your left hand is on the +x side.
World frame: +z is up. The table surface is at z = {table_z:.3f}; across the table two
robot arms are mounted, each controlled by its own AI. Your feet stay where they are:
you lean and turn your trunk to reach, and each hand reaches about 0.55 m in front of
you at table height.
Every position, commanded and reported, is the point between your thumb and fingers
where an object is held. To take something resting on the table, name that object's
own position. Your body turns the hand for you, fingers forward and down, as a person
picks things up from above.
Gripper 0 closes the hand: it takes hold of the item between the fingers, if there
is one within a few centimetres. Gripper 1 opens it and lets go of what it holds. A
gripper value named alongside a position moves the fingers only once the hand has
arrived, so naming both in one call is a safe way to pick something up.
Scale every motion to how close it is to touching something. Full-size moves belong
in free space; near an item, keep corrections to a few centimetres per call and
re-read the camera between them.
A target your body cannot reach is refused, the refusal spends a turn and you do not
move, so keep targets within reach."""


def human_system_message(notes: str, max_calls: int = ex.MAX_LLM_CALLS) -> str:
    return (
        "You are controlling a person, named 'robodojo-human', standing at a table. You receive the RGB image the "
        "person's eyes see, the current world-frame position of both hands in the same 8 dimensions move_eef takes, "
        "and a task instruction. Move with move_eef by naming only the world-frame dimensions you want to change. "
        "Targets must be estimated from RGB; no depth or world-coordinate query is available. Respond with exactly "
        "one tool call per turn. After each motion the next observation reports how far each hand ended up from what "
        "you asked for, so check it before assuming a motion landed. Two budgets run down at once and whichever "
        f"empties first ends the episode: {max_calls} LLM calls, one per turn, and the environment's own step limit, "
        "reported with each observation as the env steps remaining. A motion spends env steps in proportion to how "
        "long it takes, so a small correction is cheap and a long reach is not."
        f"\n\nEmbodiment notes:\n{notes.strip()}"
    )


def move_eef_description(limits: dict) -> str:
    bounds = ", ".join(f"{label}: [{limits[label][0]:.4g}, {limits[label][1]:.4g}]" for label in LABELS)
    return (
        "Move your hands to absolute world-frame targets. Name only the dimensions you intend to change; every "
        "unnamed dimension holds its observed value, so lowering one hand 2 cm is a single entry. Positions are "
        "metres. Naming dimensions of both hands moves them together. A move takes as long as a person's reach "
        f"(0.5-1.6 s); a move needing over {ex.MAX_DURATION_S:g}s is refused. A gripper value named alongside a "
        "position moves the fingers only after the hand has arrived, so naming both in one call is a safe way to "
        f"take hold at a position. Per-dimension bounds: {bounds}."
    )


def act_schema(limits: dict) -> dict:
    schema = ex.act_schema(ex.bounds({"left": np.zeros(3), "right": np.zeros(3)}, 0.0))
    move = schema["properties"]["move_eef"]
    move["description"] = move_eef_description(limits)
    targets = move["properties"]["targets"]
    targets["properties"] = {label: {"type": ["number", "null"]} for label in LABELS}
    targets["required"] = list(LABELS)
    targets["description"] = (
        "Map of dimension name to value (null: not named, keeps its observed value). Valid names: " + ", ".join(LABELS)
    )
    return schema


def state_block(instruction: str, points: dict, grippers: dict, held: dict) -> str:
    lines = [f"Instruction: {instruction}", "World-frame hand state, named as move_eef takes them (metres):"]
    for hand in HANDS:
        side = SIDE[hand]
        for k, axis in enumerate(ex.POSITION_AXES):
            lines.append(f"{hand}_{axis}={points[side][k]:.4f}")
        lines.append(f"{hand}_gripper={grippers[side]:.2f}")
    return "\n".join(lines)


def parse_targets(act: dict | None, limits: dict) -> tuple[dict | None, str | None]:
    raw = (act or {}).get("targets")
    if not isinstance(raw, dict):
        return None, "move_eef.targets must be a non-empty object of dimension name to value"
    by_hand = {}
    for label, value in raw.items():
        if value is None:
            continue
        if label not in LABELS:
            return None, f"unknown dimension {label!r}; valid names: {', '.join(LABELS)}"
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            return None, f"value for {label!r} must be a finite number, got {value!r}"
        low, high = limits[label]
        if not low <= float(value) <= high:
            return None, f"target for {label!r} is outside [{low:.4g}, {high:.4g}]"
        hand, _, axis = label.partition("_")
        by_hand.setdefault(SIDE[hand], {})[axis] = float(value)
    if not by_hand:
        return None, "move_eef.targets must be a non-empty object of dimension name to value"
    return by_hand, None


class HumanEefStandIn:
    """Answers instantly from privileged state: tests the live body, the clips and the holds. Each human item in
    turn: above it, down and close, up, to the drop point (``drop``: the basket's far half, or a spot before the
    robot arms), open."""

    def __init__(self):
        self.metadata = dict(provider="scripted", model="scripted", effort="none")
        self.privileged = None

    def decide(self, instructions, text, jpegs, schema):
        info = self.privileged
        targets = {label: None for label in LABELS}
        targets.update(info["targets"])
        if not info["targets"]:
            return dict(tool="give_up", move_eef=None, give_up=dict(reason="scripted: done", hindsight="")), {}
        return dict(tool="move_eef", move_eef=dict(targets=targets, note="scripted"), give_up=None), {}


def standin_targets(body: "LiveHuman", objects: dict, todo: list[str], drops: list[np.ndarray]) -> dict:
    """The stand-in's next targets: the right hand moves ``todo[0]`` to ``drops[0]``."""
    if not todo:
        return {}
    side, hand = "r", "right"
    here = body.pinch(side)
    if body.held[side] is not None:
        drop = drops[0]
        if np.linalg.norm(here[:2] - drop[:2]) > 0.02:
            if here[2] < drop[2] - 0.03:
                return {f"{hand}_z": float(drop[2])}
            return {f"{hand}_x": float(drop[0]), f"{hand}_y": float(drop[1]), f"{hand}_z": float(drop[2])}
        return {f"{hand}_gripper": 1.0}
    p = np.asarray(objects[todo[0]][:3], float)
    if np.linalg.norm(here[:2] - p[:2]) > 0.02:
        if here[2] < p[2] + 0.06 and np.linalg.norm(here[:2] - p[:2]) > 0.05:
            return {f"{hand}_z": float(p[2] + 0.10)}
        return {f"{hand}_x": float(p[0]), f"{hand}_y": float(p[1]), f"{hand}_z": float(p[2] + 0.08)}
    if here[2] - p[2] > 0.015:
        return {f"{hand}_z": float(p[2])}
    return {f"{hand}_gripper": 0.0}


class ModelHumanEef:
    """The human's model driver (server side, next to the robot's brain): one move_eef call at a time; each accepted
    move becomes a live clip the runner plays (``step`` returns its folder as ``clip``)."""

    def __init__(self, task, eval_seed, layout, provider, goal, out_dir, avatar_dir, stand_xy=(0.0, 0.70),
                 timing=("free", None)):  # fmt: skip
        from cooke.human.scripted_tasks import table_top

        self.task, self.provider, self.goal, self.timing = task, provider, goal, timing
        self.out_dir = Path(out_dir)
        (self.out_dir / "frames").mkdir(parents=True, exist_ok=True)
        self.trace = (self.out_dir / "trace.jsonl").open("w")
        self.body = LiveHuman(task, eval_seed, layout, avatar_dir, stand_xy)
        self.stand_xy = stand_xy
        self.table_z = table_top(task)
        self.limits = human_bounds(stand_xy, self.table_z)
        self.instructions = human_system_message(human_notes(self.table_z, stand_xy))
        self.schema = act_schema(self.limits)
        self.cameras = CAMERAS
        self.conversation = ex.Conversation(goal)
        provider.tool_description = ex.ACT_DESCRIPTION
        self.calls, self.gave_up, self.reask, self.stopped = 0, False, False, None
        self.max_calls = ex.MAX_LLM_CALLS
        self.last_targets = {}
        self.pending, self.busy_clip = None, False
        self.retry_at = FIRST_LOOK
        self.history, self.decisions = [], []
        self.cache_breakpoint = None
        self.n_clips = 0
        self.released = []
        self.first_clip = True
        self.state = None

    def step(self, msg: dict) -> dict:
        """Per action: {start: None, clip: folder or None, want_frame}."""
        self.state = msg
        t = float(msg["t"])
        reply = dict(start=None, clip=None, want_frame=False)
        human = msg.get("human") or {}
        if self.first_clip:
            self.first_clip = False
            reply["clip"] = str(self._save(self.body._clip([self.body._record()], [])))
            self.busy_clip = True
            return reply
        if human.get("busy"):
            return reply
        if self.busy_clip:
            self.busy_clip = False
        if self.gave_up or self.calls >= self.max_calls:
            return reply
        if self.pending is None:
            if t >= self.retry_at:
                frames = msg.get("frames") or {}
                if frames_ready(frames, self.cameras, t):
                    self._ask(t, frames)
                else:
                    reply["want_frame"] = True
            return reply
        clip = self._collect(t)
        if clip is not None:
            reply["clip"] = str(clip)
            self.busy_clip = True
        return reply

    def _save(self, clip: dict) -> Path:
        self.n_clips += 1
        return self.body.save(clip, self.out_dir / "live" / f"move_{self.n_clips:04d}")

    def _observation(self) -> str:
        points = {s: self.body.pinch(s) for s in ("l", "r")}
        text = state_block(self.goal, points, self.body.gripper, self.body.held)
        parts = []
        for side, target in self.last_targets.items():
            parts.append((("left" if side == "l" else "right") + " hand", float(np.linalg.norm(points[side] - target))))
        self.last_targets = {}
        if parts:
            body = "; ".join(f"{name} {offset * 1000:.0f} mm away" for name, offset in parts)
            text += f"\nArrival check for the previous move_eef target: {body}."
        if self.state.get("steps_left") is not None:
            text += f"\nEnv steps remaining before the episode ends: {int(self.state['steps_left'])}"
        return text

    def _ask(self, t: float, frames: dict) -> None:
        from cooke.agents.openrouter_provider import CachedPrompt

        named = {c: _jpeg(frames[c]) for c in self.cameras if c in frames}
        k = len(self.decisions)
        observed = None
        if self.reask:
            self.reask = False
        else:
            for c, jpeg in named.items():
                (self.out_dir / "frames" / f"{k:03d}_{c}.jpg").write_bytes(jpeg)
            observed = self._observation()
            self.conversation.observe(observed, int(round(t / IK_DT)), named)
        blocks, index, jpegs = self.conversation.render()
        last = len(blocks) - 1
        points = sorted({p for p in (self.cache_breakpoint, last) if p is not None and p <= last})
        self.cache_breakpoint = last
        prompt = CachedPrompt(blocks, index, points)
        if isinstance(self.provider, HumanEefStandIn):
            self.provider.privileged = dict(targets=self._standin())
        pending = dict(t_issue=t, wall_issue=time.time(), observed=observed, result=None)

        def run():
            try:
                pending["result"] = self.provider.decide(self.instructions, prompt, jpegs, self.schema)
            except Exception as exc:
                pending["result"] = (None, dict(error=f"{type(exc).__name__}: {exc}"[:1000]))
            pending["latency"] = time.time() - pending["wall_issue"]

        pending["thread"] = threading.Thread(target=run, daemon=True)
        pending["thread"].start()
        self.pending = pending

    def _collect(self, t: float) -> Path | None:
        pending = self.pending
        if not due(pending, t, self.timing):
            return None
        self.pending = None
        args, meta = pending["result"]
        record = dict(
            kind="decision",
            k=len(self.decisions),
            t_issue=round(pending["t_issue"], 3),
            t_apply=round(t, 3),
            latency_s=round(pending["latency"], 3),
            timing=list(self.timing),
            args=args,
            meta=meta,
            input=dict(observation=pending["observed"]) if pending["observed"] is not None else dict(reask=True),
        )
        self.decisions.append(record)
        self.trace.write(json.dumps(record, default=float) + "\n")
        self.trace.flush()
        if args is None:
            if "error" in meta:
                self.retry_at = t + RETRY_SECONDS
                self._result(t, "error", meta["error"][:200])
                if "SpendCapReached" in meta["error"] or "credits exhausted" in meta["error"]:
                    self.gave_up, self.stopped = True, "spend_cap"
            else:
                self._result(t, "no action", "the reply called no tool")
            return None
        self.calls += 1
        used = meta.get("tokens") or {}
        if self.calls >= CACHE_GUARD_CALLS and used.get("input"):
            share = used.get("cached_input", 0) / used["input"]
            if share < CACHE_GUARD_SHARE:
                self.gave_up, self.stopped = True, "cache_guard"
                self._result(t, "stopped", f"cache guard: call {self.calls} read {share:.0%} of its input from cache")
                return None
        call = dict(args)
        if args.get("tool") == "give_up":
            self.gave_up = True
            self.conversation.answer(call, "Acknowledged give_up.")
            self._result(t, "give_up", str((args.get("give_up") or {}).get("reason", ""))[:300])
            return None
        by_hand, error = parse_targets(args.get("move_eef"), self.limits)
        if error is not None:
            return self._refuse(t, call, error)
        started = time.time()
        held_before = dict(self.body.held)
        clip, result = self.body.move(by_hand, self.state.get("objects") or {})
        for side, label in held_before.items():
            if label is not None and self.body.held[side] is None:
                self.released.append(label)
        if clip is None:
            return self._refuse(t, call, result)
        for side, axes in by_hand.items():
            if any(a in axes for a in ex.POSITION_AXES):
                self.last_targets[side] = self.body.engaged[side].copy()
        self.conversation.answer(call, result)
        named = {f"{'left' if s == 'l' else 'right'}_{a}": v for s, axes in by_hand.items() for a, v in axes.items()}
        self._result(t, f"move_eef({json.dumps(named)})", result + f" [solved in {time.time() - started:.1f} s]")
        return self._save(clip)

    def _standin(self) -> dict:
        """Privileged targets for HumanEefStandIn: the human's items (item*) not yet released, to the drop spots."""
        from cooke.human.human_planner import _extents, _records, basket_slots, layout_path

        objects = self.state.get("objects") or {}
        layout = json.loads(layout_path(self.task, self.body.eval_seed, self.body.layout).read_text())
        records = {e["label"]: (k, c, e) for k, c, e in _records(layout)}
        basket = next(l for l in objects if "basket" in l)
        centre = np.asarray(objects[basket][:3], float)
        kind, category, entry = records[basket]
        extent = _extents(kind, category, entry)
        if centre[1] + extent[1] / 2 > 0.05:
            spots = basket_slots(dict(entry, default_pos=centre.tolist()), extent, "near")
            drops = [np.array([x, y, centre[2] + 0.12]) for x, y in spots]
        else:
            drops = [np.array([x, 0.07, self.table_z + 0.06]) for x in (-0.12, 0.0, 0.12)]
        todo = [l for l in sorted(objects) if l.startswith("item") and l not in self.released]
        k = min(len(self.released), len(drops) - 1)
        return standin_targets(self.body, objects, todo, drops[k:])

    def _refuse(self, t: float, call: dict, message: str) -> None:
        self.conversation.answer(call, message)
        self.reask = True
        self._result(t, "move_eef", message)
        return None

    def _result(self, t: float, action: str, result: str) -> None:
        entry = dict(t=round(t, 1), action=action, result=result)
        self.history.append(entry)
        self.trace.write(json.dumps(dict(kind="result", **entry)) + "\n")
        self.trace.flush()

    def close(self, success=None) -> dict:
        latencies = [d["latency_s"] for d in self.decisions]
        tokens = dict(input=0, cached_input=0, cache_write=0, output=0, reasoning=0)
        for d in self.decisions:
            used = (d["meta"] or {}).get("tokens") or {}
            for key in tokens:
                tokens[key] += int(used.get(key) or 0)
        summary = dict(
            task=self.task,
            mode="eef_abs",
            body="human",
            provider=getattr(self.provider, "metadata", {}),
            goal=self.goal,
            decisions=len(self.decisions),
            llm_calls=self.calls,
            gave_up=self.gave_up and self.stopped is None,
            stopped_by_harness=self.stopped,
            errors=sum(1 for d in self.decisions if "error" in (d["meta"] or {})),
            latency_s=dict(
                mean=float(np.mean(latencies)) if latencies else None,
                max=float(np.max(latencies)) if latencies else None,
            ),
            tokens=tokens,
            deviations=HUMAN_DEVIATIONS,
            results=self.history,
            success=success,
        )
        (self.out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
        (self.out_dir / "instructions.txt").write_text(self.instructions)
        (self.out_dir / "tool_schema.json").write_text(json.dumps(self.schema, indent=1))
        self.trace.close()
        return summary
