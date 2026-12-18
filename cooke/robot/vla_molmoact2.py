"""MolmoAct2-BimanualYAM as a zero-shot policy of the benchmark's dual I2RT YAM (adapter, guarded joint streaming).

MolmoAct2-BimanualYAM (``allenai/MolmoAct2-BimanualYAM`` rev ``8dcbed6``, Apache-2.0) was fine-tuned on the
MolmoAct2-BimanualYAM LeRobot mixture (``bi_yam_follower``, 30 fps, 640 x 360 RGB). Its interface
(``norm_stats.json`` tag ``yam_dual_molmoact2``, the datasets' ``meta/info.json``):

- inputs: three RGB images in the order ``top``, ``left``, ``right`` (top = head camera; left / right = the wrist
  cameras of the robot's left / right arm), the 14-D state ``[left_joint_0..5, left_gripper, right_joint_0..5,
  right_gripper]`` (radians; gripper.pos as a fraction open, 1 open .. 0 closed) and a short lower-case task string;
- output: a chunk of 30 absolute joint-pose targets in the same 14-D layout (``action_horizon`` = ``n_action_steps`` =
  30, i.e. one second at 30 Hz). Gripper actions are not normalised (0..1).

Mapping onto our rig (``kitchen_robots.robot_spec("yam")``, ``yam_robodojo.urdf`` = the official I2RT ``yam/v1``
kinematics, docs/paper/ace_vla_interfaces.md):

- joints: ``yam_{side}_joint1..6`` <- ``{side}_joint_0..5``, radians 1:1 (``vla_policy_client.YamJointMap``);
- gripper state: the prismatic finger ``yam_{side}_joint7`` as the physical opening ``q / gripper_open`` clipped to
  0..1 (fingers touching at 0 read 0, fully open -0.04695 m reads 1);
- gripper command: the exact inverse of the state (``fraction * gripper_open``), so the VLA reads back what it
  commanded; below ``SQUEEZE_BELOW`` (0.05, about the data's closed-gripper q01) the target is the drive's closed end
  (``gripper_closed``, 1 cm past touching), so a closed VLA gripper presses as an agent's closed gripper does;
- cameras: the agents' own renders (``model_robot.RobotCameras``: cam_head, cam_left_wrist, cam_right_wrist at 640 x
  480), centre-cropped to 640 x 360 (same horizontal field of view, the 16:9 strip the VLA was trained on). The
  ``molmoact2`` profile instead re-renders at 640 x 360 with the reference rig's fields of view and top-camera pose
  (``vla_policy_client.YamCameras``), as an ablation of the camera gap only.

Execution (:class:`JointStreamExecutor`): the VLA streams absolute joint targets, so there is no pre-move IK or path
check. Each control tick the current action's joints go through the same guarded path the EefExecutor plays
(``ArmTracker.drive(targets, joint_targets)``, its joint-target path): clipped to the real
arm's joint limits (0.01 rad inside), within ``MAX_LEAD`` (0.15 rad) of the measured joints, ramped at the
executor's joint speed (2 rad/s), the per-tick penetration guard (robot contacts deeper than max(start, 2 mm) + 0.1 mm
are refused; finger-prop contacts are grasps) and the runner's ``shared_execution_guard`` when one is set. An arm the
guard holds for ``BLOCKED_S`` (0.15 s, as the EefExecutor) ends the chunk: the rest is dropped and the next call sees
the new state. Fingers move through the same ``FingerCommand`` ramp.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
import math
import time
import urllib.request

import numpy as np

from cooke.robot import model_robot_eef as me
from cooke.robot.model_robot_exec import BLOCKED_S
from cooke.runtime.shared_physics import CONTROL_DT

MODEL_ID = "allenai/MolmoAct2-BimanualYAM"
MODEL_REVISION = "8dcbed66f2380e4393189c303ea72488eb9e63c2"
NORM_TAG = "yam_dual_molmoact2"
LICENSE = "Apache-2.0 (github.com/allenai/molmoact2 README; Ai2 Responsible Use Guidelines)"
ACTION_HZ = 30.0
HORIZON = 30
STATE_DIM = 14
SIDES = ("left", "right")
VLA_IMAGE = (640, 360)
CAMERA_ORDER = ("cam_head", "cam_left_wrist", "cam_right_wrist")
CAMERA_PROFILES = ("native", "molmoact2")
SQUEEZE_BELOW = 0.05

BACKENDS = {
    "molmoact2": dict(
        model=MODEL_ID, revision=MODEL_REVISION, norm_tag=NORM_TAG, license=LICENSE, label="MolmoAct2",
        long_label="MolmoAct2-BimanualYAM", server="scripts/vla_servers/serve_molmoact2.py",
    ),
    "pi05": dict(
        model="helen9975/pi05-molmoact-yam", revision="6b50a13e959a6e4668d94df083056b6c6753f6bc",
        norm_tag="quantiles (policy_preprocessor_step_3_normalizer_processor.safetensors)",
        license="Apache-2.0 (model card); tokenizer google/paligemma-3b-pt-224 (Gemma terms, gated)",
        label="pi0.5", long_label="pi0.5-MolmoAct2-YAM", server="scripts/vla_servers/serve_pi05.py",
        base_model="lerobot/pi05_base", dataset="allenai/MolmoAct2-BimanualYAM-Dataset", steps=200000,
    ),
}  # fmt: skip


def backend_info(backend: str = "molmoact2") -> dict:
    if backend not in BACKENDS:
        raise ValueError(f"VLA backend must be one of {tuple(BACKENDS)}, not {backend!r}")
    return BACKENDS[backend]


REQUEST_KEYS = ("top", "left", "right", "state", "task", "seed")
SEED_LIMIT = 2**31


def request_arrays(images, state, task: str, seed: int | None = None) -> dict:
    """The arrays of one ``/act`` request: ``top``, ``left``, ``right`` (uint8 RGB), ``state`` (float32 [14]),
    ``task`` (uint8 UTF-8 bytes) and, when given, ``seed`` (int64: the call's noise seed)."""
    top, left, right = (np.ascontiguousarray(im, np.uint8) for im in images)
    out = dict(top=top, left=left, right=right, state=np.ascontiguousarray(state, np.float32))
    out["task"] = np.frombuffer(task.encode("utf-8"), np.uint8)
    if seed is not None:
        if not 0 <= int(seed) < SEED_LIMIT:
            raise ValueError(f"seed must be in [0, 2**31), not {seed}")
        out["seed"] = np.asarray(int(seed), np.int64)
    return out


def request_digest(arrays: dict) -> str:
    """sha256 of a request's content (each array's name, dtype, shape and bytes in ``REQUEST_KEYS`` order): the same
    for the same request on any machine, unlike the npz file's bytes (zip time stamps)."""
    digest = hashlib.sha256()
    for name in REQUEST_KEYS:
        if name not in arrays:
            continue
        value = np.ascontiguousarray(arrays[name])
        digest.update(f"{name}|{value.dtype.str}|{value.shape}|".encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


class MolmoAct2Client:
    """``scripts/vla_servers/serve_molmoact2.py``'s ``/act`` (npz both ways; stdlib only). Every backend's server
    (``BACKENDS``) speaks this wire, so this is the client of all of them (``VlaClient``)."""

    def __init__(self, url: str = "http://127.0.0.1:8202/act", timeout: float = 120.0):
        self.url, self.timeout = url, float(timeout)

    def health(self) -> dict:
        with urllib.request.urlopen(self.url.rsplit("/", 1)[0] + "/health", timeout=10) as reply:
            return json.loads(reply.read())

    def act(self, images, state, task: str, seed: int | None = None) -> tuple[np.ndarray, float, float]:
        """(actions [30, 14], server inference s, round trip s)."""
        return self.act_request(request_arrays(images, state, task, seed))

    def act_request(self, arrays: dict) -> tuple[np.ndarray, float, float]:
        """``act`` for the arrays of :func:`request_arrays`."""
        buffer = io.BytesIO()
        np.savez(buffer, **arrays)
        request = urllib.request.Request(
            self.url, data=buffer.getvalue(), headers={"Content-Type": "application/octet-stream"}
        )
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=self.timeout) as reply:
            body = reply.read()
        wall = time.perf_counter() - started
        with np.load(io.BytesIO(body), allow_pickle=False) as z:
            actions = np.asarray(z["actions"], np.float32)
            infer_s = float(z["infer_s"][0])
        if actions.ndim != 2 or actions.shape[1] < STATE_DIM or not np.all(np.isfinite(actions[:, :STATE_DIM])):
            raise ValueError(f"the VLA server returned unusable actions {actions.shape}")
        return actions[:, :STATE_DIM], infer_s, wall


VlaClient = MolmoAct2Client


def served_backend(health: dict) -> str:
    """The backend a server's ``/health`` reports (serve_pi05 says so; serve_molmoact2 reports its norm tag only)."""
    return str(health.get("backend") or ("molmoact2" if health.get("norm_tag") == NORM_TAG else "unknown"))


def yam_state(executor) -> np.ndarray:
    """The 14-D state of our rig in the VLA's layout (joints in rad, gripper as the physical fraction open)."""
    out = np.empty(STATE_DIM, np.float32)
    for k, side in enumerate(SIDES):
        arm = executor.tracker.arms[executor.index(side)]
        out[7 * k : 7 * k + 6] = executor.joints(side)
        out[7 * k + 6] = float(np.clip(executor.finger_q(side) / arm.spec.gripper_open, 0.0, 1.0))
    return out


def gripper_target(spec, fraction: float) -> float:
    """VLA gripper fraction open -> finger joint target (m): the inverse of :func:`yam_state`'s reading, squeezing
    below SQUEEZE_BELOW."""
    fraction = float(np.clip(fraction, 0.0, 1.0))
    return float(spec.gripper_closed) if fraction < SQUEEZE_BELOW else fraction * float(spec.gripper_open)


def split_action(action) -> tuple[dict, dict]:
    """A 14-D action -> ({side: 6 joint targets}, {side: gripper fraction open 0..1})."""
    a = np.asarray(action, np.float64).reshape(-1)
    joints = {s: a[7 * k : 7 * k + 6].copy() for k, s in enumerate(SIDES)}
    grips = {s: float(np.clip(a[7 * k + 6], 0.0, 1.0)) for k, s in enumerate(SIDES)}
    return joints, grips


class VlaCameras:
    """The three robot cameras as MolmoAct2 reads them (module docstring): ``native`` = the agents' RobotCameras
    renders centre-cropped to 640 x 360; ``molmoact2`` = the reference-rig FOV / top-camera ablation."""

    def __init__(self, robot_cameras=None, render_model=None, profile: str = "native", base_bodies=None):
        if profile not in CAMERA_PROFILES:
            raise ValueError(f"camera profile must be one of {CAMERA_PROFILES}, not {profile!r}")
        self.profile, self.robot_cameras = profile, robot_cameras
        self.reference = None
        if profile == "molmoact2":
            from cooke.robot.vla_policy_client import YamCameras

            import mujoco

            option = mujoco.MjvOption()
            option.geomgroup[:] = [0, 1, 1, 0, 0, 0]
            self.reference = YamCameras(
                render_model, VLA_IMAGE[1], VLA_IMAGE[0], "molmoact2", scene_option=option, base_bodies=base_bodies
            )
            self._data = mujoco.MjData(self.reference.model)

    @staticmethod
    def crop(image: np.ndarray) -> np.ndarray:
        """Centre strip of the VLA's aspect ratio, resized to 640 x 360 when the width differs."""
        h, w = image.shape[:2]
        want = int(round(w * VLA_IMAGE[1] / VLA_IMAGE[0]))
        top = max(0, (h - want) // 2)
        strip = image[top : top + want]
        if strip.shape[1] != VLA_IMAGE[0]:
            from PIL import Image

            strip = np.asarray(Image.fromarray(strip).resize(VLA_IMAGE))
        return np.ascontiguousarray(strip)

    def render(self, data) -> list[np.ndarray]:
        """[top, left wrist, right wrist] uint8 RGB at 640 x 360 from ``data`` (for ``molmoact2``: data of the render
        model the profile was built on)."""
        if self.reference is not None:
            import mujoco

            self._data.qpos[:] = data.qpos
            self._data.qvel[:] = 0
            self._data.mocap_pos[:] = data.mocap_pos
            self._data.mocap_quat[:] = data.mocap_quat
            mujoco.mj_forward(self.reference.model, self._data)
            return self.reference.render(self._data)
        images = self.robot_cameras.render(self.robot_cameras.snapshot())
        return [self.crop(np.asarray(images[name], np.uint8)) for name in CAMERA_ORDER]


@dataclass
class StreamStats:
    ticks: int = 0
    blocked_ticks: dict = field(default_factory=lambda: {s: 0 for s in SIDES})
    block_events: list = field(default_factory=list)
    lag_rad: list = field(default_factory=list)
    clipped_rad: list = field(default_factory=list)

    def to_dict(self) -> dict:
        lag, clip = np.asarray(self.lag_rad or [0.0]), np.asarray(self.clipped_rad or [0.0])
        return dict(
            ticks=self.ticks,
            blocked_ticks=dict(self.blocked_ticks),
            blocked_share={s: round(v / max(self.ticks, 1), 4) for s, v in self.blocked_ticks.items()},
            block_events=len(self.block_events),
            block_contacts=sorted({c for _, _, c in self.block_events}),
            target_lag_rad=dict(mean=round(float(lag.mean()), 4), p95=round(float(np.percentile(lag, 95)), 4)),
            limit_clip_rad=dict(mean=round(float(clip.mean()), 4), max=round(float(clip.max()), 4)),
        )


def _streaming_class(cls):
    """The executor's class with ``busy`` also True while the VLA plays a chunk, so every runner reading
    ``executor.busy`` (the person's view of a moving robot, activity records, retry guards) sees the VLA's motion as it
    sees an agent's motion. One subclass per executor class, made once."""
    cached = _STREAMING.get(cls)
    if cached is None:

        class Streaming(cls):
            vla_moving = False

            @property
            def busy(self) -> bool:
                return self.motion is not None or self.vla_moving

        Streaming.__name__ = Streaming.__qualname__ = f"VlaStreaming{cls.__name__}"
        cached = _STREAMING[cls] = Streaming
    return cached


_STREAMING: dict = {}


class JointStreamExecutor:
    """Absolute joint targets streamed through the EefExecutor's guarded tracker (module docstring)."""

    def __init__(self, executor):
        if not getattr(type(executor), "vla_moving", None) is False:
            executor.__class__ = _streaming_class(type(executor))
        self.executor, self.tracker = executor, executor.tracker
        self.goal: dict[int, np.ndarray] | None = None
        self.blocked_s = {s: 0.0 for s in SIDES}
        self.stats = StreamStats()
        self.interrupt: str | None = None

    def start(self) -> None:
        """Commanded joints at the measured state, both arms latched to stream (EefExecutor.resync + aim)."""
        self.executor.resync()
        for index, side in enumerate(self.executor.sides):
            self.tracker.aim(index, *self.executor.measured_tcp(side))
        self.goal = {i: arm.q.copy() for i, arm in enumerate(self.tracker.arms)}

    def command(self, action) -> None:
        """One 14-D action: arm joint goals (clipped by the tracker) and finger goals (FingerCommand ramp)."""
        joints, grips = split_action(action)
        lag, clipped = 0.0, 0.0
        for side in SIDES:
            index = self.executor.index(side)
            arm = self.tracker.arms[index]
            q = joints[side]
            inside = np.clip(q, arm.low, arm.high)
            clipped = max(clipped, float(np.max(np.abs(q - inside))))
            lag = max(lag, float(np.max(np.abs(inside - arm.q))))
            self.goal[index] = q
            arm.finger.set_goal(metres=gripper_target(arm.spec, grips[side]))
            self.executor.jaw_goal[side] = grips[side]
        self.stats.lag_rad.append(lag)
        self.stats.clipped_rad.append(clipped)

    def hold(self) -> None:
        """Hold the commanded joints (no new action: between calls, or after a block)."""
        if self.goal is not None:
            self.goal = {i: arm.q.copy() for i, arm in enumerate(self.tracker.arms)}

    def update(self, targets: dict, t: float) -> None:
        """One control tick (CONTROL_DT): the guarded step toward the goals, fingers, joint targets into ``targets``.
        A jaw-only motion a runner started on the executor (Cleanup's release on pull: ``open_jaw``) is applied as a
        finger goal at once and cleared; the VLA's next action commands the jaw again."""
        motion = self.executor.motion
        if motion is not None:
            for side, (_, value) in motion.jaws.items():
                arm = self.tracker.arms[self.executor.index(side)]
                arm.finger.set_goal(metres=gripper_target(arm.spec, value))
                self.executor.jaw_goal[side] = float(value)
            self.executor.motion = None
        tracker = self.tracker
        tracker.shared_execution_guard = getattr(self.executor, "shared_execution_guard", None)
        tracker.drive(targets, dict(self.goal) if self.goal is not None else None)
        self.stats.ticks += 1
        for index, side in enumerate(self.executor.sides):
            arm = tracker.arms[index]
            if arm.blocked:
                self.stats.blocked_ticks[side] += 1
                self.blocked_s[side] += CONTROL_DT
                if self.blocked_s[side] >= BLOCKED_S and self.interrupt is None:
                    contact = tracker.contact.get(index, "contact")
                    self.stats.block_events.append((round(float(t), 3), side, contact))
                    self.interrupt = f"{side} arm held by the guard: {contact}"
            else:
                self.blocked_s[side] = 0.0

    def take_interrupt(self) -> str | None:
        reason, self.interrupt = self.interrupt, None
        if reason:
            self.tracker.contact.clear()
            for side in SIDES:
                self.blocked_s[side] = 0.0
        return reason


def vla_metadata(backend: str = "molmoact2") -> dict:
    info = backend_info(backend)
    extra = {} if backend == "molmoact2" else dict(backend=backend)
    return dict(
        **extra,
        model=info["model"],
        revision=info["revision"],
        norm_tag=info["norm_tag"],
        license=info["license"],
        action_hz=ACTION_HZ,
        horizon=HORIZON,
        image=list(VLA_IMAGE),
        camera_order=dict(top="cam_head", left="cam_left_wrist", right="cam_right_wrist"),
        state="[L joint1..6 rad, L grip fraction open (q/gripper_open), R joint1..6, R grip]",
        gripper_command=f"fraction x gripper_open (the state's inverse); below {SQUEEZE_BELOW} the drive's closed end",
        execution=(
            "absolute joint targets at 30 Hz through ArmTracker.drive joint_targets: real joint limits, MAX_LEAD "
            f"0.15 rad, 2 rad/s ramp, penetration guard, shared_execution_guard; an arm held {BLOCKED_S} s ends the "
            "chunk"
        ),
        control_dt=CONTROL_DT,
        ticks_per_action=int(round(1.0 / (ACTION_HZ * CONTROL_DT))) if CONTROL_DT else None,
        step_s=me.STEP_S,
        note=f"{math.ceil(HORIZON / ACTION_HZ * 1000)} ms of actions per call",
    )
