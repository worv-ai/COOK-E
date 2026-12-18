"""Our dual I2RT YAM (the kitchen rig) as an observation/action source for the official VLA policy servers.

Two VLAs, each through its own repository's official server and client code (vendored, unmodified):

- **MolmoAct2-BimanualYAM** (``third_party/molmoact2``): FastAPI ``/act`` server ``examples/yam/host_server_yam.py``
  (port 8202), json_numpy wire format. The client is the official ``sim_eval.inference.client._MolmoActHTTPClient``
  with the YAM schema; our state is already in its layout, so no state/action adapter is set.
- **π0.5 on YAM** (``third_party/yam_openpi``, TRI's YAM fork of openpi): websocket server ``scripts/serve_policy.py``
  (port 8000) with a ``pi05_yam*`` config; the client is the official ``openpi_client.WebsocketClientPolicy`` with
  ``image_tools.resize_with_pad`` to 224, as in ``docs/remote_inference.md``.

Both models use the same 14-D absolute joint space as the real YAM (docs/paper/ace_vla_interfaces.md):
``[L joint1..6, L grip, R joint1..6, R grip]``, radians, grip as a fraction open (1 = open, 0 = closed). Our YAM is the
official I2RT ``yam/v1`` kinematics (``yam_robodojo.urdf``: same joint axes, origins and limits), so joint angles pass
through unchanged; the grip maps onto the prismatic finger joint ``joint7`` (open at ``ArmSpec.gripper_open``, -0.04695 m,
closed at 0).

Cameras: MolmoAct2 ``[top, left, right]`` = our ``cam_head``, ``cam_left_wrist``, ``cam_right_wrist`` (left = the
robot's left, as in our rig). Profile ``native`` renders the rig's own cameras (the benchmark's views); ``molmoact2``
re-renders them with the MolmoAct2 reference rig's pinhole fields of view and top-camera pose (sim_eval/robots/
bimanual_yam.py), for an ablation of the camera gap only.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
MOLMOACT2_ROOT = REPO / "third_party" / "molmoact2"
OPENPI_CLIENT_SRC = REPO / "third_party" / "yam_openpi" / "packages" / "openpi-client" / "src"

SIDES = ("left", "right")
STATE_DIM = 14
YAM_CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")

MOLMOACT2_IMAGE = (360, 640)
MOLMOACT2_TOP_HFOV, MOLMOACT2_WRIST_HFOV = 69.4, 87.0
MOLMOACT2_TOP_POS = (0.15, 0.0, 0.8)
MOLMOACT2_TOP_PITCH_DEG = 80.0
PI05_IMAGE = 224


def vfov_from_hfov(hfov_deg: float, width: int, height: int) -> float:
    """Vertical field of view (MuJoCo ``fovy``) of a pinhole camera with horizontal FOV ``hfov_deg``."""
    return math.degrees(2.0 * math.atan(math.tan(math.radians(hfov_deg) / 2.0) * height / width))


@dataclass
class YamJointMap:
    """Where the 14-D VLA vector lives in our MuJoCo model: joint names per side and the finger joint's open value."""

    arm_joints: dict[str, tuple[str, ...]]
    finger_joint: dict[str, str]
    gripper_open: float
    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)

    @classmethod
    def from_spec(cls, model, spec) -> "YamJointMap":
        arms = {a.side: a for a in spec.arms}
        arm_joints = {s: tuple(arms[s].arm_joints) for s in SIDES}
        finger = {s: arms[s].finger_joints[0] for s in SIDES}
        ranges = {}
        for s in SIDES:
            for name in (*arm_joints[s], finger[s]):
                j = model.joint(name).id
                ranges[name] = (float(model.jnt_range[j][0]), float(model.jnt_range[j][1]))
        return cls(arm_joints, finger, float(arms["left"].gripper_open), ranges)

    def grip_fraction(self, finger_q: float) -> float:
        """Finger joint position -> fraction open (1 open, 0 closed), as the real YAM's ``gripper.pos``."""
        return float(np.clip(finger_q / self.gripper_open, 0.0, 1.0))

    def finger_metres(self, fraction_open: float) -> float:
        """Fraction open (1 open, 0 closed) -> finger joint target in metres."""
        return float(np.clip(fraction_open, 0.0, 1.0)) * self.gripper_open

    def state(self, model, data) -> np.ndarray:
        """The 14-D state ``[L joint1..6, L grip, R joint1..6, R grip]`` (radians; grip fraction open)."""
        out = np.empty(STATE_DIM, np.float32)
        for k, s in enumerate(SIDES):
            q = [float(data.qpos[model.jnt_qposadr[model.joint(n).id]]) for n in self.arm_joints[s]]
            out[7 * k : 7 * k + 6] = q
            out[7 * k + 6] = self.grip_fraction(
                float(data.qpos[model.jnt_qposadr[model.joint(self.finger_joint[s]).id]])
            )
        return out

    def targets(self, action) -> tuple[dict[str, float], dict[str, float]]:
        """A 14-D action -> (arm joint targets, clipped to the joint ranges; finger targets in metres per side)."""
        a = np.asarray(action, np.float64).reshape(-1)
        if a.shape[0] < STATE_DIM or not np.all(np.isfinite(a[:STATE_DIM])):
            raise ValueError(f"VLA action must be {STATE_DIM} finite numbers, got {a.shape}")
        joints, fingers = {}, {}
        for k, s in enumerate(SIDES):
            for i, name in enumerate(self.arm_joints[s]):
                low, high = self.ranges[name]
                joints[name] = float(np.clip(a[7 * k + i], low, high))
            fingers[s] = self.finger_metres(a[7 * k + 6])
        return joints, fingers


class YamCameras:
    """Renders the rig's three cameras for a VLA. ``profile``: ``native`` (the rig's cameras as built) or
    ``molmoact2`` (same mounts, MolmoAct2 reference FOVs, top camera moved to the reference pose)."""

    def __init__(self, render_model, height: int, width: int, profile: str = "native", scene_option=None,
                 base_bodies: tuple[str, str] | None = None):  # fmt: skip
        if profile not in ("native", "molmoact2"):
            raise ValueError(f"camera profile must be native or molmoact2, not {profile!r}")
        self.model = copy.deepcopy(render_model) if profile == "molmoact2" else render_model
        self.profile = profile
        self.renderer = mujoco.Renderer(self.model, height, width)
        self.option = mujoco.MjvOption()
        if scene_option is not None:
            self.option.geomgroup[:] = scene_option.geomgroup
        self.option.sitegroup[:] = 0
        self.ids = [self.model.camera(c).id for c in YAM_CAMERAS]
        self.base_bodies = base_bodies
        if profile == "molmoact2":
            m = self.model
            m.cam_fovy[self.ids[0]] = vfov_from_hfov(MOLMOACT2_TOP_HFOV, width, height)
            for cid in self.ids[1:]:
                m.cam_fovy[cid] = vfov_from_hfov(MOLMOACT2_WRIST_HFOV, width, height)

    def _place_top(self, data) -> None:
        """Move cam_head to the MolmoAct2 reference pose relative to the two arm bases (render model only)."""
        m = self.model
        cid = self.ids[0]
        left, right = (data.xpos[m.body(b).id] for b in self.base_bodies)
        centre = (left + right) / 2.0
        body = int(m.cam_bodyid[cid])
        rb, rpos = data.xmat[body].reshape(3, 3), data.xpos[body]
        lateral = (left - right) / np.linalg.norm(left - right)
        forward = np.cross(lateral, np.array([0.0, 0.0, 1.0]))
        fx, ly, uz = MOLMOACT2_TOP_POS
        world = centre + fx * forward + ly * lateral + np.array([0.0, 0.0, uz])
        pitch = math.radians(MOLMOACT2_TOP_PITCH_DEG)
        view = math.cos(pitch) * forward - math.sin(pitch) * np.array([0.0, 0.0, 1.0])
        right_axis = -lateral
        up = np.cross(right_axis, view)
        rot_world = np.column_stack([right_axis, up, -view])
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, (rb.T @ rot_world).reshape(-1))
        m.cam_pos[cid] = rb.T @ (world - rpos)
        m.cam_quat[cid] = quat
        mujoco.mj_camlight(m, data)

    def render(self, data) -> list[np.ndarray]:
        """[top, left wrist, right wrist] uint8 RGB images at the renderer's size."""
        if self.profile == "molmoact2" and self.base_bodies is not None:
            self._place_top(data)
        out = []
        for cid in self.ids:
            self.renderer.update_scene(data, camera=cid, scene_option=self.option)
            out.append(self.renderer.render().copy())
        return out

    def close(self) -> None:
        self.renderer.close()


def _molmoact2_client_class():
    """The official MolmoAct2 HTTP client (chunk buffering, json_numpy wire format) with the YAM schema and no adapter:
    our state is already ``[L joints, L grip, R joints, R grip]`` with grip 1 = open, and actions are used as is."""
    if str(MOLMOACT2_ROOT) not in sys.path:
        sys.path.insert(0, str(MOLMOACT2_ROOT))
    from sim_eval.inference.client import _MolmoActHTTPClient  # noqa: E402
    from sim_eval.inference.common import MOLMOACT2_SCHEMAS  # noqa: E402

    class OurYamMolmoAct2Client(_MolmoActHTTPClient):
        schema = MOLMOACT2_SCHEMAS["yam"]
        state_adapter = None
        action_adapter = None

    return OurYamMolmoAct2Client


class MolmoAct2Policy:
    """MolmoAct2-BimanualYAM through ``examples/yam/host_server_yam.py``'s ``/act``."""

    name = "molmoact2"
    image_size = MOLMOACT2_IMAGE

    def __init__(self, url: str = "http://localhost:8202/act", n_action_steps: int | None = None,
                 request_timeout: float = 120.0):  # fmt: skip
        self.client = _molmoact2_client_class()(url, n_action_steps=n_action_steps, request_timeout=request_timeout)
        self.url = url

    def reset(self) -> None:
        self.client.reset()

    def next_action(self, images: list[np.ndarray], state: np.ndarray, instruction: str) -> np.ndarray:
        obs = {"state": np.asarray(state, np.float32)}
        for key, image in zip(self.client.schema.camera_keys, images):
            obs[key] = image
        return np.asarray(self.client.infer(obs, instruction), np.float32)

    @property
    def pending(self) -> int:
        return len(self.client._queue)


class Pi05YamPolicy:
    """π0.5 on YAM through yam_openpi's websocket ``serve_policy.py`` (``pi05_yam_base`` / a ``pi05_yam*`` config)."""

    name = "pi05-yam"
    image_size = (480, 640)

    def __init__(self, host: str = "localhost", port: int = 8000, n_action_steps: int | None = None):
        if str(OPENPI_CLIENT_SRC) not in sys.path:
            sys.path.insert(0, str(OPENPI_CLIENT_SRC))
        from openpi_client import image_tools, websocket_client_policy  # noqa: E402

        self.image_tools = image_tools
        self.client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)
        self.metadata = self.client.get_server_metadata()
        self.n_action_steps = n_action_steps
        self._queue: list[np.ndarray] = []

    def reset(self) -> None:
        self._queue.clear()

    def next_action(self, images: list[np.ndarray], state: np.ndarray, instruction: str) -> np.ndarray:
        if not self._queue:
            prep = lambda im: self.image_tools.convert_to_uint8(  # noqa: E731
                self.image_tools.resize_with_pad(im, PI05_IMAGE, PI05_IMAGE)
            )
            top, left, right = images
            obs = {
                "observation/image_head": prep(top),
                "observation/image_left_wrist": prep(left),
                "observation/image_right_wrist": prep(right),
                "observation/state": np.asarray(state, np.float32),
                "prompt": instruction,
            }
            chunk = np.asarray(self.client.infer(obs)["actions"], np.float32)
            if chunk.ndim == 1:
                chunk = chunk[None]
            n = self.n_action_steps or len(chunk)
            self._queue = [a[:STATE_DIM] for a in chunk[: max(1, n)]]
        return self._queue.pop(0)

    @property
    def pending(self) -> int:
        return len(self._queue)


def make_policy(name: str, url: str | None = None, n_action_steps: int | None = None):
    """``molmoact2`` (url ``http://host:8202/act``) or ``pi05-yam`` (url ``host:port``, default ``localhost:8000``)."""
    if name == "molmoact2":
        return MolmoAct2Policy(url or "http://localhost:8202/act", n_action_steps=n_action_steps)
    if name == "pi05-yam":
        host, _, port = (url or "localhost:8000").replace("ws://", "").partition(":")
        return Pi05YamPolicy(host or "localhost", int(port or 8000), n_action_steps=n_action_steps)
    raise ValueError(f"unknown VLA {name!r}; choose molmoact2 or pi05-yam")


class VlaArmDriver:
    """Plays a VLA's absolute joint actions on the rig at the policy's control rate.

    Every control tick ``update(targets, fingers)`` writes the current action's arm joint targets into ``targets`` (the
    battery's joint-target dict) and the finger goals into the rig's ``FingerCommand`` per side. A new action is
    requested every ``1 / hz`` seconds of simulation time; the policy buffers its own chunk (its ``n_action_steps``).
    ``max_joint_step`` (rad per action) clips the jump from the current joint position, a safety bound for
    out-of-distribution outputs; ``None`` keeps the model's actions as they are.
    """

    def __init__(self, policy, joint_map: YamJointMap, cameras: YamCameras, hz: float = 30.0,
                 max_joint_step: float | None = None):  # fmt: skip
        self.policy, self.map, self.cameras = policy, joint_map, cameras
        self.period = 1.0 / float(hz)
        self.max_joint_step = max_joint_step
        self.next_t: float | None = None
        self.instruction = ""
        self.joints: dict[str, float] = {}
        self.fingers: dict[str, float] = {}
        self.steps = 0
        self.requests = 0
        self.log: list[dict] = []

    def start(self, instruction: str) -> None:
        self.instruction = instruction
        self.policy.reset()
        self.next_t = None

    def update(self, model, data, render_data, targets: dict, finger_commands: dict) -> None:
        """``render_data``: the data the cameras render (or a callable returning it, called only when the policy needs
        new images, e.g. the avatar view's ``sync``)."""
        now = float(data.time)
        if self.next_t is None or now >= self.next_t - 1e-9:
            self.next_t = now + self.period if self.next_t is None else self.next_t + self.period
            state = self.map.state(model, data)
            fresh = self.policy.pending == 0
            if fresh:
                images = self.cameras.render(render_data() if callable(render_data) else render_data)
            else:
                images = [None, None, None]
            if fresh:
                self.requests += 1
            action = self.policy.next_action(images, state, self.instruction)
            joints, fingers = self.map.targets(action)
            if self.max_joint_step is not None:
                cur = {n: float(data.qpos[model.jnt_qposadr[model.joint(n).id]]) for n in joints}
                joints = {n: cur[n] + float(np.clip(q - cur[n], -self.max_joint_step, self.max_joint_step))
                          for n, q in joints.items()}  # fmt: skip
            self.joints, self.fingers = joints, fingers
            self.steps += 1
            if fresh:
                self.log.append(dict(t=round(now, 3), state=state.round(4).tolist(), action=np.asarray(action)
                                     .round(4).tolist()[:STATE_DIM]))  # fmt: skip
        targets.update(self.joints)
        for side, metres in self.fingers.items():
            command = finger_commands.get(side)
            if command is not None:
                command.set_goal(metres=metres)
