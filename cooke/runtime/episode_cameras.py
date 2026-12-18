"""Headless RGB observations from fixed and body-mounted simulation cameras."""

from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from cooke.human.gr1_grasp import (
    DEFAULT_WRIST_CAMERA_FOV,
    DEFAULT_WRIST_CAMERA_OFFSET,
    gr1_wrist_camera,
)

PANDA_CAMERA_NAMES = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
GR1_WRIST_BODIES = {"gr1_left_wrist": ("left_eef", "left"), "gr1_right_wrist": ("right_eef", "right")}


@dataclass(frozen=True)
class Gr1WristCameras:
    """GR1 wrist camera placement, identical to the Viser wrist panels (``--gr1-wrist-camera-offset/-fov``)."""

    offset: tuple[float, float, float] = DEFAULT_WRIST_CAMERA_OFFSET
    fov: float = DEFAULT_WRIST_CAMERA_FOV

    def __post_init__(self):
        if len(self.offset) != 3 or not np.all(np.isfinite(self.offset)):
            raise ValueError("GR1 wrist camera offset must be three finite metres (side, above, back)")
        if not np.isfinite(self.fov) or not 10.0 <= float(self.fov) <= 170.0:
            raise ValueError("GR1 wrist camera fov must be between 10 and 170 degrees")

    def to_dict(self):
        return {"offset": [float(v) for v in self.offset], "fov": float(self.fov)}

    @classmethod
    def from_dict(cls, values):
        values = dict(values or {})
        if "offset" in values:
            values["offset"] = tuple(float(v) for v in values["offset"])
        return cls(**values)


def _euler_zyx(yaw, pitch, roll):
    """Rz(yaw) @ Ry(pitch) @ Rx(roll), angles in degrees."""
    y, p, r = np.radians([yaw, pitch, roll])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    return rz @ ry @ rx


def _quat(rotation):
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(rotation, dtype=float).ravel())
    return tuple(float(x) for x in quat)


@dataclass(frozen=True)
class TopDownCamera:
    """Fixed camera above the shared counter, looking straight down (kitchen layout frame, floor z = 0).

    The image's up direction is kitchen +y (toward the Panda side of the island) rotated by ``yaw``. Recorded as
    ``top_down`` and exported as ``observation.images.top_down``; skipped in scenes without an ``hri_kitchen`` body.
    """

    offset: tuple[float, float, float] = (-0.3, 0.05, 2.4)
    yaw: float = 0.0
    fov: float = 70.0

    def __post_init__(self):
        if len(self.offset) != 3 or not np.all(np.isfinite(self.offset)):
            raise ValueError("Top-down camera offset must be three finite metres in the kitchen frame")
        if not np.isfinite(self.yaw) or not -180 <= self.yaw <= 180:
            raise ValueError("Top-down camera yaw must be finite degrees in [-180, 180]")
        if not np.isfinite(self.fov) or not 1 <= self.fov <= 170:
            raise ValueError("Top-down camera fov must be in [1, 170] degrees")

    def definitions(self, name="top_down"):
        return {name: ("hri_kitchen", tuple(self.offset), _quat(_euler_zyx(self.yaw, 0.0, 0.0)), self.fov)}

    def to_dict(self):
        return {"offset": [float(v) for v in self.offset], "yaw": float(self.yaw), "fov": float(self.fov)}

    @classmethod
    def from_dict(cls, values):
        values = dict(values or {})
        if "offset" in values:
            values["offset"] = tuple(float(v) for v in values["offset"])
        return cls(**values)


@dataclass(frozen=True)
class HumanObliqueCamera:
    """Fixed view of hands and counter, in kitchen coordinates (metres, floor z = 0).

    ``target`` is a fixed look-at point, not a tracked human body. FOV is vertical
    degrees; the camera uses kitchen +z as its reference up direction.
    """

    offset: tuple[float, float, float] = (0.95, 0.15, 1.65)
    target: tuple[float, float, float] = (-0.3, -0.25, 1.05)
    fov: float = 50.0

    def __post_init__(self):
        if any(len(value) != 3 or not np.all(np.isfinite(value)) for value in (self.offset, self.target)):
            raise ValueError("Human oblique camera offset and target must be three finite metres")
        direction = np.asarray(self.target) - np.asarray(self.offset)
        if np.linalg.norm(direction[:2]) < 1e-6:
            raise ValueError("Human oblique camera needs a nonvertical viewing direction")
        if not np.isfinite(self.fov) or not 1 <= self.fov <= 170:
            raise ValueError("Human oblique camera fov must be in [1, 170] degrees")

    @classmethod
    def left(cls):
        """Default opposite-side placement, mirrored about kitchen x = -0.3 m."""
        return cls(offset=(-1.55, 0.15, 1.65))

    def definitions(self, name="human_right"):
        forward = np.asarray(self.target) - np.asarray(self.offset)
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        rotation = np.column_stack((right, up, -forward))
        return {name: ("hri_kitchen", tuple(self.offset), _quat(rotation), self.fov)}

    def to_dict(self):
        return {"offset": list(self.offset), "target": list(self.target), "fov": float(self.fov)}

    @classmethod
    def from_dict(cls, values):
        values = dict(values or {})
        for key in ("offset", "target"):
            if key in values:
                values[key] = tuple(float(v) for v in values[key])
        return cls(**values)


@dataclass(frozen=True)
class FixedCameras:
    """Extra named fixed cameras (a scenario's ``cameras:`` section, kitchen/scene_cameras.py): each a look-at camera
    like :class:`HumanObliqueCamera`, in kitchen coordinates (parent body ``hri_kitchen``). ``cameras`` is
    ((name, HumanObliqueCamera), ...); recorded under those names."""

    cameras: tuple = ()

    def __post_init__(self):
        names = [name for name, _ in self.cameras]
        if len(set(names)) != len(names):
            raise ValueError("Fixed camera names must be unique")
        for name, camera in self.cameras:
            if not isinstance(camera, HumanObliqueCamera):
                raise ValueError(f"Fixed camera {name}: a HumanObliqueCamera (offset, target, fov)")

    def definitions(self):
        out = {}
        for name, camera in self.cameras:
            out.update(camera.definitions(name))
        return out

    def to_dict(self):
        return {name: camera.to_dict() for name, camera in self.cameras}

    @classmethod
    def from_dict(cls, values):
        return cls(tuple((name, HumanObliqueCamera.from_dict(v)) for name, v in (values or {}).items()))


@dataclass(frozen=True)
class PandaCameras:
    """Placement of the Panda cameras recorded and exported for the HRI benchmark.

    Defaults reproduce RoboCasa v1.0's PandaOmron cameras exactly (ep_meta ``cam_configs``): two agentview cameras on
    the arm mount (``panda_base``, robosuite's ``mobilebase0_support``) and an eye-in-hand camera on ``panda_hand``.
    Agentview angles are given for the LEFT camera; the right camera mirrors the y offset, the toe-in yaw and the roll.
    """

    agentview_offset: tuple[float, float, float] = (-0.5, 0.35, 1.05)
    agentview_yaw: float = 12.15
    agentview_pitch: float = 32.47
    agentview_roll: float = 0.92
    agentview_fov: float = 60.0
    wrist_offset: tuple[float, float, float] = (0.05, 0.0, 0.0)
    wrist_tilt: float = 0.0
    wrist_fov: float = 75.0

    def __post_init__(self):
        values = (*self.agentview_offset, *self.wrist_offset)
        angles = (self.agentview_yaw, self.agentview_pitch, self.agentview_roll, self.wrist_tilt)
        if len(self.agentview_offset) != 3 or len(self.wrist_offset) != 3 or not np.all(np.isfinite(values)):
            raise ValueError("Panda camera offsets must be three finite metres each")
        if not np.all(np.isfinite(angles)) or not all(-180 <= a <= 180 for a in angles):
            raise ValueError("Panda camera angles must be finite degrees in [-180, 180]")
        if not all(np.isfinite(f) and 1 <= f <= 170 for f in (self.agentview_fov, self.wrist_fov)):
            raise ValueError("Panda camera fields of view must be in [1, 170] degrees")

    def definitions(self):
        """MuJoCo-convention cameras {name: (parent body, pos, quat wxyz, fovy)}, see ``mounted_camera_poses``."""
        base = np.column_stack([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
        x, y, z = self.agentview_offset
        cameras = {}
        for name, side in (("robot0_agentview_left", 1.0), ("robot0_agentview_right", -1.0)):
            rotation = _euler_zyx(-side * self.agentview_yaw, self.agentview_pitch, -side * self.agentview_roll) @ base
            cameras[name] = ("panda_base", (x, side * y, z), _quat(rotation), self.agentview_fov)
        wrist = _euler_zyx(0.0, self.wrist_tilt, 0.0) @ np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        cameras["robot0_eye_in_hand"] = ("panda_hand", tuple(self.wrist_offset), _quat(wrist), self.wrist_fov)
        return cameras

    def to_dict(self):
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, values):
        values = dict(values or {})
        for key in ("agentview_offset", "wrist_offset"):
            if key in values:
                values[key] = tuple(float(v) for v in values[key])
        return cls(**values)


def model_camera_pose(model, data, camera_id):
    """(eye, forward, up, fovy) of a camera the model defines (MJCF ``<camera>``, fixed mode), from its parent body's
    ``data.xpos / xmat`` and ``model.cam_pos / cam_quat / cam_fovy``. ``data.cam_xpos`` is not used: ``mj_kinematics``
    (all a replayed recording state gets) does not update it."""
    camera_id = int(camera_id)
    body = int(model.cam_bodyid[camera_id])
    rotation = data.xmat[body].reshape(3, 3)
    local = np.zeros(9)
    mujoco.mju_quat2Mat(local, np.asarray(model.cam_quat[camera_id], dtype=float))
    camera = rotation @ local.reshape(3, 3)
    eye = data.xpos[body] + rotation @ np.asarray(model.cam_pos[camera_id], dtype=float)
    return eye, -camera[:, 2], camera[:, 1], float(model.cam_fovy[camera_id])


@dataclass(frozen=True)
class ModelCameras:
    """Cameras the scene model defines itself, recorded under their model names: the dual-arm kitchen robots' RoboDojo
    cameras (``kitchen_robots.KitchenRobot.cameras``: cam_head, cam_left_wrist, cam_right_wrist; ``--kitchen-robot``).

    Posed by :func:`model_camera_pose`; a name the model lacks is skipped. ``templates`` gives each camera's RoboDojo
    camera template (``kitchen_robots.CAMERA_TEMPLATES``), so the recorder can state RoboDojo's K at the recorded size
    (``kitchen_robots.pinhole(template, width, height)``).
    """

    names: tuple[str, ...] = ()
    templates: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if not all(isinstance(name, str) and name for name in self.names) or len(set(self.names)) != len(self.names):
            raise ValueError("Model camera names must be distinct non-empty strings")
        if any(name not in self.names for name, _ in self.templates):
            raise ValueError("Model camera templates must name recorded cameras")

    @classmethod
    def for_robot(cls, robot):
        """The cameras of a kitchen robot (a ``kitchen_robots`` name or ``KitchenRobot``): its head camera on the
        RIG's head template, the wrist cameras on its wrist template."""
        from cooke.robot.kitchen_robots import RIG, robot_spec

        spec = robot_spec(robot) if isinstance(robot, str) else robot
        wrists = {arm.wrist_camera for arm in spec.arms}
        templates = tuple(
            (name, RIG.head_template if name == RIG.head_camera else RIG.wrist_template)
            for name in spec.cameras
            if name == RIG.head_camera or name in wrists
        )
        return cls(names=tuple(spec.cameras), templates=templates)

    def poses(self, model, data):
        poses = {}
        for name in self.names:
            camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if camera >= 0:
                poses[name] = model_camera_pose(model, data, camera)
        return poses

    def intrinsics(self, width, height):
        """{name: RoboDojo pinhole at width x height} of the cameras with a template (JSON-ready, K as lists)."""
        from cooke.robot.kitchen_robots import pinhole

        out = {}
        for name, template in self.templates:
            values = pinhole(template, width, height)
            out[name] = dict({k: v for k, v in values.items() if k != "K"}, template=template, K=values["K"].tolist())
        return out

    def to_dict(self):
        return {"names": list(self.names), "templates": {name: template for name, template in self.templates}}

    @classmethod
    def from_dict(cls, values):
        values = dict(values or {})
        return cls(
            names=tuple(values.get("names") or ()),
            templates=tuple((str(k), str(v)) for k, v in (values.get("templates") or {}).items()),
        )


def _triple(values, label):
    if len(values) != 3 or not np.all(np.isfinite(values)):
        raise ValueError(f"{label} must be three finite numbers")
    return tuple(float(v) for v in values)


@dataclass(frozen=True)
class ThirdPersonCamera:
    """Fixed world camera behind GR1's left shoulder (world = GR1 spawn frame), recorded as ``third_person``."""

    eye: tuple[float, float, float] = (-1.8, -2.2, 1.5)
    target: tuple[float, float, float] = (1.3, 0.0, 0.0)
    fov: float = 60.0

    def __post_init__(self):
        _triple(self.eye, "Third-person camera eye")
        _triple(self.target, "Third-person camera target")
        if not np.isfinite(self.fov) or not 1 <= self.fov <= 170:
            raise ValueError("Third-person camera fov must be in [1, 170] degrees")

    def pose(self):
        eye = np.array(self.eye, dtype=float)
        return eye, np.array(self.target, dtype=float) - eye, np.array([0.0, 0.0, 1.0]), float(self.fov)

    def to_dict(self):
        return {"eye": list(map(float, self.eye)), "target": list(map(float, self.target)), "fov": float(self.fov)}

    @classmethod
    def from_dict(cls, values):
        values = dict(values or {})
        for key in ("eye", "target"):
            if key in values:
                values[key] = tuple(float(v) for v in values[key])
        return cls(**values)


@dataclass(frozen=True)
class Gr1HeadCamera:
    """GR1 first-person camera on ``body`` (the Viser head view), recorded as ``gr1_head``.

    ``offset``, ``forward`` and ``up`` are in the body frame; ``hide_subtree`` makes the head (the body and its
    descendants) invisible in this camera only, as in Viser.
    """

    body: str = "head_pitch"
    offset: tuple[float, float, float] = (0.14, 0.0, 0.10)
    forward: tuple[float, float, float] = (1.0, 0.0, -1.0)
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    fov: float = 90.0
    hide_subtree: bool = True

    def __post_init__(self):
        for label in ("offset", "forward", "up"):
            _triple(getattr(self, label), f"GR1 head camera {label}")
        if not np.isfinite(self.fov) or not 1 <= self.fov <= 170:
            raise ValueError("GR1 head camera fov must be in [1, 170] degrees")

    def pose(self, model, data):
        """(eye, forward, up, fov) in the world, or None when the model has no such body."""
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.body)
        if body < 0:
            return None
        rotation = data.xmat[body].reshape(3, 3)
        return (
            data.xpos[body] + rotation @ np.array(self.offset, dtype=float),
            rotation @ np.array(self.forward, dtype=float),
            rotation @ np.array(self.up, dtype=float),
            float(self.fov),
        )

    def to_dict(self):
        return {
            "body": self.body,
            "offset": list(map(float, self.offset)),
            "forward": list(map(float, self.forward)),
            "up": list(map(float, self.up)),
            "fov": float(self.fov),
            "hide_subtree": bool(self.hide_subtree),
        }

    @classmethod
    def from_dict(cls, values):
        values = dict(values or {})
        for key in ("offset", "forward", "up"):
            if key in values:
                values[key] = tuple(float(v) for v in values[key])
        return cls(**values)


def camera_poses(
    model,
    data,
    panda=None,
    gr1_wrist=None,
    top_down=None,
    human_oblique=None,
    human_oblique_left=None,
    third_person=None,
    gr1_head=None,
    robot=None,
    fixed=None,
):
    """Return (eye, forward, up, vertical FOV degrees) in the simulation world.

    ``panda`` selects the Panda camera placement (``PandaCameras``; RoboCasa's mounts by default), ``gr1_wrist``
    the GR1 wrist cameras (``Gr1WristCameras``; the Viser wrist panels' placement by default) and ``top_down`` the
    fixed overhead camera (``TopDownCamera``; ``False`` leaves it out). ``human_oblique`` sets the fixed side view
    (``HumanObliqueCamera``; ``False`` leaves it out). ``human_oblique_left`` sets the opposite-side view, also
    independently disabled with ``False``. ``third_person`` (``ThirdPersonCamera``) and ``gr1_head``
    (``Gr1HeadCamera``, the Viser head view) default to their fixed placements; ``False`` leaves either out.
    ``robot`` (``ModelCameras``) adds the model's own robot cameras; None / ``False``: none. ``fixed``
    (``FixedCameras``) adds a scenario's extra named fixed cameras; None / ``False``: none.
    """
    poses = {}
    if third_person is not False:
        poses["third_person"] = (third_person or ThirdPersonCamera()).pose()
    if gr1_head is not False:
        head = (gr1_head or Gr1HeadCamera()).pose(model, data)
        if head is not None:
            poses["gr1_head"] = head
    wrist = gr1_wrist or Gr1WristCameras()
    for name, (body, side) in GR1_WRIST_BODIES.items():
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
        if body_id >= 0:
            poses[name] = gr1_wrist_camera(model, data, body_id, side, wrist.offset, wrist.fov)
    poses.update(mounted_camera_poses(model, data, (panda or PandaCameras()).definitions()))
    if top_down is not False:
        poses.update(mounted_camera_poses(model, data, (top_down or TopDownCamera()).definitions()))
    if human_oblique is not False:
        poses.update(mounted_camera_poses(model, data, (human_oblique or HumanObliqueCamera()).definitions()))
    if human_oblique_left is not False:
        poses.update(
            mounted_camera_poses(
                model, data, (human_oblique_left or HumanObliqueCamera.left()).definitions("human_left")
            )
        )
    if robot:
        poses.update(robot.poses(model, data))
    if fixed:
        poses.update(mounted_camera_poses(model, data, fixed.definitions()))
    return poses


def mounted_camera_poses(model, data, definitions):
    """Poses of MuJoCo-convention cameras {name: (parent body, pos, quat wxyz, fovy)} attached to bodies.

    A MuJoCo camera looks along its -z axis with +y up, so RoboCasa/robosuite camera definitions apply unchanged.
    Cameras whose parent body is absent from the model are skipped.
    """
    poses = {}
    for name, (body, pos, quat, fovy) in definitions.items():
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
        if body_id < 0:
            continue
        rotation = data.xmat[body_id].reshape(3, 3)
        local = np.zeros(9)
        mujoco.mju_quat2Mat(local, np.asarray(quat, dtype=float))
        camera = rotation @ local.reshape(3, 3)
        poses[name] = (data.xpos[body_id] + rotation @ np.asarray(pos, dtype=float), -camera[:, 2], camera[:, 1], fovy)
    return poses


def camera_definitions(
    panda=None,
    gr1_wrist=None,
    top_down=None,
    human_oblique=None,
    human_oblique_left=None,
    third_person=None,
    gr1_head=None,
    robot=None,
    fixed=None,
):
    """Every recorded camera's placement as JSON (manifest ``camera_definitions``); null = switched off.

    Arguments as :func:`camera_poses`; :func:`camera_settings_from_manifest` reads it back. ``robot`` (the model's
    robot cameras) is listed only when given, so a Panda episode's definitions keep their keys.
    """

    def entry(value, default):
        return None if value is False else (value or default).to_dict()

    definitions = {
        "third_person": entry(third_person, ThirdPersonCamera()),
        "gr1_head": entry(gr1_head, Gr1HeadCamera()),
        "gr1_wrist": entry(gr1_wrist, Gr1WristCameras()),
        "panda": entry(panda, PandaCameras()),
        "top_down": entry(top_down, TopDownCamera()),
        "human_oblique": entry(human_oblique, HumanObliqueCamera()),
        "human_oblique_left": entry(human_oblique_left, HumanObliqueCamera.left()),
    }
    if robot:
        definitions["robot"] = robot.to_dict()
    if fixed:
        definitions["fixed"] = fixed.to_dict()
    return definitions


_DEFINITION_KEYS = {
    "third_person": ("third_person", ThirdPersonCamera, None),
    "gr1_head": ("gr1_head", Gr1HeadCamera, None),
    "gr1_wrist": ("gr1_wrist", Gr1WristCameras, "gr1_wrist_cameras"),
    "panda": ("panda", PandaCameras, "panda_cameras"),
    "top_down": ("top_down", TopDownCamera, "top_down_camera"),
    "human_oblique": ("human_oblique", HumanObliqueCamera, "human_oblique_camera"),
    "human_oblique_left": ("human_oblique_left", HumanObliqueCamera, "human_oblique_left_camera"),
    "robot": ("robot", ModelCameras, None),
    "fixed": ("fixed", FixedCameras, None),
}
_ALWAYS_RECORDED = ("third_person", "gr1_head", "gr1_wrist", "panda")


def camera_settings_from_manifest(manifest):
    """:func:`camera_poses` keywords of an episode: ``camera_definitions`` when present, else the older per-camera
    manifest keys (absent or null top-down/human views = not recorded), else the defaults."""
    definitions = manifest.get("camera_definitions")
    settings = {}
    for key, (keyword, cls, legacy) in _DEFINITION_KEYS.items():
        if definitions is not None and key in definitions:
            value = definitions[key]
        elif legacy is not None and legacy in manifest:
            value = manifest[legacy]
        else:
            value = {} if key in _ALWAYS_RECORDED else None
        settings[keyword] = False if value is None else cls.from_dict(value)
    return settings


def camera_poses_from_manifest(manifest):
    """``poses(model, data)`` callable placing the cameras exactly as the episode recorded them."""
    from functools import partial

    return partial(camera_poses, **camera_settings_from_manifest(manifest))


def camera_calibration(eye, forward, up, fov, width, height):
    """(unit forward, right, up, calibration) of one camera, as recorded in frames.jsonl (OpenCV convention)."""
    forward = np.asarray(forward, dtype=float)
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((right, -up, forward))
    transform[:3, 3] = eye
    focal = height / (2 * np.tan(np.deg2rad(fov) / 2))
    calibration = {
        "T_world_camera": transform.tolist(),
        "K": [[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]],
    }
    return forward, right, up, calibration


def calibrations(poses, width, height, names=None):
    """frames.jsonl ``calibration`` for camera ``poses`` (name -> (eye, forward, up, fov)) without rendering."""
    return {
        name: camera_calibration(*pose, width, height)[3]
        for name, pose in poses.items()
        if names is None or name in names
    }


def hide_teleop_markers(model):
    """Zero the alpha of geoms on mocap ``*_target`` bodies (IK target markers). Returns the geom ids hidden."""
    hidden = []
    for geom in range(model.ngeom):
        body = int(model.geom_bodyid[geom])
        if model.body_mocapid[body] >= 0 and model.body(body).name.endswith("_target"):
            model.geom_rgba[geom, 3] = 0.0
            hidden.append(geom)
    return hidden


class EpisodeCameras:
    """An EGL context owned exclusively by the recorder thread, independent of Viser.

    ``supersample`` s renders each view at (s * width, s * height) and area-averages it down to (width, height); the
    calibration is that of the final image. ``names`` restricts rendering to those cameras.
    """

    def __init__(
        self,
        model,
        width,
        height,
        poses=camera_poses,
        panda=None,
        gr1_wrist=None,
        top_down=None,
        human_oblique=None,
        human_oblique_left=None,
        supersample=1,
        head=None,
        names=None,
        robot=None,
    ):
        from functools import partial
        import os

        if os.environ.get("MUJOCO_GL", "egl").lower() == "osmesa":
            from mujoco.osmesa import GLContext
        else:
            from mujoco.egl import GLContext

        if int(supersample) != supersample or not 1 <= supersample <= 4:
            raise ValueError("supersample must be an integer in [1, 4]")
        self.model, self.width, self.height = model, width, height
        self.supersample = int(supersample)
        self.names = None if names is None else set(names)
        if poses is camera_poses:
            poses = partial(
                poses,
                panda=panda,
                gr1_wrist=gr1_wrist,
                top_down=top_down,
                human_oblique=human_oblique,
                human_oblique_left=human_oblique_left,
                gr1_head=head,
                robot=robot,
            )
        self.poses = poses
        head = head or Gr1HeadCamera()
        self.head_bodies = set()
        head_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, head.body)
        if head_id >= 0 and head.hide_subtree:
            self.head_bodies = {head_id}
            for body in range(head_id + 1, model.nbody):
                if int(model.body_parentid[body]) in self.head_bodies:
                    self.head_bodies.add(body)
        self.hidden_geoms = hide_teleop_markers(model)
        render_width, render_height = width * self.supersample, height * self.supersample
        self.gl = GLContext(render_width, render_height)
        self.context = None
        try:
            self.gl.make_current()
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, render_width)
            model.vis.global_.offheight = max(model.vis.global_.offheight, render_height)
            self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
            self.scene = mujoco.MjvScene(model, maxgeom=max(10000, model.ngeom * 2))
            self.option = mujoco.MjvOption()
            self.option.geomgroup[3:] = 0
            self.option.sitegroup[:] = 0
            self.camera = mujoco.MjvCamera()
            self.rect = mujoco.MjrRect(0, 0, render_width, render_height)
            self.pixels = np.empty((render_height, render_width, 3), dtype=np.uint8)
        except BaseException:
            self.close()
            raise

    def render(self, data):
        images, calibration = {}, {}
        for name, (eye, forward, up, fov) in self.poses(self.model, data).items():
            if self.names is not None and name not in self.names:
                continue
            mujoco.mjv_updateScene(
                self.model, data, self.option, None, self.camera, mujoco.mjtCatBit.mjCAT_ALL, self.scene
            )
            forward, right, up, calibration[name] = camera_calibration(eye, forward, up, fov, self.width, self.height)
            near = 0.01
            half_height = near * np.tan(np.deg2rad(fov) / 2)
            for camera in self.scene.camera:
                camera.pos[:] = eye
                camera.forward[:] = forward
                camera.up[:] = up
                camera.frustum_near = near
                camera.frustum_far = 50.0
                camera.frustum_bottom = -half_height
                camera.frustum_top = half_height
                camera.frustum_center = 0
                camera.frustum_width = half_height * self.width / self.height
            if name == "gr1_head" and self.head_bodies:
                for geom in self.scene.geoms[: self.scene.ngeom]:
                    if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid >= 0:
                        if int(self.model.geom_bodyid[geom.objid]) in self.head_bodies:
                            geom.rgba[3] = 0
            mujoco.mjr_render(self.rect, self.scene, self.context)
            mujoco.mjr_readPixels(self.pixels, None, self.rect, self.context)
            if self.supersample == 1:
                images[name] = self.pixels[::-1].copy()
            else:
                import cv2

                images[name] = cv2.resize(self.pixels[::-1], (self.width, self.height), interpolation=cv2.INTER_AREA)
        return images, calibration

    def close(self):
        if self.context is not None:
            self.context.free()
            self.context = None
        self.gl.free()
