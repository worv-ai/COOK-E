"""Kitchen robot descriptors: the Panda and RoboDojo's fixed dual ARX X5 / dual I2RT YAM (``--kitchen-robot``).

Every seam of the kitchen launch that hard-coded ``panda_*`` names (hold targets, task observers, fixture buttons, the
layout editor, recording, reach) reads the robot from here. The Panda keeps its names and behaviour
(``kitchen_panda.py``). ``arx5`` and ``yam`` are two fixed arms on RoboDojo's rig, built in MuJoCo from the URDFs Isaac
used (``robodojo_arms.py``, ``kitchen_dual_arm.py``). This module only describes them: numpy and dataclasses, no MuJoCo.

Naming contract (scene names; ``{s}`` = ``left`` | ``right``, the robot's own sides, left = rig +y)
------------------------------------------------------------------------------------------------
=======================  ==========================  ==========================  =============================
                         arx5                        yam                         panda (unchanged)
=======================  ==========================  ==========================  =============================
rig root (static body,   ``robot_rig``               ``robot_rig``               -
worldbody child)
arm base                 ``arx5_{s}_base_link``      ``yam_{s}_base``            ``panda_base``
flange                   ``arx5_{s}_link6``          ``yam_{s}_yam_ee``          ``panda_hand``
arm joints / actuators   ``arx5_{s}_joint1..6``      ``yam_{s}_joint1..6``       ``panda_joint1..7``
fingers (joints; see    ``arx5_{s}_joint7/8``       ``yam_{s}_joint7/8``        ``panda_finger_joint1/2``
FingerDrive.coupled)
finger bodies            ``arx5_{s}_link7/8``        ``yam_{s}_tip_left/right``  ``panda_left/right_finger``
TCP site                 ``arx5_{s}_tcp`` (0.145)    ``yam_{s}_tcp`` (0.13165)   -
cameras                  ``cam_head``, ``cam_left_wrist``, ``cam_right_wrist``   PandaCameras (episode_cameras)
                         (RoboDojo's names)
stand geoms              ``robot_rig_stand_{foot,block,pole,head}``              -
pedestal geoms (a        ``robot_rig_pedestal_{s}``                              -
layout's rig mount)
=======================  ==========================  ==========================  =============================

The flange is RoboDojo's ``world_ee_state`` body (robot_config ``ee_link``); the TCP site sits ``gripper_bias`` along
the flange's +x (the approach axis), in the flange's orientation.

Rig frame: x toward the partner, y to the robot's left, z up; origin = midpoint of the two arm bases on the base plane
(the bottom of the bases; with a layout's pedestal mount, :class:`RigMount`, the bases stand that much higher). From RoboDojo's world (``env_cfg/robot/dual_x5.yml``: left base (-0.3, -0.45, 0.765), right
(+0.3, -0.45, 0.765), yaw +90 deg, facing +y): ``rig = Rz(-90 deg) @ (p_robodojo - (0, -0.45, 0.765))``.

Sources (RoboDojo paths relative to ``third_party/RoboDojo``):
- ARX X5: ``Assets/Robots/x5/X5A.urdf`` (link/joint names), ``Assets/Robots/x5/robot_config.yml`` (ee_link, TCP,
  gripper), ``env/robot_manager/robot_config/x5.py`` (Isaac drives, init pose).
- I2RT YAM: ``Assets/Robots/yam/yam_robodojo.urdf`` and ``robot_config.yml`` (built by
  ``scripts/tools/yam_build_assets.py``), ``scripts/tools/yam_robodojo_robot.py`` (Isaac drives, init pose).
- Gripper ends: ``env/robot_manager/robot_manager.py:106-107`` starts a gripper at ``gripper_scale[1]`` when
  ``gripper_move.sign == 1`` else ``gripper_scale[0]``, which is the open end (x5.py init 0.044 and yam_robodojo_robot
  FINGER_OPEN -0.04695 agree; ``src/eval_client/eval_env.py:389-395`` maps action 1 to it). The other end is closed,
  1 cm past the touching jaws.
- Cameras: ``env_cfg/camera/template.py``, ``env_cfg/camera/camera_config.yml``, K from
  ``env/camera_manager/camera_manager.py:454-466``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

KITCHEN_ROBOTS = ("panda", "arx5", "yam")
DUAL_ARM_ROBOTS = ("arx5", "yam")
SIDES = ("left", "right")


@dataclass(frozen=True)
class ArmSpec:
    """One arm of a kitchen robot, by scene names (see the module's naming contract)."""

    side: str
    prefix: str
    arm_joints: tuple[str, ...]
    finger_joints: tuple[str, str]
    finger_bodies: tuple[str, str]
    hand_bodies: tuple[str, ...]
    base_body: str
    flange_body: str
    tcp_site: str | None
    wrist_camera: str | None
    gripper_open: float
    gripper_closed: float
    xr_side: str
    tcp_offset: float | None
    arm_home: tuple[float, ...]

    @property
    def hand(self) -> str:
        """The hand id the task observers report: "panda", "arx5_left", "yam_right", ..."""
        return self.prefix.rstrip("_")


@dataclass(frozen=True)
class KitchenRobot:
    name: str
    label: str
    arms: tuple[ArmSpec, ...]
    actor_body: str
    rig_body: str | None
    cameras: tuple[str, ...]
    reach_m: float | None
    mobile_base: bool
    base_joints: tuple[str, ...] = ()

    @property
    def dual_arm(self) -> bool:
        return len(self.arms) > 1

    def arm(self, side: str) -> ArmSpec:
        for arm in self.arms:
            if arm.side == side:
                return arm
        raise ValueError(f"{self.label} has no {side!r} arm (arms: {', '.join(a.side or '-' for a in self.arms)})")

    def hold_joints(self) -> tuple[str, ...]:
        """Arm then finger joints of every arm (Panda: the PANDA_HOME keys, in their order)."""
        return tuple(name for arm in self.arms for name in (*arm.arm_joints, *arm.finger_joints))

    def capture_joints(self) -> tuple[str, ...]:
        """Joints the layout editor's "capture start pose" stores: arms and mobile base, not the fingers."""
        return tuple(name for arm in self.arms for name in arm.arm_joints) + self.base_joints

    def home(self) -> dict[str, float]:
        """Start targets of hold_joints(): arm_home, fingers open (Isaac init_state; Panda: = PANDA_HOME)."""
        home: dict[str, float] = {}
        for arm in self.arms:
            home.update(zip(arm.arm_joints, arm.arm_home))
            home.update((name, arm.gripper_open) for name in arm.finger_joints)
        return home


def _panda() -> KitchenRobot:
    arm = ArmSpec(
        side="",
        prefix="panda_",
        arm_joints=tuple(f"panda_joint{i}" for i in range(1, 8)),
        finger_joints=("panda_finger_joint1", "panda_finger_joint2"),
        finger_bodies=("panda_left_finger", "panda_right_finger"),
        hand_bodies=("panda_hand", "panda_left_finger", "panda_right_finger"),
        base_body="panda_base",
        flange_body="panda_hand",
        tcp_site=None,
        wrist_camera=None,
        gripper_open=0.04,
        gripper_closed=0.0,
        xr_side="",
        tcp_offset=None,
        arm_home=(0.0, 0.35, 0.0, -1.65, 0.0, 2.0, math.pi / 4),
    )
    return KitchenRobot(
        name="panda",
        label="Panda",
        arms=(arm,),
        actor_body="panda_link0",
        rig_body=None,
        cameras=(),
        reach_m=None,
        mobile_base=True,
        base_joints=tuple(
            f"panda_mobile_joint_{name}" for name in ("mobile_forward", "mobile_side", "mobile_yaw", "torso_height")
        ),
    )


_DUAL_ARM_SOURCES = {
    "arx5": dict(
        label="ARX X5",
        base="base_link",
        flange="link6",
        fingers=("link7", "link8"),
        hands=("link6", "camera_base", "camera", "link7", "link8"),
        tcp_offset=0.145,
        gripper_open=0.044,
        gripper_closed=-0.01,
        arm_home=(0.0,) * 6,
        reach_m=0.63,
    ),
    "yam": dict(
        label="I2RT YAM",
        base="base",
        flange="yam_ee",
        fingers=("tip_left", "tip_right"),
        hands=("gripper", "yam_ee", "camera", "tip_left", "tip_right"),
        tcp_offset=0.13165,
        gripper_open=-0.04695,
        gripper_closed=0.01,
        arm_home=(0.0, 0.15, 0.15, 0.0, 0.0, 0.0),
        reach_m=0.63,
    ),
}


def _dual_arm(robot: str) -> KitchenRobot:
    source = _DUAL_ARM_SOURCES[robot]
    arms = []
    for side in SIDES:
        p = f"{robot}_{side}_"
        arms.append(
            ArmSpec(
                side=side,
                prefix=p,
                arm_joints=tuple(f"{p}joint{i}" for i in range(1, 7)),
                finger_joints=(p + "joint7", p + "joint8"),
                finger_bodies=tuple(p + body for body in source["fingers"]),
                hand_bodies=tuple(p + body for body in source["hands"]),
                base_body=p + source["base"],
                flange_body=p + source["flange"],
                tcp_site=p + "tcp",
                wrist_camera=f"cam_{side}_wrist",
                gripper_open=source["gripper_open"],
                gripper_closed=source["gripper_closed"],
                xr_side=side,
                tcp_offset=source["tcp_offset"],
                arm_home=source["arm_home"],
            )
        )
    return KitchenRobot(
        name=robot,
        label=source["label"],
        arms=tuple(arms),
        actor_body="robot_rig",
        rig_body="robot_rig",
        cameras=("cam_head", "cam_left_wrist", "cam_right_wrist"),
        reach_m=source["reach_m"],
        mobile_base=False,
    )


_ROBOTS = {"panda": _panda(), **{robot: _dual_arm(robot) for robot in DUAL_ARM_ROBOTS}}


def robot_spec(name: str) -> KitchenRobot:
    try:
        return _ROBOTS[name]
    except (KeyError, TypeError):
        raise ValueError(f"Unknown kitchen robot {name!r}; choose one of {', '.join(KITCHEN_ROBOTS)}") from None


def resolve_kitchen_robot(flag: str | None, kitchen_panda: bool, scenario_arm: str | None) -> str | None:
    """The kitchen robot of a launch: ``--kitchen-robot``, else ``--kitchen-panda``, else the scenario's
    ``kitchen.arm``, else None (no robot, as before)."""
    for value, where in ((flag, "--kitchen-robot"), (scenario_arm, "the scenario's kitchen.arm")):
        if value is not None and value not in KITCHEN_ROBOTS:
            raise ValueError(f"{where} {value!r} is not a kitchen robot; choose one of {', '.join(KITCHEN_ROBOTS)}")
    if flag is not None:
        if kitchen_panda and flag != "panda":
            raise ValueError(f"--kitchen-robot {flag} with --kitchen-panda: --kitchen-panda mounts a Panda; drop it")
        return flag
    if kitchen_panda:
        if scenario_arm is not None and scenario_arm != "panda":
            raise ValueError(
                f"The scenario's kitchen.arm is {scenario_arm} but --kitchen-panda mounts a Panda: "
                "drop --kitchen-panda (and --panda-*), or force the Panda with --kitchen-robot panda"
            )
        return "panda"
    return scenario_arm


_FINGER_OWNERS = {
    body: ("robot", arm.hand) for robot in _ROBOTS.values() for arm in robot.arms for body in arm.finger_bodies
}
_HAND_BODIES = frozenset(body for robot in _ROBOTS.values() for arm in robot.arms for body in arm.hand_bodies)


def finger_owner(body_name: str) -> tuple[str, str] | None:
    """("robot", "panda") / ("robot", "arx5_left") / ... for a robot finger body (scene names are lower case)."""
    return _FINGER_OWNERS.get(body_name)


def all_hand_body_names() -> frozenset[str]:
    """Gripper bodies of every kitchen robot (Panda hand and fingers included)."""
    return _HAND_BODIES


def arm_base_xy(model, data, spec: KitchenRobot | str) -> list[np.ndarray]:
    """World xy of each arm base body as ``data`` is (after mj_kinematics / mj_forward), in ``spec.arms`` order."""
    robot = spec if isinstance(spec, KitchenRobot) else robot_spec(spec)
    return [np.asarray(data.xpos[model.body(arm.base_body).id][:2], dtype=float).copy() for arm in robot.arms]




@dataclass(frozen=True)
class FingerDrive:
    kp: float
    kv: float
    force: float
    ctrlrange: tuple[float, float]
    max_speed: float | None
    source: str
    armature: float = 0.0
    coupled: bool = False


FINGER_PRESETS = ("real", "isaac", "kp600")

_ISAAC_X5 = "RoboDojo env/robot_manager/robot_config/x5.py:46-51 gripper ImplicitActuatorCfg, no velocity limit"
_ISAAC_YAM = "scripts/tools/yam_robodojo_robot.py:52-53 gripper ImplicitActuatorCfg (= the X5's)"
_REAL_X5 = (
    "arx5-sdk c160db7 include/app/config.h:97-118,323-336 (DM-J4310, 5.03 rad over 0.088 m: G 57.16; gripper_kp 5 / "
    "kd 0.2; gripper_torque_max 1.5, closing stops above 0.75 N m = 42.9 N per pad; gripper_vel_max 0.3 m/s of width)"
)
_REAL_YAM = (
    "i2rt 120c3c8 robots/config/linear_4310.yml:28-43 (DM4310, 6.57 rad over 0.096 m: G 68.44; motor kp 20 / kd 0.5), "
    "robots/get_robot.py:318 limit_gripper_force 50 N per pad; DM4310 no-load 200 rpm = 0.153 m/s per finger"
)
_FINGER_GAINS = {
    "isaac": {
        "arx5": dict(kp=2300.0, kv=100.0, force=100.0, max_speed=None, ctrlrange=None, source=_ISAAC_X5),
        "yam": dict(kp=2300.0, kv=100.0, force=100.0, max_speed=None, ctrlrange=None, source=_ISAAC_YAM),
    },
    "kp600": {
        "arx5": dict(
            kp=600.0,
            kv=100.0,
            force=100.0,
            max_speed=None,
            ctrlrange=None,
            source="ARX X5 reference controller (arx5_control.py), kp 600 (kv, force: Isaac's)",
        ),
        "yam": dict(
            kp=600.0,
            kv=100.0,
            force=100.0,
            max_speed=None,
            ctrlrange=None,
            source="the ARX X5 reference kp 600 applied to the YAM",
        ),
    },
    "real": {
        "arx5": dict(
            kp=32672.0,
            kv=1307.0,
            force=42.9,
            max_speed=0.15,
            ctrlrange=(0.0, 0.044),
            armature=11.76,
            coupled=True,
            source=_REAL_X5,
        ),
        "yam": dict(
            kp=187348.0,
            kv=4684.0,
            force=50.0,
            max_speed=0.153,
            ctrlrange=(-0.04695, 0.0),
            armature=16.86,
            coupled=True,
            source=_REAL_YAM,
        ),
    },
}


def finger_drive(robot: str, preset: str = "real", kp: float | None = None) -> FingerDrive:
    """Finger position-drive of a dual-arm robot (both fingers, each): ``preset`` (``--robot-finger-model``), with
    ``kp`` (``--robot-finger-kp``) overriding the preset's stiffness. The Panda keeps its own gripper drive."""
    if robot == "panda":
        raise ValueError("The Panda keeps its own gripper drive (kitchen_panda.py); finger presets are for arx5 / yam")
    if robot not in DUAL_ARM_ROBOTS:
        raise ValueError(f"Unknown dual-arm robot {robot!r}; choose one of {', '.join(DUAL_ARM_ROBOTS)}")
    if preset not in FINGER_PRESETS:
        raise ValueError(f"Unknown finger model {preset!r}; choose one of {', '.join(FINGER_PRESETS)}")
    gains = dict(_FINGER_GAINS[preset][robot])
    if gains["ctrlrange"] is None:
        arm = _ROBOTS[robot].arms[0]
        gains["ctrlrange"] = (min(arm.gripper_open, arm.gripper_closed), max(arm.gripper_open, arm.gripper_closed))
    gains["source"] = f"{preset}: {gains['source']}"
    drive = FingerDrive(**gains)
    if kp is not None:
        kp = float(kp)
        if not (math.isfinite(kp) and kp > 0):
            raise ValueError("--robot-finger-kp must be a finite positive stiffness (N/m)")
        drive = replace(drive, kp=kp, source=f"{drive.source}; kp {kp:g} from --robot-finger-kp")
    return drive


@dataclass(frozen=True)
class ArmDrive:
    kp: tuple[float, ...]
    kv: tuple[float, ...]
    force: tuple[float, ...]
    armature: tuple[float, ...]
    max_speed: tuple[float, ...] | None
    frictionloss: float
    source: str


ARM_PRESETS = ("real", "isaac")

_ARM_GAINS = {
    "isaac": {
        robot: dict(
            kp=(4400.0,) * 6,
            kv=(40.0,) * 6,
            force=(100.0,) * 6,
            armature=(0.01,) * 6,
            max_speed=(5.0,) * 6,
            frictionloss=0.0,
            source=src,
        )
        for robot, src in (
            ("arx5", "RoboDojo env/robot_manager/robot_config/x5.py:37-45 arm ImplicitActuatorCfg"),
            ("yam", "scripts/tools/yam_robodojo_robot.py:43-51 arm ImplicitActuatorCfg (= the X5's)"),
        )
    },
    "real": {
        "arx5": dict(
            kp=(80.0, 70.0, 70.0, 30.0, 30.0, 20.0),
            kv=(2.0, 2.0, 2.0, 1.0, 1.0, 0.7),
            force=(30.0, 40.0, 30.0, 15.0, 10.0, 10.0),
            armature=(0.0018,) * 6,
            max_speed=(5.0, 5.0, 5.5, 5.5, 5.0, 5.0),
            frictionloss=0.0,
            source="arx5-sdk c160db7 config.h:101-102,325-326 joint controller; armature assumed DM-J4310 0.0018",
        ),
        "yam": dict(
            kp=(80.0, 80.0, 80.0, 10.0, 10.0, 10.0),
            kv=(5.0, 5.0, 5.0, 1.5, 1.5, 1.5),
            force=(28.0, 28.0, 28.0, 10.0, 10.0, 10.0),
            armature=(0.032, 0.032, 0.032, 0.0018, 0.0018, 0.0018),
            max_speed=None,
            frictionloss=0.1,
            source="i2rt 120c3c8 robots/config/yam_v1.yml:1-12, motor_drivers/utils.py; Menagerie i2rt_yam armature",
        ),
    },
}


def arm_drive(robot: str, preset: str = "real") -> ArmDrive:
    """Arm joint drive of a dual-arm robot (``--robot-arm-model``): ``real`` = the vendor SDK's joint PD, ``isaac`` =
    RoboDojo's Isaac drives. Kinematics, masses and limits are the same in both. The Panda keeps its own drives."""
    if robot == "panda":
        raise ValueError("The Panda keeps its own arm drives (kitchen_panda.py); arm presets are for arx5 / yam")
    if robot not in DUAL_ARM_ROBOTS:
        raise ValueError(f"Unknown dual-arm robot {robot!r}; choose one of {', '.join(DUAL_ARM_ROBOTS)}")
    if preset not in ARM_PRESETS:
        raise ValueError(f"Unknown arm model {preset!r}; choose one of {', '.join(ARM_PRESETS)}")
    gains = dict(_ARM_GAINS[preset][robot])
    gains["source"] = f"{preset}: {gains['source']}"
    return ArmDrive(**gains)




@dataclass(frozen=True)
class StandPrimitive:
    name: str
    type: str
    size: tuple[float, float, float]
    pos: tuple[float, float, float]


STAND_PRIMITIVES = (
    StandPrimitive("foot", "box", (0.045, 0.15, 0.005), (-0.02, 0.0, 0.005)),
    StandPrimitive("block", "box", (0.0275, 0.0275, 0.0215), (-0.02, 0.0, 0.0315)),
    StandPrimitive("pole", "box", (0.015, 0.015, 0.24015), (-0.02, 0.0, 0.29315)),
    StandPrimitive("head", "box", (0.03395, 0.065, 0.027), (-0.00615, -0.024, 0.5603)),
)


@dataclass(frozen=True)
class RigGeometry:
    spacing: float
    head_pos: tuple[float, float, float]
    head_pitch_deg: float
    stand: tuple[StandPrimitive, ...]
    head_camera: str = "cam_head"
    head_template: str = "Gemini_345Lg"
    wrist_template: str = "d435"

    def base_pos(self, side: str) -> tuple[float, float, float]:
        """Arm base origin in the rig frame (both bases yaw 0: they face rig +x)."""
        if side not in SIDES:
            raise ValueError(f"side must be left or right, not {side!r}")
        return (0.0, self.spacing / 2 if side == "left" else -self.spacing / 2, 0.0)

    def head_rotation(self) -> np.ndarray:
        """cam_head orientation in the rig frame, MuJoCo convention: columns image right, image up, -view."""
        pitch = math.radians(self.head_pitch_deg)
        right = np.array([0.0, -1.0, 0.0])
        up = np.array([math.sin(pitch), 0.0, math.cos(pitch)])
        return np.column_stack([right, up, np.cross(right, up)])

    def head_xyaxes(self) -> tuple[float, ...]:
        """MJCF ``<camera xyaxes>`` of cam_head on the rig body."""
        rotation = self.head_rotation()
        return tuple(float(v) for v in (*rotation[:, 0], *rotation[:, 1]))


RIG = RigGeometry(spacing=0.60, head_pos=(0.04, 0.0, 0.543), head_pitch_deg=60.0, stand=STAND_PRIMITIVES)

ROBODOJO_MOUNT = "robodojo"
MOUNT_LIMITS = dict(pedestal=(0.0, 0.5), pedestal_side=(0.02, 0.5), toe_in=(-math.pi / 4, math.pi / 4))


@dataclass(frozen=True)
class RigMount:
    """How the two arm bases stand on the rig. ``robodojo`` (:data:`ROBODOJO_MOUNT`): RoboDojo's, both bases flat on
    the rig's base plane (the worktop), facing rig +x. A layout's variant (``robot_rig_mounts`` in its hri, picked by
    a scenario's ``kitchen.rig_mount``) raises each base ``pedestal`` metres on a colliding box of ``pedestal_size``
    (x, y; rig-aligned, from the base plane up to the base) and turns each arm ``toe_in`` radians toward the rig's centre
    line (left arm yaw -toe_in, right +toe_in). The rig origin, the head-camera stand and ``cam_head`` stay on the base
    plane either way, so the head camera keeps RoboDojo's view of the worktop."""

    name: str = ROBODOJO_MOUNT
    pedestal: float = 0.0
    pedestal_size: tuple[float, float] = (0.0, 0.0)
    toe_in: float = 0.0
    source: str = "RoboDojo env_cfg/robot/dual_x5.yml / dual_yam.yml"

    def base_pos(self, side: str) -> tuple[float, float, float]:
        """Arm base origin in the rig frame: RoboDojo's (``RIG.base_pos``) raised by the pedestal."""
        x, y, z = RIG.base_pos(side)
        return (x, y, z + self.pedestal)

    def base_yaw(self, side: str) -> float:
        """Arm base heading in the rig frame (0 = rig +x): turned ``toe_in`` toward the centre line."""
        if side not in SIDES:
            raise ValueError(f"side must be left or right, not {side!r}")
        return -self.toe_in if side == "left" else self.toe_in

    def pedestal_box(self, side: str) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
        """(centre, MuJoCo half-sizes) of ``side``'s pedestal box in the rig frame, or None (no pedestal)."""
        if self.pedestal <= 0.0:
            return None
        x, y, _ = RIG.base_pos(side)
        return (x, y, self.pedestal / 2), (self.pedestal_size[0] / 2, self.pedestal_size[1] / 2, self.pedestal / 2)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "pedestal": self.pedestal,
            "pedestal_size": list(self.pedestal_size),
            "toe_in": self.toe_in,
            "source": self.source,
        }


def rig_mounts(metadata: dict, where: str = "layout") -> dict[str, RigMount]:
    """Every rig mount a layout offers: ``robodojo`` plus its hri ``robot_rig_mounts`` ({name: {pedestal,
    pedestal_size, toe_in, source}}, all but ``pedestal`` optional), validated."""
    mounts = {ROBODOJO_MOUNT: RigMount()}
    entries = metadata.get("robot_rig_mounts") or {}
    if not isinstance(entries, dict):
        raise ValueError(f"{where}: robot_rig_mounts is a mapping of mount name -> {{pedestal, pedestal_size, toe_in}}")
    for name, entry in entries.items():
        if name == ROBODOJO_MOUNT or not isinstance(name, str) or not name.isidentifier():
            raise ValueError(f"{where}: robot_rig_mounts names a mount other than {ROBODOJO_MOUNT!r}, not {name!r}")
        if not isinstance(entry, dict) or "pedestal" not in entry:
            raise ValueError(f"{where}: robot_rig_mounts.{name} needs pedestal (m); pedestal_size and toe_in optional")
        if set(entry) - {"pedestal", "pedestal_size", "toe_in", "source"}:
            raise ValueError(f"{where}: robot_rig_mounts.{name}: only pedestal, pedestal_size, toe_in, source")
        pedestal = float(entry["pedestal"])
        size = tuple(float(v) for v in entry.get("pedestal_size", (0.12, 0.12)))
        toe_in = float(entry.get("toe_in", 0.0))
        low, high = MOUNT_LIMITS["pedestal"]
        if not (math.isfinite(pedestal) and low <= pedestal <= high):
            raise ValueError(f"{where}: robot_rig_mounts.{name}.pedestal must be {low}..{high} m")
        low, high = MOUNT_LIMITS["pedestal_side"]
        if len(size) != 2 or not all(math.isfinite(v) and low <= v <= high for v in size):
            raise ValueError(f"{where}: robot_rig_mounts.{name}.pedestal_size is [x, y], each {low}..{high} m")
        low, high = MOUNT_LIMITS["toe_in"]
        if not (math.isfinite(toe_in) and low <= toe_in <= high):
            raise ValueError(f"{where}: robot_rig_mounts.{name}.toe_in must be {low:.3f}..{high:.3f} rad")
        mounts[name] = RigMount(name, pedestal, size, toe_in, str(entry.get("source", where)))
    return mounts


def rig_mount(metadata: dict, name: str | None, where: str = "layout") -> RigMount:
    """The mount ``name`` (None: ``robodojo``) of a layout's HRI metadata, or a ValueError naming the ones it has."""
    mounts = rig_mounts(metadata, where)
    name = name or ROBODOJO_MOUNT
    if name not in mounts:
        raise ValueError(f"{where} has no rig mount {name!r}; it offers {', '.join(mounts)} (robot_rig_mounts)")
    return mounts[name]


CAMERA_TEMPLATES = {"Gemini_345Lg": (640, 480, 10.0, 22.212), "d435": (640, 480, 13.0, 20.955)}


def pinhole(template: str, width: int | None = None, height: int | None = None) -> dict:
    """Intrinsics of a RoboDojo camera template as a MuJoCo camera (square pixels).

    At the template's native size, K is RoboDojo's: ``fx = fy = W * focal / h_aperture``, principal point at the image
    centre (camera_manager.py:454-466); ``fovy_deg`` is the MuJoCo ``fovy`` that reproduces it. At another size the
    camera keeps that fovy (MuJoCo does), so 320x240 halves K and a square image crops the horizontal field.
    Returns width, height, fx, fy, cx, cy, fovy_deg, hfov_deg and K (3x3).
    """
    try:
        native_w, native_h, focal, aperture = CAMERA_TEMPLATES[template]
    except KeyError:
        raise ValueError(f"Unknown camera template {template!r}; choose one of {', '.join(CAMERA_TEMPLATES)}") from None
    width = native_w if width is None else int(width)
    height = native_h if height is None else int(height)
    if width <= 0 or height <= 0:
        raise ValueError("Camera width and height must be positive")
    native_f = native_w * focal / aperture
    fovy = 2.0 * math.atan(native_h / 2.0 / native_f)
    f = height / 2.0 / math.tan(fovy / 2.0)
    cx, cy = width / 2.0, height / 2.0
    return dict(
        width=width,
        height=height,
        fx=f,
        fy=f,
        cx=cx,
        cy=cy,
        fovy_deg=math.degrees(fovy),
        hfov_deg=math.degrees(2.0 * math.atan(width / 2.0 / f)),
        K=np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]]),
    )
