"""RoboDojo's two-arm rig (dual ARX X5 / dual I2RT YAM) as the kitchen robot (``--kitchen-robot arx5|yam``).

The rig is RoboDojo's geometry exactly (``kitchen_robots.RIG``): two arm bases 0.60 m apart on the work-surface plane,
both facing the partner, the Gemini head camera ``cam_head`` 0.04 m forward and 0.543 m up looking 60 deg down, and the
head-camera stand (``STAND_PRIMITIVES``, colliding). Each arm is a prefixed copy of ``robodojo_arms.arm_mjcf`` (Isaac's
arm drive (``kitchen_robots.ArmDrive``: the vendor SDK's joint PD, ``real``, or Isaac's, ``isaac``), finger drive
(``FingerDrive``), gravity compensation, wrist camera ``cam_{side}_wrist``).

Rig frame: x toward the partner, y to the robot's left, z up, origin = midpoint of the two bases on the base plane.
The rig body ``robot_rig`` hangs from ``worldbody``, not from ``hri_kitchen``: it inherits no kitchen childclass, and
``body_rootid`` of every robot body is ``robot_rig``, so EpisodeSession's robot actor root is the rig and not the whole
kitchen (the Panda, placed under ``hri_kitchen``, has that problem). Its body pose is therefore a world pose.

Placement (``rig_world_pose``): the kitchen file's hri ``robot_rig_pose`` [x, y, z, yaw] in the kitchen frame, mapped to the
world through the ``hri_kitchen`` wrapper; a scenario's ``kitchen.rig {xy, yaw}`` (world frame) replaces xy and, when
given, yaw. The height always comes from the layout (the worktop top). layout066: kitchen (-0.30, 0.07, 0.92), yaw -pi/2
-> world origin (0.80, 0, worktop top), yaw pi; left base (0.80, -0.30), right base (0.80, +0.30).

Mount (``kitchen_robots.RigMount``): RoboDojo's by default (both bases flat on the base plane, parallel). A layout may
offer variants (``robot_rig_mounts`` in its hri) and a scenario pick one (``kitchen: {rig_mount: <name>}``, which
``scene_layout.scenario_kitchen`` hands over as ``rig_override["mount"]``): each base then stands on a colliding
pedestal box ``robot_rig_pedestal_{side}`` and turns ``toe_in`` toward the centre line (layout067's ``layout``: the original
0.18 m pedestals, 0.15 rad). The rig origin, the stand and ``cam_head`` stay on the worktop.

Finger commands (``FingerCommand``): every driver (hold, XR teleop, scripted checks) moves the fingers through it. It
maps a goal (0 = open .. 1 = closed, or metres) onto the arm's finger actuator(s) (one with the coupled ``real`` drive,
two with ``isaac`` / ``kp600``), clips it to the drive's ctrlrange and ramps the command by at most
``max_speed * 0.01`` per 10 ms control tick. The real drives need the ramp: a step target hits an object at 1-3 kN
(bench measurement of the real gripper).
"""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from cooke.robot.kitchen_robots import (
    DUAL_ARM_ROBOTS,
    RIG,
    ROBODOJO_MOUNT,
    SIDES,
    ArmDrive,
    ArmSpec,
    FingerDrive,
    RigMount,
    arm_drive,
    finger_drive,
    pinhole,
    rig_mount,
    robot_spec,
)
from cooke.runtime.shared_physics import CONTROL_DT

RIG_BODY = "robot_rig"
BUILD_TEXT = "robot_rig_build"
STAND_RGBA = "0.16 0.16 0.18 1"
PEDESTAL_RGBA = "0.3 0.3 0.32 1"
DUAL_ARM_SCENARIOS = ("sandwich", "scene")


def _numbers(values) -> str:
    return " ".join(repr(float(v)) for v in values)


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


def _wrap(angle: float) -> float:
    return float(math.atan2(math.sin(angle), math.cos(angle)))


def _rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _check_robot(robot: str) -> None:
    if robot not in DUAL_ARM_ROBOTS:
        raise ValueError(f"The RoboDojo rig carries {' or '.join(DUAL_ARM_ROBOTS)}, not {robot!r}")




def kitchen_frame(scene: ET.Element) -> tuple[np.ndarray, np.ndarray]:
    """(R, t) of the ``hri_kitchen`` wrapper body: world = R @ kitchen + t (hri_kitchen.add_hri_kitchen writes it with
    ``pos`` and ``quat`` only)."""
    wrapper = scene.find(".//worldbody/body[@name='hri_kitchen']")
    if wrapper is None:
        raise ValueError("The dual-arm rig stands in the kitchen; it requires --kitchen-layout")
    if wrapper.get("euler") or wrapper.get("axisangle") or wrapper.get("xyaxes") or wrapper.get("zaxis"):
        raise ValueError("hri_kitchen must be placed with pos/quat")
    t = np.array([float(v) for v in wrapper.get("pos", "0 0 0").split()])
    quat = np.array([float(v) for v in wrapper.get("quat", "1 0 0 0").split()])
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, quat / np.linalg.norm(quat))
    return matrix.reshape(3, 3), t


def layout_rig(metadata: dict, where: str = "layout") -> tuple[np.ndarray, bool]:
    """(robot_rig_pose [x, y, z, yaw] in the kitchen frame, robot_rig_stand) of a layout's HRI metadata."""
    if "robot_rig_pose" not in metadata:
        raise ValueError(
            f"{where} has no robot_rig_pose [x, y, z, yaw] (where the ARX X5 / YAM rig stands); use a layout made for "
            "the dual arms, such as configs/kitchens/table.yaml"
        )
    pose = np.asarray(metadata["robot_rig_pose"], dtype=float)
    if pose.shape != (4,) or not np.all(np.isfinite(pose)):
        raise ValueError(f"{where}: robot_rig_pose must be four finite numbers [x, y, z, yaw] (kitchen frame)")
    stand = metadata.get("robot_rig_stand", True)
    if not isinstance(stand, bool):
        raise ValueError(f"{where}: robot_rig_stand is true or false")
    return pose, stand


def rig_world_pose(scene: ET.Element, metadata: dict, override: dict | None = None) -> tuple[np.ndarray, float]:
    """World (origin xyz, yaw) of the rig: the layout's ``robot_rig_pose`` through the kitchen wrapper, with the
    scenario's ``kitchen.rig`` (``{xy, yaw}``, world frame, yaw optional) replacing xy and yaw. z is the layout's.
    An override with only a ``mount`` (``kitchen.rig_mount``) keeps the layout's pose."""
    pose, _ = layout_rig(metadata)
    rotation, translation = kitchen_frame(scene)
    position = rotation @ pose[:3] + translation
    yaw = pose[3] + math.atan2(rotation[1, 0], rotation[0, 0])
    if override and override.get("xy") is not None:
        xy = np.asarray(override["xy"], dtype=float)
        if xy.shape != (2,) or not np.all(np.isfinite(xy)):
            raise ValueError("kitchen.rig xy must be two finite world metres")
        position[:2] = xy
        if override.get("yaw") is not None:
            yaw = float(override["yaw"])
            if not math.isfinite(yaw):
                raise ValueError("kitchen.rig yaw must be finite radians")
    return position, _wrap(yaw)




def add_dual_arm_rig(
    scene: ET.Element,
    robot: str,
    pos,
    yaw: float,
    *,
    stand: bool = True,
    finger: FingerDrive | None = None,
    arm: ArmDrive | None = None,
    record: dict | None = None,
    mount: RigMount | None = None,
) -> dict[str, float]:
    """Add the rig body ``robot_rig`` at world ``pos`` / ``yaw`` under ``scene``'s worldbody: the stand, ``cam_head``
    and both arms (``robodojo_arms.add_arm``, bases at ``mount.base_pos(side)`` turned ``mount.base_yaw(side)``; with
    a pedestal, the colliding box ``robot_rig_pedestal_{side}`` under each). Returns the start targets by scene joint
    name (``robot_spec(robot).home()``: Isaac's init pose, fingers open). ``arm`` / ``finger`` default to the ``real``
    presets, ``mount`` to RoboDojo's. ``record`` (JSON-able) is stored with both drives and the mount in the model's
    ``robot_rig_build`` text for :func:`rig_report`."""
    from cooke.robot.robodojo_arms import add_arm

    _check_robot(robot)
    spec = robot_spec(robot)
    finger = finger if finger is not None else finger_drive(robot)
    arm = arm if arm is not None else arm_drive(robot)
    mount = mount if mount is not None else RigMount()
    world = scene.find("worldbody")
    if scene.find(f".//body[@name='{RIG_BODY}']") is not None:
        raise ValueError("The scene already has a robot rig")
    pos = np.asarray(pos, dtype=float)
    if pos.shape != (3,) or not np.all(np.isfinite(pos)) or not math.isfinite(yaw):
        raise ValueError("The rig pose must be a finite world position and yaw")
    rig = ET.SubElement(world, "body", name=RIG_BODY, pos=_numbers(pos), quat=_numbers(_yaw_quat(yaw)))
    if stand:
        for part in RIG.stand:
            ET.SubElement(
                rig,
                "geom",
                name=f"{RIG_BODY}_stand_{part.name}",
                type=part.type,
                size=_numbers(part.size),
                pos=_numbers(part.pos),
                rgba=STAND_RGBA,
                group="1",
                contype="1",
                conaffinity="1",
                density="0",
            )
    head = pinhole(RIG.head_template)
    ET.SubElement(
        rig,
        "camera",
        name=RIG.head_camera,
        mode="fixed",
        pos=_numbers(RIG.head_pos),
        xyaxes=_numbers(RIG.head_xyaxes()),
        fovy=repr(head["fovy_deg"]),
        resolution=f"{head['width']} {head['height']}",
    )
    for side in SIDES:
        box = mount.pedestal_box(side)
        if box is not None:
            ET.SubElement(
                rig,
                "geom",
                name=f"{RIG_BODY}_pedestal_{side}",
                type="box",
                size=_numbers(box[1]),
                pos=_numbers(box[0]),
                rgba=PEDESTAL_RGBA,
                group="1",
                contype="1",
                conaffinity="1",
                density="0",
            )
        quat = _yaw_quat(mount.base_yaw(side))
        add_arm(scene, rig, robot, side, pos=mount.base_pos(side), quat=quat, finger=finger, arm=arm)
    build = {
        "robot": robot,
        "arm_drive": _drive_dict(arm),
        "finger_drive": _drive_dict(finger),
        "stand": bool(stand),
        "mount": mount.as_dict(),
        **(record or {}),
    }
    custom = scene.find("custom")
    if custom is None:
        custom = ET.SubElement(scene, "custom")
    ET.SubElement(custom, "text", name=BUILD_TEXT, data=json.dumps(build, sort_keys=True))
    return spec.home()


def add_kitchen_dual_arm(
    scene: ET.Element,
    robot: str,
    layout,
    rig_override: dict | None = None,
    *,
    finger: FingerDrive | None = None,
    arm: ArmDrive | None = None,
    island_depth: float | None = None,
    counter_sizes: dict | None = None,
) -> dict[str, float]:
    """Stand the ``robot`` rig in the compiled kitchen at the layout's ``robot_rig_pose`` (``rig_override`` = the
    scenario's ``kitchen.rig``, with ``mount`` = its ``kitchen.rig_mount``, one of the layout's ``robot_rig_mounts``);
    return its start targets by scene joint name. ``counter_sizes`` (the scenario's table sizes, the kitchen build's
    ``counter_sizes``): a rig standing on a table whose top moves stands on the new top (hri_kitchen.apply_counter_sizes).
    """
    _check_robot(robot)
    from cooke.kitchen.hri_kitchen import kitchen_metadata, resized_layout

    layout = Path(layout)
    metadata = kitchen_metadata(layout)
    if counter_sizes:
        metadata = resized_layout(layout, counter_sizes)[1]
    _, stand = layout_rig(metadata, layout.name)
    mount = rig_mount(metadata, (rig_override or {}).get("mount"), layout.name)
    if island_depth is not None:
        raise ValueError(
            f"The {robot_spec(robot).label} rig stands on {layout.name}'s worktop; --kitchen-island-depth rebuilds "
            "layout061's island and does not apply"
        )
    position, yaw = rig_world_pose(scene, metadata, rig_override)
    moved = rig_override is not None and rig_override.get("xy") is not None
    record = {
        "layout": layout.name,
        "layout_rig_pose": [float(v) for v in metadata["robot_rig_pose"]],
        "placement": "kitchen.rig" if moved else "layout robot_rig_pose",
        "rig_override": {k: v for k, v in rig_override.items() if k != "mount"} if moved else None,
        "world_pos": position.tolist(),
        "world_yaw": yaw,
    }
    home = add_dual_arm_rig(
        scene, robot, position, yaw, stand=stand, finger=finger, arm=arm, record=record, mount=mount
    )
    rotation = _rot_z(yaw)
    bases = ", ".join(
        f"{side} ({', '.join(f'{v:.3f}' for v in (position + rotation @ mount.base_pos(side))[:2])})" for side in SIDES
    )
    if mount.name == ROBODOJO_MOUNT:
        how = "RoboDojo's mount"
    else:
        how = f"mount {mount.name}: {mount.pedestal:g} m pedestals, arms turned {mount.toe_in:g} rad inward"
    print(
        f"{robot_spec(robot).label} rig at world ({', '.join(f'{v:.3f}' for v in position)}) yaw {yaw:.3f} "
        f"({record['placement']}, {how}); bases {bases}; arms start at Isaac's init pose unless robots.{robot} sets "
        "joints."
    )
    return home


def set_start_pose(model, qpos) -> dict[str, float]:
    """Write the shared start pose into ``qpos`` for every dual-arm rig in ``model`` and return what was written,
    by scene joint name. The one source is ``robot_spec(robot).home()`` (``kitchen_robots`` ``arm_home``, fingers
    open: Isaac's init pose, the Sandwich task's start), the same values :func:`add_dual_arm_rig` starts a freshly
    built scene with. For a scene whose start state was stored with other arm joints (a compiled scene's ``home``
    keyframe: Canape's ``scene.xml``), so every task's robot starts alike. A model without a rig is left as it is."""
    written: dict[str, float] = {}
    for robot in DUAL_ARM_ROBOTS:
        home = robot_spec(robot).home()
        ids = {name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in home}
        if any(j < 0 for j in ids.values()):
            continue
        for name, value in home.items():
            qpos[model.jnt_qposadr[ids[name]]] = value
        written.update(home)
    return written




def _drive_dict(drive: FingerDrive) -> dict:
    return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(drive).items()}


def finger_actuators(model, arm: ArmSpec) -> tuple[list[int], list[str]]:
    """(actuator ids, joint names) driving ``arm``'s fingers: one (finger joint 1, the coupled drive) or two."""
    ids, joints = [], []
    for joint in arm.finger_joints:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if jid < 0:
            raise ValueError(f"The model has no finger joint {joint}")
        for a in range(model.nu):
            if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and model.actuator_trnid[a, 0] == jid:
                ids.append(a)
                joints.append(joint)
    if not ids or joints[0] != arm.finger_joints[0]:
        raise ValueError(f"{arm.hand}: no position actuator on finger joint {arm.finger_joints[0]}")
    return ids, joints


class FingerCommand:
    """One arm's finger command: goal -> actuator ctrl, clipped to the drive's ctrlrange and ramped at max_speed.

    ``set_goal(fraction)`` (0 = open .. 1 = closed, ``ArmSpec.gripper_open/closed``) or ``set_goal(metres=x)``; then
    once per control tick ``update(targets)`` (the controller's joint-target dict, e.g. ``hold_joint_targets``) or
    ``apply(data)`` (writes ``data.ctrl``) moves the command at most ``max_speed * dt`` toward the goal (no limit when
    the drive has no max_speed). With the coupled drive only finger joint 1 is actuated; joint 2 follows its equality.
    """

    def __init__(self, model, arm: ArmSpec, drive: FingerDrive, dt: float = CONTROL_DT, start: float | None = None):
        self.arm, self.drive = arm, drive
        self.actuators, self.joints = finger_actuators(model, arm)
        if drive.coupled != (len(self.actuators) == 1):
            raise ValueError(
                f"{arm.hand}: the model has {len(self.actuators)} finger actuator(s) but the drive is "
                f"{'coupled' if drive.coupled else 'independent'}; build the scene with this finger drive"
            )
        self.low, self.high = (float(v) for v in drive.ctrlrange)
        if not (math.isfinite(dt) and dt > 0):
            raise ValueError("dt must be a positive control period")
        self.max_step = None if drive.max_speed is None else float(drive.max_speed) * float(dt)
        self.command = self.clip(arm.gripper_open if start is None else start)
        self.goal = self.command

    def clip(self, value: float) -> float:
        return float(min(max(float(value), self.low), self.high))

    def target(self, fraction: float | None = None, *, metres: float | None = None) -> float:
        """The clipped finger target of a goal (exactly one of ``fraction`` and ``metres``)."""
        if (fraction is None) == (metres is None):
            raise ValueError("Give the finger goal as a fraction (0 open .. 1 closed) or in metres, not both")
        if metres is None:
            fraction = float(fraction)
            if not math.isfinite(fraction):
                raise ValueError("The finger goal fraction must be finite")
            fraction = min(max(fraction, 0.0), 1.0)
            metres = self.arm.gripper_open + (self.arm.gripper_closed - self.arm.gripper_open) * fraction
        elif not math.isfinite(float(metres)):
            raise ValueError("The finger goal must be finite metres")
        return self.clip(metres)

    def set_goal(self, fraction: float | None = None, *, metres: float | None = None) -> float:
        self.goal = self.target(fraction, metres=metres)
        return self.goal

    def reset(self, value: float | None = None) -> None:
        """Jump the command (and goal) to ``value`` (default open) without ramping, e.g. to the measured fingers."""
        self.command = self.goal = self.clip(self.arm.gripper_open if value is None else value)

    @property
    def settled(self) -> bool:
        return self.command == self.goal

    def step(self) -> float:
        """Advance the command one control tick toward the goal; return it."""
        error = self.goal - self.command
        if self.max_step is not None:
            error = min(max(error, -self.max_step), self.max_step)
        self.command = self.clip(self.command + error)
        return self.command

    def update(self, targets: dict) -> None:
        value = self.step()
        for joint in self.joints:
            targets[joint] = value

    def apply(self, data) -> None:
        value = self.step()
        for actuator in self.actuators:
            data.ctrl[actuator] = value


def finger_commands(model, robot: str, drive: FingerDrive | None = None, dt: float = CONTROL_DT, data=None):
    """{side: FingerCommand} for both arms; ``drive`` defaults to the one the model was built with (rig_report);
    ``data`` starts each command at the measured finger joint 1 (else open)."""
    spec = robot_spec(robot)
    drive = drive if drive is not None else built_finger_drive(model)
    commands = {}
    for arm in spec.arms:
        start = None if data is None else float(data.joint(arm.finger_joints[0]).qpos[0])
        commands[arm.side] = FingerCommand(model, arm, drive, dt, start)
    return commands




def build_record(model) -> dict | None:
    """The ``robot_rig_build`` record stored by :func:`add_dual_arm_rig`, or None (no rig)."""
    tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, BUILD_TEXT)
    if tid < 0:
        return None
    adr, size = int(model.text_adr[tid]), int(model.text_size[tid])
    return json.loads(bytes(model.text_data[adr : adr + size]).rstrip(b"\0").decode())


def _record_drive(model, key: str) -> dict:
    record = build_record(model)
    if record is None:
        raise ValueError("The model has no RoboDojo rig")
    return {k: tuple(v) if isinstance(v, list) else v for k, v in record[key].items()}


def built_finger_drive(model) -> FingerDrive:
    """The finger drive the model's rig was built with."""
    return FingerDrive(**_record_drive(model, "finger_drive"))


def built_arm_drive(model) -> ArmDrive:
    """The arm drive the model's rig was built with."""
    return ArmDrive(**_record_drive(model, "arm_drive"))


def _camera(model, data, name: str) -> dict:
    cid = model.camera(name).id
    width, height = (int(v) for v in model.cam_resolution[cid])
    fovy = float(model.cam_fovy[cid])
    f = height / 2 / math.tan(math.radians(fovy) / 2)
    rotation = data.cam_xmat[cid].reshape(3, 3)
    view = -rotation[:, 2]
    return {
        "name": name,
        "body": model.body(int(model.cam_bodyid[cid])).name,
        "pos": data.cam_xpos[cid].tolist(),
        "view": view.tolist(),
        "up": rotation[:, 1].tolist(),
        "pitch_below_horizontal_deg": math.degrees(math.asin(max(-1.0, min(1.0, -view[2])))),
        "fovy_deg": fovy,
        "resolution": [width, height],
        "K": [[f, 0.0, width / 2], [0.0, f, height / 2], [0.0, 0.0, 1.0]],
    }


def _actuator_gains(model, joints) -> dict:
    """{joint: {kp, kv, forcerange, armature, frictionloss}} of the position actuators on ``joints``, from the model."""
    gains = {}
    for a in range(model.nu):
        if model.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        jid = int(model.actuator_trnid[a, 0])
        name = model.joint(jid).name
        if name in joints:
            dof = int(model.jnt_dofadr[jid])
            gains[name] = {
                "kp": float(model.actuator_gainprm[a, 0]),
                "kv": float(-model.actuator_biasprm[a, 2]),
                "forcerange": model.actuator_forcerange[a].tolist(),
                "armature": float(model.dof_armature[dof]),
                "frictionloss": float(model.dof_frictionloss[dof]),
            }
    return gains


def rig_report(model, data, robot: str) -> dict:
    """The rig as built and placed, JSON-able, for episode metadata: rig and base world poses, cameras (pose, fovy,
    K at the model resolution, template), stand, mount (pedestals, toe-in), arm drive (preset values and the model's
    actuator gains), finger drive (preset values, coupled, actuator count), placement source. ``data`` must be after
    mj_forward (cam_xpos)."""
    _check_robot(robot)
    spec = robot_spec(robot)
    record = build_record(model)
    if record is None or record.get("robot") != robot:
        raise ValueError(f"The model has no {spec.label} rig")
    rig = model.body(RIG_BODY).id
    rig_rotation = data.xmat[rig].reshape(3, 3)
    rig_geoms = [model.geom(g).name for g in range(model.ngeom) if model.geom_bodyid[g] == rig]
    templates = {RIG.head_camera: RIG.head_template}
    templates.update({arm.wrist_camera: RIG.wrist_template for arm in spec.arms})
    cameras = []
    for name in spec.cameras:
        entry = _camera(model, data, name)
        entry["template"] = templates[name]
        native = pinhole(templates[name])
        entry["template_K"] = native["K"].tolist()
        cameras.append(entry)
    arms = []
    for arm in spec.arms:
        base = model.body(arm.base_body).id
        rotation = data.xmat[base].reshape(3, 3)
        actuators, joints = finger_actuators(model, arm)
        arms.append(
            {
                "side": arm.side,
                "base_body": arm.base_body,
                "base_pos": data.xpos[base].tolist(),
                "base_yaw": math.atan2(rotation[1, 0], rotation[0, 0]),
                "rig_pos": (rig_rotation.T @ (data.xpos[base] - data.xpos[rig])).tolist(),
                "rig_yaw": _wrap(
                    math.atan2(rotation[1, 0], rotation[0, 0]) - math.atan2(rig_rotation[1, 0], rig_rotation[0, 0])
                ),
                "finger_actuators": [model.actuator(a).name for a in actuators],
                "finger_actuated_joints": joints,
            }
        )
    return {
        "robot": robot,
        "label": spec.label,
        "rig_body": RIG_BODY,
        "rig_pos": data.xpos[rig].tolist(),
        "rig_yaw": math.atan2(rig_rotation[1, 0], rig_rotation[0, 0]),
        "geometry": {
            "spacing": RIG.spacing,
            "head_pos": list(RIG.head_pos),
            "head_pitch_deg": RIG.head_pitch_deg,
            "source": "RoboDojo env_cfg/robot/dual_x5.yml (= dual_yam.yml), env_cfg/camera/camera_config.yml",
        },
        "stand": {
            "on": bool(record.get("stand")),
            "geoms": [n for n in rig_geoms if n.startswith(f"{RIG_BODY}_stand_")],
        },
        "mount": {
            **(record.get("mount") or RigMount().as_dict()),
            "pedestal_geoms": [n for n in rig_geoms if n.startswith(f"{RIG_BODY}_pedestal_")],
        },
        "arms": arms,
        "cameras": cameras,
        "arm_drive": {**record["arm_drive"], "preset": record["arm_drive"]["source"].split(":", 1)[0]},
        "arm_actuators": _actuator_gains(model, [name for arm in spec.arms for name in arm.arm_joints]),
        "finger_drive": {
            **record["finger_drive"],
            "preset": record["finger_drive"]["source"].split(":", 1)[0],
            "actuators_per_arm": len(arms[0]["finger_actuators"]),
        },
        "actuators": int(sum(1 for a in range(model.nu) if model.actuator(a).name.startswith(f"{robot}_"))),
        "placement": {k: record.get(k) for k in ("layout", "layout_rig_pose", "placement", "rig_override")},
        "timestep": float(model.opt.timestep),
    }
