"""The published eef_abs interface (RoboProbe ``RoboDojo_Agent_L3_Inspect_EEF``) on the kitchen's dual ARX X5 / I2RT YAM.

The model-facing side of ``--robot-control model`` (model_robot.py): coordinate conversion, the motion tool schema,
the state block, and a scripted stand-in. Coordinate and tool conventions reuse
``cooke.robot.eef_interface``. ``robot_contract.py`` builds the kitchen runtime instructions from the
active robot and executor; experiment profiles select policy instructions. Differences are listed in :data:`DEVIATIONS`.

Frame ("world" in the texts): RoboDojo's world placed on the kitchen rig. RoboDojo stands its two arms at
(-/+0.3, -0.45, 0.765) facing +y on a 0.765 m table (env_cfg/robot/dual_x5.yml); kitchen_robots.py maps that to the rig
frame as ``rig = Rz(-90 deg) (p_robodojo - (0, -0.45, 0.765))``. Here the inverse is used for every number the model
sees: ``p_task = Rz(+90 deg) p_rig + (0, -0.45, 0.765)``. So +z is up, both bases face +y (toward the partner), +x is
lateral with the left arm on the -x side, the worktop the rig stands on is z = 0.765, and the arms read exactly the
numbers they would on RoboDojo's table, whatever the rig's pose in the kitchen.

Grasp point and orientation: the arm's ``tcp`` site (kitchen_robots: ``gripper_bias`` along the flange +x, the
approach axis) is the grasp point; the angle triple is RoboProbe's (pose.py): pitch about +x, roll about +y, yaw about
+z, applied to the straight-down reference (tool +x along -z). The YAM's tcp frame is the X5's turned 180 deg about the
tool axis (its jaw and camera sit the other way round at the start pose), so the YAM's frame is turned back by
:data:`TOOL_FIX` before the angles are read: both robots read pitch 90, roll 0, yaw 0 at their start pose.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from cooke.kitchen.scene_layout import read_layout

from cooke.robot import eef_interface as ex
from cooke.robot.kitchen_robots import DUAL_ARM_ROBOTS, robot_spec

ARMS = ex.ARMS
CAMERAS = ex.CAMERAS
HUMAN_CAMERA = ex.HUMAN_CAMERA
SOURCE = ex.SOURCE
CONTROL_HZ = ex.CONTROL_HZ
STEP_S = 1.0 / CONTROL_HZ
TASK_ORIGIN = np.array([0.0, -0.45, 0.765])
R_TASK_RIG = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
TABLE_Z = float(TASK_ORIGIN[2])
TOOL_FIX = {"arx5": np.eye(3), "yam": np.diag([1.0, -1.0, -1.0])}

DEVIATIONS = [
    "kitchen sandwich line (configs/tasks/*/scene.yaml), not a RoboDojo task: the table is the kitchen worktop under the "
    "rig; the frame the model calls world is RoboDojo's world placed on the rig (p = Rz(90 deg) p_rig + (0, -0.45, "
    "0.765)), so the bases, the table height and the bounds read as on RoboDojo's dual_x5 table",
    "grasp point: the arm's tcp site (kitchen_robots gripper_bias: 0.145 m on the X5, RoboProbe 0.1501; "
    "0.13165 m on the YAM); the YAM's tcp frame is turned 180 deg about the tool axis to RoboProbe's reference",
    "the robot model receives one forced function `act` with move_eef targets and optional speech",
    "the conversation goes to the model as one user message per turn in append-only blocks with explicit cache "
    "breakpoints (eef_abs_x5 DEVIATIONS 3)",
    "motion: MuJoCo Cartesian IK with joint-space fallback (ik), with MuJoCo path validation, speed and contact "
    "guards, settling, and jaw-after-arm sequence; waypoint timing follows RoboProbe",
    "planning feedback distinguishes IK search failure from collision on the tested path; neither establishes "
    "object or destination reachability. Execution contact and settling outcomes are reported separately in "
    "the next observation; internal contact identifiers stay in trace logs",
    "robot_contract generates interface instructions and measured calibration; profiles select policy instructions "
    "separately; recipe disclosure follows the experiment's information setting",
    "joint ranges: with the real arm drives (--robot-arm-model real) the X5's planner and IK keep the real arm's "
    "ranges (arx5-sdk config.h: joint1 -3.14..2.618, joint2 -0.05..3.5, joint3 -0.1..3.2, joint4 -1.6..1.55, joint5 "
    "-1.57..1.57, joint6 -2..2); RoboDojo's X5A.urdf and cuRobo config (used with isaac drives) allow +-10 rad on "
    "joints 1-5",
]
YAM_DEVIATION = (
    "the I2RT YAM uses measured model calibration; the inherited Cartesian bounds are command limits, "
    "not measured reachability; RoboProbe has no YAM embodiment"
)

WHO = {
    "astra": "gpt-6-astra-medium-openrouter",
    "sol-openrouter": "gpt-6.1-sol-medium-openrouter",
    "gemini-openrouter": "gemini-4-argon-medium-openrouter",
    "opus-openrouter": "claude-opus-5.5-medium-openrouter",
    "fable-openrouter": "claude-fable-5.2-medium-openrouter",
    "scripted": "scripted-standin",
}
DEFAULT_EFFORT = {
    "astra": "medium",
    "sol-openrouter": "medium",
    "gemini-openrouter": "medium",
    "opus-openrouter": "medium",
    "fable-openrouter": "medium",
}


def who(provider: str, effort: str | None = None) -> str:
    """WHO[provider], with a non-default reasoning effort in its place (gpt-6-astra-low-openrouter, as RoboDojo's)."""
    default = DEFAULT_EFFORT.get(provider)
    if effort and default and effort != default:
        return WHO[provider].replace(f"-{default}-", f"-{effort}-")
    return WHO[provider]


def check_robot(robot: str) -> None:
    if robot not in DUAL_ARM_ROBOTS:
        raise ValueError(f"--robot-control model drives the {' / '.join(DUAL_ARM_ROBOTS)} rig, not {robot!r}")


def layout_camera_pose(model, data, scenario: Path, name: str):
    """(eye, forward, up, vertical fov) in the world of the layout's ``cameras.<name>`` (kitchen frame: hri_kitchen):
    the fixed view a runner puts under ``render.fixed[HUMAN_CAMERA]`` (Sandwich and Cleanup H-R; one copy
    for hybrid_run and cleanup_collab)."""
    spec = (read_layout(scenario).get("cameras") or {})[name]
    k = model.body("hri_kitchen").id
    R, p = data.xmat[k].reshape(3, 3), data.xpos[k]
    eye, target = p + R @ np.asarray(spec["pos"], float), p + R @ np.asarray(spec["target"], float)
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    up = np.cross(right / np.linalg.norm(right), forward)
    return eye, forward, up, float(spec.get("fov", 60.0))


class TaskFrame:
    """World <-> task frame of a rig whose body has world pose (``rig_pos``, ``rig_rot``). ``table_z``: the worktop
    height the rig stands on in the task frame (RoboDojo's 0.765 by default; 0.95 on RoboDojo's raised collab table,
    model_robot.robodojo_table_z)."""

    def __init__(self, rig_pos, rig_rot, table_z: float = TABLE_Z):
        self.rig_pos = np.asarray(rig_pos, float).reshape(3).copy()
        self.rig_rot = np.asarray(rig_rot, float).reshape(3, 3).copy()
        self.R = R_TASK_RIG @ self.rig_rot.T
        self.origin = np.array([TASK_ORIGIN[0], TASK_ORIGIN[1], float(table_z)])

    @property
    def table_z(self) -> float:
        return float(self.origin[2])

    @classmethod
    def from_data(cls, model, data, rig_body: str = "robot_rig", table_z: float = TABLE_Z) -> "TaskFrame":
        body = model.body(rig_body).id
        return cls(data.xpos[body], data.xmat[body].reshape(3, 3), table_z)

    def point(self, p_world) -> np.ndarray:
        return self.R @ (np.asarray(p_world, float) - self.rig_pos) + self.origin

    def world_point(self, p_task) -> np.ndarray:
        return self.rig_pos + self.R.T @ (np.asarray(p_task, float) - self.origin)

    def rotation(self, r_world) -> np.ndarray:
        return self.R @ np.asarray(r_world, float).reshape(3, 3)

    def world_rotation(self, r_task) -> np.ndarray:
        return self.R.T @ np.asarray(r_task, float).reshape(3, 3)


def _quat(rotation) -> np.ndarray:
    import mujoco

    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(rotation, dtype=float).ravel())
    return quat


def values_from_tcp(frame: TaskFrame, robot: str, p_world, r_world) -> dict:
    """World tcp-site pose -> RoboProbe's named grasp-point values (task frame, degrees)."""
    rotation = frame.rotation(r_world) @ TOOL_FIX[robot]
    pitch, roll, yaw = ex.quat_to_angles(_quat(rotation))
    p = frame.point(p_world)
    return dict(x=float(p[0]), y=float(p[1]), z=float(p[2]), pitch_deg=pitch, roll_deg=roll, yaw_deg=yaw)


def tcp_from_values(frame: TaskFrame, robot: str, values: dict) -> tuple[np.ndarray, np.ndarray]:
    """Named grasp-point values -> the world (position, rotation) of the tcp site."""
    reference = ex.quat_to_matrix(ex.angles_to_quat(values["pitch_deg"], values["roll_deg"], values["yaw_deg"]))
    rotation = frame.world_rotation(reference @ TOOL_FIX[robot].T)
    return frame.world_point([values["x"], values["y"], values["z"]]), rotation


def gripper_value(arm, finger_q: float) -> float:
    """Measured finger joint 1 -> RoboDojo's gripper value: 1 at gripper_open, 0 at gripper_closed (clipped)."""
    span = arm.gripper_open - arm.gripper_closed
    return float(np.clip((float(finger_q) - arm.gripper_closed) / span, 0.0, 1.0))


def gripper_metres(arm, value: float) -> float:
    """RoboDojo gripper value (0 closed .. 1 open) -> finger target in metres (eval_env.py maps 1 to the open end)."""
    return float(arm.gripper_closed + float(np.clip(value, 0.0, 1.0)) * (arm.gripper_open - arm.gripper_closed))


def mount_poses(frame: TaskFrame, model, data, robot: str) -> dict:
    """{side: [x, y, z, qw, qx, qy, qz]} of each arm base in the task frame (RoboProbe's mounting appendix)."""
    poses = {}
    for arm in robot_spec(robot).arms:
        body = model.body(arm.base_body).id
        rotation = frame.rotation(data.xmat[body].reshape(3, 3))
        poses[arm.side] = np.r_[frame.point(data.xpos[body]), _quat(rotation)]
    return poses


ACT_DESCRIPTION = (
    "Your one tool call for this turn: set `tool` to move_eef and fill its object. "
    "All-null targets continue any accepted motion; speech is delivered independently."
)


def act_schema(limits: dict) -> dict:
    """The kitchen robot's motion-only act schema, retaining the published EE dimensions."""
    schema = ex.act_schema(limits)
    schema["properties"]["tool"]["enum"] = ["move_eef"]
    schema["properties"]["move_eef"]["type"] = "object"
    del schema["properties"]["give_up"]
    schema["required"] = ["tool", "move_eef"]
    schema["properties"]["move_eef"]["properties"]["targets"][
        "description"
    ] += ". For an idle arm, set all seven of its fields to null, including gripper."
    return schema


def bounds(mounts: dict, table_z: float = TABLE_Z) -> dict:
    return ex.bounds({arm: np.asarray(mounts[arm], float)[:3] for arm in ARMS}, table_z)


def deviations(robot: str, human_camera: bool, table_z: float = TABLE_Z) -> list[str]:
    out = list(DEVIATIONS)
    if abs(table_z - TABLE_Z) > 1e-9:
        out[0] = (
            "RoboDojo's collab table reproduced in the MuJoCo kitchen (a layout whose kitchen frame is RoboDojo's world, "
            f"the rig at RoboDojo's base line): the frame the model calls world is RoboDojo's world, table top "
            f"{table_z:.3f} as RoboDojo's scripted collab tasks raise it (p = Rz(90 deg) p_rig + (0, -0.45, "
            f"{table_z:.3f})), so the bases, the table height and the bounds read as in RoboDojo's collab X5 runs"
        )
    if robot == "yam":
        out.append(YAM_DEVIATION)
    if human_camera:
        out.append(
            ex.HUMAN_CAMERA_DEVIATION.replace("table corner beside the left arm", "worktop corner beside the left arm")
        )
    return out


CONTACT_TEXT = "default"
PERSON_BODY = (
    r"^(rh_|lh_|r_|l_|torso_|head_|left_(arm|hand|eef|mount|foot)|right_(arm|hand|eef|mount|foot)"
    r"|base$|whole_body$|lower_body$)"
)
NEUTRAL_HOLD = "To wait, command the current pose again: the arms hold still for that turn."
MOTION_SCOPE = (
    "This result applies to this motion attempt. Reachability of the object or destination by other approaches "
    "remains undetermined."
)


def contact_text_style() -> str:
    return CONTACT_TEXT


def person_part(names) -> str | None:
    """'the person's right hand' for the first GR1 body among ``names`` (None when no name is the person's)."""
    import re

    for name in names:
        name = str(name).strip()
        if not re.match(PERSON_BODY, name):
            continue
        if name.startswith(("rh_", "right_hand", "right_eef")):
            return "the person's right hand"
        if name.startswith(("lh_", "left_hand", "left_eef")):
            return "the person's left hand"
        if name.startswith(("r_", "right_")):
            return "the person's right arm"
        if name.startswith(("l_", "left_")):
            return "the person's left arm"
        return "the person's body"
    return None


def _pair(detail: str) -> list[str]:
    """'a with b, 5 mm' / 'right arm: a with b at 6% of the path' -> [a, b]."""
    text = str(detail).split(":", 1)[-1].split(",")[0].split(" at ")[0]
    return [part.strip() for part in text.split(" with ")]


def neutral_blocked(arm: str, detail: str) -> str | None:
    part = person_part(_pair(detail))
    if part is None:
        return None
    return (
        f"the {arm} arm paused on contact with {part} during execution ({contact_detail(detail)}). "
        f"The arm is holding its paused pose. {NEUTRAL_HOLD.rstrip('.')}"
    )


def contact_detail(detail: str, *, robot_bodies=()) -> str:
    """Expose contact category and measured severity, never simulator identifiers."""
    import re

    pair = _pair(detail)
    part = person_part(pair)
    if part is None:
        part = (
            "the robot's own links (self-contact)"
            if len(pair) == 2 and all(name in robot_bodies for name in pair)
            else "an external object or fixture"
        )
    measurements = re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?: mm|% of the path)", str(detail))
    return part + (", " + ", ".join(measurements) if measurements else "")


def refusal_text(arm: str, status: str, *, robot_bodies=()) -> str:
    """Report the tested pose/path and execution stage without claiming global unreachability."""
    status = str(status)
    wait = ""
    if status.startswith("collision"):
        detail = status[len("collision (") :].rstrip(")")
        reason = f"collision predicted on the tested path ({contact_detail(detail, robot_bodies=robot_bodies)})"
        if contact_text_style() == "neutral" and person_part(_pair(detail)) is not None:
            wait = " " + NEUTRAL_HOLD
    else:
        reason = status
    return f"{arm} arm motion not started: {reason}. Neither arm moved. {MOTION_SCOPE}{wait}"


def outcome_text(parts: list[tuple[str, str, str]], *, robot_bodies=()) -> str:
    """Describe execution outcomes separately from geometric arrival and object grasp."""
    lines = []
    neutral = contact_text_style() == "neutral"
    for arm, status, detail in parts:
        if status == "blocked" and neutral and neutral_blocked(arm, detail):
            lines.append(neutral_blocked(arm, detail))
        elif status == "blocked":
            lines.append(
                f"the {arm} arm was stopped by contact on the way ({contact_detail(detail, robot_bodies=robot_bodies)})"
            )
        elif status == "timeout":
            lines.append(f"the {arm} arm did not settle at the target in time ({detail})")
        elif status == "settled":
            lines.append(f"the {arm} arm settled away from the target ({detail})")
        elif status == "jaw_timeout":
            lines.append(f"the {arm} gripper reached its settling time limit ({detail}); check its current state")
    return ("Execution: " + "; ".join(lines) + ". " + MOTION_SCOPE) if lines else ""


class StandIn:
    """A no-API ``act`` answerer from privileged state: one arm carries one item toward a destination.

    Before each call the controller sets ``privileged`` (control thread): ``items`` {name: task-frame centre of mass},
    ``values`` {arm: grasp-point values}, ``grippers`` {arm: 0..1}, ``mounts``, ``last`` (the previous call's result
    text) and ``reachable(arm, xyz) -> bool`` (a top-down IK probe). Phases (:data:`PHASES`): open and go above the item
    (top-down), down, close, up, above the destination (or the reachable point nearest it on the way), down, open, up,
    then give_up "done". A refused call is sent again 2 cm higher, at most three times, then the stand-in gives up.
    """

    PHASES = ("above", "down", "close", "lift", "carry", "lower", "release", "retreat")
    HOVER = 0.10
    LIFT = 0.12
    RETRIES = 3

    def __init__(self, item: str = "tomato", destination: str = "cutting_board", grasp_below: float = 0.005):
        self.item, self.destination, self.grasp_below = item, destination, grasp_below
        self.k, self.tries, self.arm, self.drop, self.base, self.pitch = -1, 0, None, None, None, None
        self.privileged = None
        self.metadata = dict(provider="scripted", model="scripted-standin", effort="none", item=item, to=destination)

    def _move(self, arm, xyz=None, gripper=None, flat=False, note="", pitch=None):
        named = {label: None for label in ex.labels()}
        if xyz is not None:
            for axis, value in zip(ex.POSITION_AXES, xyz):
                named[f"{arm}_{axis}"] = round(float(value), 4)
        if flat:
            named[f"{arm}_pitch_deg"] = named[f"{arm}_roll_deg"] = named[f"{arm}_yaw_deg"] = 0.0
        if pitch is not None:
            named[f"{arm}_pitch_deg"] = float(pitch)
        if gripper is not None:
            named[f"{arm}_gripper"] = float(gripper)
        return dict(tool="move_eef", move_eef=dict(targets=named, note=f"scripted: {note}"), give_up=None)

    @staticmethod
    def _give_up(reason: str):
        return dict(tool="give_up", move_eef=None, give_up=dict(reason=reason, hindsight="")), {}

    def decide(self, instructions, prompt, jpegs, schema):
        info = self.privileged or {}
        items = info.get("items") or {}
        if self.item not in items:
            return self._give_up(f"no {self.item} in the scene")
        item = np.asarray(items[self.item], float)
        last = str(info.get("last", ""))
        refused = self.k >= 0 and ("motion not started" in last or "split it" in last)
        if refused:
            self.tries += 1
            if self.tries > self.RETRIES:
                return self._give_up(f"scripted stand-in: {self.PHASES[self.k]} refused {self.RETRIES + 1} times")
        else:
            self.k, self.tries = self.k + 1, 0
        if self.k >= len(self.PHASES):
            return self._give_up("scripted stand-in done")
        if self.arm is None:
            mounts = info.get("mounts") or {}
            self.arm = min(ARMS, key=lambda a: float(np.linalg.norm(np.asarray(mounts[a])[:2] - item[:2])))
        arm, phase, up = self.arm, self.PHASES[self.k], np.array([0.0, 0.0, 0.02 * self.tries])
        here = np.array([info["values"][arm][a] for a in ex.POSITION_AXES])
        if phase == "above":
            self.base = item - [0.0, 0.0, self.grasp_below]
            return self._move(arm, self.base + [0, 0, self.HOVER] + up, 1.0, flat=True, note="above the item"), {}
        if phase == "down":
            return self._move(arm, self.base + up, note="down to the item"), {}
        if phase == "close":
            return self._move(arm, gripper=0.0, note="close"), {}
        if phase == "lift":
            return self._move(arm, here + [0, 0, self.LIFT], note="lift"), {}
        if phase == "carry":
            if self.drop is None:
                target = np.asarray(items.get(self.destination, item), float)
                carry_z = max(here[2], float(target[2]) + 0.10)
                probe = info.get("reachable") or (lambda a, p, pitch=0.0: True)
                self.drop, self.pitch = here, None
                for u in np.linspace(1.0, 0.0, 11):
                    point = np.r_[here[:2] + u * (target[:2] - here[:2]), carry_z]
                    pitch = next((p for p in (0.0, 30.0, 45.0) if probe(arm, point, p)), None)
                    if pitch is not None:
                        self.drop, self.pitch = point, pitch
                        break
            return self._move(arm, self.drop + up, note="carry", pitch=self.pitch), {}
        if phase == "lower":
            return self._move(arm, self.drop - [0, 0, 0.06] + up, note="lower", pitch=self.pitch), {}
        if phase == "release":
            return self._move(arm, gripper=1.0, note="release"), {}
        return self._move(arm, here + [0, 0, self.HOVER / (1 + self.tries)], note="retreat"), {}


DEFAULT_GOAL = "Complete the task together with the person."


def kitchen_goal(timeline=None) -> str:
    """The robot's instruction: the scenario timeline's goal, else DEFAULT_GOAL (every task run sets its own)."""
    goal = getattr(timeline, "task_goal", None) if timeline is not None else None
    if not goal:
        goal = DEFAULT_GOAL
    return str(goal)


def joint_steps(paths: dict) -> int:
    """RoboProbe's waypoint count: no joint moves more than ARM_STEP_RAD per 25 Hz waypoint (``ex.arm_steps``)."""
    return ex.arm_steps(paths)


def gripper_steps(moves: dict) -> int:
    return ex.gripper_steps(moves)


def angle_between(r1, r2) -> float:
    """Degrees between two rotation matrices."""
    cos = (np.trace(np.asarray(r1).T @ np.asarray(r2)) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(cos, -1.0, 1.0))))
