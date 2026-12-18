"""The published zero-shot GPT-6 Astra interface (``--action-mode eef_abs``) on RoboDojo's two ARX X5 arms.

The embodiment RoboProbe's ``RoboDojo_Agent_L3_Inspect_EEF`` was written for (third_party/RoboProbe, Apache-2.0, commit
52300752): 14 named world-frame grasp-point dimensions (``left_x`` ... ``right_gripper``), RoboDojo's three cameras
(cam_head, cam_left_wrist, cam_right_wrist), RoboDojo's own cuRobo planner turning each absolute flange pose into a
joint path (the Isaac runner plans: scripts/tools/run_robodojo_scene.py), the path resampled so no joint moves more
than 0.05 rad per env step, the jaw moved once the arm has arrived. The pose maths (``pose.py``), the operating notes
(``docs.py``), the system message, the tool description and the result texts are theirs, word for word where the
setting allows; every change is listed in DEVIATIONS (the Panda port's choices, eef_abs.py, kept the same so the two
robots' runs compare).
"""

import json
import math

import numpy as np

SOURCE = "RoboProbe 52300752080325086095854e01977a8cf281b684 (Apache-2.0), policy RoboDojo_Agent_L3_Inspect_EEF"
ARMS = ("left", "right")
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
HUMAN_CAMERA = "cam_corner_left"
HUMAN_CAMERA_VIEW = dict(eye=(-0.75, -0.65, 0.45), target=(0.05, 0.45, 0.32), fov=55.0)
HUMAN_CAMERA_NOTE = (
    "A fourth camera, cam_corner_left, stands fixed at the table's corner beside the left arm and looks across the "
    "table at the person working on the other side, so you can see what the person is doing and where their hands "
    "are."
)
HUMAN_CAMERA_DEVIATION = (
    "--robot-human-cam: a fourth RGB camera (cam_corner_left, fixed at the table corner beside the left arm, facing "
    "the person) and one sentence in the embodiment notes naming it; RoboProbe has the three RoboDojo cameras only"
)
MAX_LLM_CALLS = 170
IMAGE_HORIZON = 2
CONTROL_HZ = 25.0
MAX_DURATION_S = 10.0
ARM_STEP_RAD = 0.05
GRIPPER_DWELL_STEP = 0.18
OMITTED = "[earlier camera image omitted to save context]"

TOP_DOWN_QUAT_WXYZ = (0.5, -0.5, 0.5, 0.5)
GRASP_POINT_OFFSET_M = 0.1501
JAW_DEPTH_M = 0.015
GRASP_REACH_M = 0.80
MIN_GRASP_BELOW_TABLE_M = 0.065
POSITION_AXES = ("x", "y", "z")
ANGLE_AXES = ("pitch_deg", "roll_deg", "yaw_deg")
ANGLE_BOUNDS = {"pitch_deg": (-180.0, 180.0), "roll_deg": (-90.0, 90.0), "yaw_deg": (-180.0, 180.0)}
GRIPPER_BOUNDS = (0.0, 1.0)

DEVIATIONS = [
    "collab_pick_place_x5 (scripted_tasks.py), not a RoboDojo benchmark task: the table is the kitchen worktop "
    "(0.95 m, RoboDojo's slab raised 0.185 m, the arm bases and head camera with it), and the numbers in the notes "
    "(table height, base origins, bounds) are this scene's",
    "the two tools are offered as one forced function `act` with a `tool` field (move_eef or give_up) and the move_eef "
    "targets as 14 nullable numbers (null = unnamed): our providers force exactly one strict function call",
    "the conversation goes to the model as one user message per turn holding the whole text history (observations, "
    "calls, results), not as multi-turn API messages; cache-friendly packing: each turn's "
    "camera lines name the image by turn and camera and are never rewritten, a trailing block lists the attached "
    "images (those of the last two observation turns) in order, the images follow it",
    "the embodiment notes drop the return-home scoring paragraph (collab_pick_place_x5 does not score the arms' pose)",
    "the goal turn has no TASK RECIPE: RoboProbe has none for collab_pick_place",
]


def _axis_quat(axis: int, radians: float) -> np.ndarray:
    q = np.zeros(4)
    q[0], q[axis + 1] = math.cos(radians / 2.0), math.sin(radians / 2.0)
    return q


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """wxyz product, ``a`` applied after ``b``."""
    w0, x0, y0, z0 = (float(v) for v in a)
    w1, x1, y1, z1 = (float(v) for v in b)
    return np.array(
        [
            w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
            w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
            w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
            w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
        ]
    )


def quat_normalize(q) -> np.ndarray:
    q = np.asarray(q, float).reshape(-1)
    return q / np.linalg.norm(q)


def quat_to_matrix(q) -> np.ndarray:
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


_REFERENCE = np.asarray(TOP_DOWN_QUAT_WXYZ, float)


def angles_to_quat(pitch_deg: float, roll_deg: float, yaw_deg: float) -> np.ndarray:
    """Pitch about world +x, then roll about world +y, then yaw about world +z, applied to the top-down reference."""
    rotation = _axis_quat(0, math.radians(pitch_deg))
    rotation = quat_multiply(_axis_quat(1, math.radians(roll_deg)), rotation)
    rotation = quat_multiply(_axis_quat(2, math.radians(yaw_deg)), rotation)
    return quat_multiply(rotation, _REFERENCE)


def quat_to_angles(q) -> tuple[float, float, float]:
    w, x, y, z = _REFERENCE
    m = quat_to_matrix(quat_multiply(quat_normalize(q), np.array([w, -x, -y, -z])))
    roll = math.asin(float(np.clip(-m[2, 0], -1.0, 1.0)))
    if abs(math.cos(roll)) > 1e-7:
        pitch = math.atan2(float(m[2, 1]), float(m[2, 2]))
        yaw = math.atan2(float(m[1, 0]), float(m[0, 0]))
    else:
        yaw = 0.0
        sign = 1.0 if m[2, 0] < 0 else -1.0
        pitch = math.atan2(sign * float(m[0, 1]), float(m[1, 1]))
    return math.degrees(pitch) + 0.0, math.degrees(roll) + 0.0, math.degrees(yaw) + 0.0


def tool_axis(q) -> np.ndarray:
    return quat_to_matrix(q)[:, 0]


def pose_to_values(pose) -> dict:
    """``[x, y, z, qw, qx, qy, qz]`` flange pose -> named grasp-point values."""
    pose = np.asarray(pose, float).reshape(-1)
    pitch, roll, yaw = quat_to_angles(pose[3:7])
    p = pose[:3] + GRASP_POINT_OFFSET_M * tool_axis(pose[3:7])
    return dict(x=float(p[0]), y=float(p[1]), z=float(p[2]), pitch_deg=pitch, roll_deg=roll, yaw_deg=yaw)


def values_to_pose(values: dict) -> np.ndarray:
    """Named grasp-point values -> the ``[x, y, z, qw, qx, qy, qz]`` flange pose the planner takes."""
    q = angles_to_quat(values["pitch_deg"], values["roll_deg"], values["yaw_deg"])
    grasp = np.array([values["x"], values["y"], values["z"]], float)
    return np.concatenate([grasp - GRASP_POINT_OFFSET_M * tool_axis(q), q])


def orientation_error_deg(a, b) -> float:
    dot = float(abs(np.dot(quat_normalize(a), quat_normalize(b))))
    return math.degrees(2.0 * math.acos(min(1.0, dot)))


def labels() -> tuple[str, ...]:
    return tuple(f"{arm}_{axis}" for arm in ARMS for axis in (*POSITION_AXES, *ANGLE_AXES, "gripper"))


def bounds(bases: dict, table_z: float) -> dict:
    """Advertised [low, high] per dimension: a box of GRASP_REACH_M around each base, z from just under the table."""
    limits = {}
    for arm in ARMS:
        origin = bases[arm]
        for k, axis in enumerate(POSITION_AXES):
            low, high = origin[k] - GRASP_REACH_M, origin[k] + GRASP_REACH_M
            if axis == "z":
                low = table_z - MIN_GRASP_BELOW_TABLE_M
            limits[f"{arm}_{axis}"] = (round(float(low), 3), round(float(high), 3))
        for axis, span in ANGLE_BOUNDS.items():
            limits[f"{arm}_{axis}"] = span
        limits[f"{arm}_gripper"] = GRIPPER_BOUNDS
    return limits


def bounds_text(limits: dict) -> str:
    return ", ".join(f"{label}: [{limits[label][0]:.4g}, {limits[label][1]:.4g}]" for label in labels())


def _cardinal(vector: np.ndarray) -> str | None:
    for name, axis in (("+x", (1, 0, 0)), ("-x", (-1, 0, 0)), ("+y", (0, 1, 0)), ("-y", (0, -1, 0)),
                       ("+z", (0, 0, 1)), ("-z", (0, 0, -1))):  # fmt: skip
        if np.allclose(vector, axis, atol=1e-3, rtol=0.0):
            return name
    return None


def mounting_notes(mount_poses: dict) -> str:
    """RoboProbe's live mounting appendix from the arms' root poses ``[x, y, z, qw, qx, qy, qz]``."""
    lines = ["RoboDojo mounting (base poses are fixed embodiment configuration):"]
    for side in ARMS:
        pose = np.asarray(mount_poses[side], float).reshape(-1)
        rotation = quat_to_matrix(pose[3:])
        names = tuple(_cardinal(rotation[:, k]) for k in range(3))
        origin = ", ".join(f"{v:.3f}" for v in pose[:3])
        if all(names):
            axes = f"base +x maps to world {names[0]}, base +y to world {names[1]}, base +z to world {names[2]}"
        else:
            columns = ", ".join("(" + ", ".join(f"{v:.3f}" for v in rotation[:, k]) + ")" for k in range(3))
            axes = f"base +x/+y/+z axes in world are {columns}"
        lines.append(f"- {side} base origin in world: ({origin}) m; {axes}.")
    return "\n".join(lines)


def embodiment_notes(table_z: float, mount_poses: dict) -> str:
    floor = table_z + JAW_DEPTH_M / 2
    clear = table_z + JAW_DEPTH_M
    notes = f"""Two identical 6-DoF ARX X5 arms, prefixed left_ and right_, each with a
parallel-jaw gripper. World frame: +z is up, both bases face world +y (see the
mounting note below), and +x is the lateral axis with the left arm on the -x
side. The table surface is at z = {table_z:.3f}, and each grasp point reaches about
{GRASP_REACH_M:.2f} m from its own base.
Every position, commanded and reported, is the point between the jaws where an
object is held. To grasp something resting on the table, name that object's
own position: no tool offset is yours to add.
The jaws are {JAW_DEPTH_M * 1000:.0f} mm deep along the tool axis and the commanded point is their
centre, so a straight-down grasp reaches no lower than z = {floor:.4f} before the
table stops it. Anything flat lying on the table, such as a tile, a card or a
token, is therefore grasped at a grasp-point z of about {floor:.4f} rather than at
an estimated centre height: naming a lower z is safe and lands in the same
place, while a z above {clear:.2f} closes the jaws entirely above such an object.
Objects tall enough to stand above the table are grasped at their own height
as usual.
Gripper 0 is fully closed, 1 is fully open, and commanding 0 always closes as
far as the object allows.
Each wrist camera rides its own arm, so which views you have is itself
something you can command. When the head camera is blocked, or the working
arm's own wrist sits too close to show what it is doing, move the idle arm
until its wrist looks at the work: a motion that only buys a view is worth its
env steps when the alternative is aiming blind.
On anything that is not a simple block, where you take hold of it decides how
hard the rest of the task is. Choose the grasp that leaves the part you still
have to insert, pour from, hang or set down clear of the jaws and pointing the
way it will need to go, rather than whichever face is easiest to close on.
Scale every motion to how close it is to touching something. Full-size moves
belong in free space; once the jaws are within about a centimetre of the
object, the table, or wherever a held object is going down, keep corrections
to a few millimetres per call and re-read the cameras between them. A carried
object extends the hand, so measure that centimetre from the edges of whatever
is held, not from the jaws.
When a task is built from several placements, the order they are done in is
part of the task rather than a detail. Work out which piece has to be in place
before which, and do first whatever the rest will stand on, reach over, or
need the room beside.
The advertised per-dimension bounds only reject gross magnitude errors: a pose
inside them can still be refused as unreachable by the Cartesian planner, and
that refusal spends a turn and gains no env steps, so keep targets near the
current grasp point. A refusal is likelier the more one call asks for, so
travel to the new position first and turn the tool in a later call rather than
doing both at once. Large rotations are more reliable in two or three steps
than in one. Both arms named in one call are planned as a unit and refused as
one: a pose the planner will not take for either arm leaves the other standing
still as well, so move one arm at a time whenever either target is uncertain."""
    return notes + "\n\n" + mounting_notes(mount_poses)


def move_eef_description(limits: dict) -> str:
    return (
        "Move to absolute world-frame grasp-point targets. Name only the "
        "dimensions you intend to change; every unnamed dimension holds "
        "its observed value, so lowering one hand 2 cm is a single "
        "entry. Positions are metres. Orientation is three angles in "
        "degrees measured from a straight-down grasp, not absolute "
        "world angles: at "
        "pitch_deg=roll_deg=yaw_deg=0 the outward tool axis points at "
        "world -z. pitch_deg turns about world +x (0 is straight down, "
        "+90 is horizontal pointing at world +y), roll_deg about world "
        "+y, and yaw_deg about world +z, which is the jaw rotation of a "
        "straight-down grasp. Naming dimensions of both arms moves them "
        "simultaneously along time-aligned paths. The motion plays at a "
        "fixed safe speed, so how long it takes follows from how far it "
        f"goes; a move needing over {MAX_DURATION_S:g}s is refused "
        "and has to be split. A gripper value named alongside a pose "
        "moves the jaw only after the arm has arrived, so naming both "
        "in one call is a safe way to grasp at a pose. "
        f"Per-dimension bounds: {bounds_text(limits)}."
    )


GIVE_UP_DESCRIPTION = "End the episode because the task cannot be completed."
ACT_DESCRIPTION = (
    "Your one tool call for this turn: set `tool` to move_eef or give_up and fill that tool's object (the other one "
    "null). Each object's description is the tool's own."
)


def act_schema(limits: dict) -> dict:
    """One strict function standing for the two tools (DEVIATIONS 2)."""
    nullable = {"type": ["number", "null"]}
    targets = {
        "type": "object",
        "description": "Map of dimension name to value (null: not named, keeps its observed value). Valid names: "
        + ", ".join(labels()),
        "properties": {label: dict(nullable) for label in labels()},
        "required": list(labels()),
        "additionalProperties": False,
    }
    move = {
        "type": ["object", "null"],
        "description": move_eef_description(limits),
        "properties": {
            "targets": targets,
            "note": {
                "type": "string",
                "description": "What you observe right now and why you chose this motion, in one or two plain "
                "sentences.",
            },
        },
        "required": ["targets", "note"],
        "additionalProperties": False,
    }
    give_up = {
        "type": ["object", "null"],
        "description": GIVE_UP_DESCRIPTION,
        "properties": {"reason": {"type": "string"}, "hindsight": {"type": "string"}},
        "required": ["reason", "hindsight"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "enum": ["move_eef", "give_up"]},
            "move_eef": move,
            "give_up": give_up,
        },
        "required": ["tool", "move_eef", "give_up"],
        "additionalProperties": False,
    }


def state_block(instruction: str, values: dict, grippers: dict, joints: dict) -> str:
    """``values``: arm -> pose_to_values (or None), ``grippers``: arm -> 0..1, ``joints``: arm -> 6 angles."""
    lines = [
        f"Instruction: {instruction}",
        "World-frame grasp-point state, named as move_eef takes them (metres; degrees from the straight-down "
        "reference):",
    ]
    for label in labels():
        arm, _, axis = label.partition("_")
        if axis == "gripper":
            lines.append(f"{label}={grippers[arm]:.2f}")
        elif values.get(arm) is None:
            lines.append(f"{label}=unavailable")
        elif axis in ANGLE_AXES:
            lines.append(f"{label}={values[arm][axis]:.1f}")
        else:
            lines.append(f"{label}={values[arm][axis]:.4f}")
    lines.append("Arm joint angles, radians, for context; not commandable:")
    for arm in ARMS:
        lines.extend(f"{arm}_joint{k + 1}={float(q):.4f}" for k, q in enumerate(joints[arm]))
    return "\n".join(lines)


def arrival_text(parts: list[tuple[str, float, float]]) -> str:
    """``parts``: (arm, offset m, angle deg) for the arms the previous move_eef targeted."""
    if not parts:
        return ""
    body = "; ".join(f"{arm} {offset * 1000:.0f} mm and {angle:.1f} deg away" for arm, offset, angle in parts)
    return f"Arrival check for the previous move_eef target: {body}."


def accepted_text(steps: int, gripper_steps: int, moved: bool) -> str:
    text = f"Accepted: playing {steps} waypoints ({steps / CONTROL_HZ:.1f}s)."
    if gripper_steps:
        text += f" The last {gripper_steps} move the gripper, after the arm motion settles."
    if moved:
        text += " The next observation reports how close the grasp point landed."
    return text


def too_long_text(steps: int) -> str:
    return (
        f"this motion needs {steps / CONTROL_HZ:.1f}s at the safe speed, over the {MAX_DURATION_S:g}s playout cap; "
        "split it into smaller motions"
    )


def parse_targets(act: dict | None, limits: dict) -> tuple[dict | None, str | None]:
    """arm -> {axis: value} of the named dimensions, or RoboProbe's repair message (_parse_targets)."""
    raw = (act or {}).get("targets")
    if not isinstance(raw, dict):
        return None, "move_eef.targets must be a non-empty object of dimension name to value"
    valid, by_arm = labels(), {}
    for label, value in raw.items():
        if value is None:
            continue
        if label not in valid:
            return None, f"unknown dimension {label!r}; valid names: {', '.join(valid)}"
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            return None, f"value for {label!r} must be a finite number, got {value!r}"
        low, high = limits[label]
        if not low <= float(value) <= high:
            return None, f"target for {label!r} is outside [{low:.4g}, {high:.4g}]"
        arm, _, axis = label.partition("_")
        by_arm.setdefault(arm, {})[axis] = float(value)
    if not by_arm:
        return None, "move_eef.targets must be a non-empty object of dimension name to value"
    return by_arm, None


def arm_steps(paths: dict) -> int:
    """Waypoints that keep every joint under ARM_STEP_RAD per env step (per-joint total variation of each path)."""
    steps = 0
    for path in paths.values():
        if len(path) >= 2:
            travel = np.abs(np.diff(path, axis=0)).sum(axis=0)
            steps = max(steps, int(np.ceil(travel / ARM_STEP_RAD).max()))
    return steps


def gripper_steps(moves: dict) -> int:
    """``moves``: arm -> (start, target) gripper values."""
    return max((int(np.ceil(abs(b - a) / GRIPPER_DWELL_STEP)) for a, b in moves.values()), default=0)


def resample_path(path: np.ndarray, steps: int) -> np.ndarray:
    """``steps`` waypoints ending on the planned target, starting one interval in (the first point is where the arm
    already is)."""
    source = np.linspace(0.0, 1.0, len(path))
    target = np.linspace(0.0, 1.0, steps + 1)[1:]
    return np.stack([np.interp(target, source, path[:, j]) for j in range(path.shape[1])], axis=1).astype(np.float32)


IMAGE_INDEX_HEADER = "--- attached camera images ---"
IMAGE_INDEX_FOOTER = "Every other camera image named above is an earlier camera image omitted to save context."


def image_name(turn_number: int, camera: str) -> str:
    return f"[image turn {turn_number} {camera}]"


def history_window(turns: int, window: int | None, step: int = 1) -> int:
    """How many of the first ``turns`` a windowed Conversation leaves out: a multiple of ``step`` that keeps at least
    ``window`` turns (0 without a window). With no provider cache (google/gemini-4-argon on OpenRouter read nothing
    from cache) the whole history's cost grows with every call; the window bounds it."""
    if window is None or turns <= window:
        return 0
    step = max(1, int(step))
    return (turns - int(window)) // step * step


class Observation(str):
    """An observation's text, as before, with its two parts for the frames-v1 history (render_frames): ``state`` (the
    instruction, measured grasp-point state, grippers, joint angles, camera calibration, steps remaining: sent only
    for the latest turn) and ``events`` (arrival check, execution outcome, the person's lines: kept in the history)."""

    def __new__(cls, text, state="", events=""):
        value = super().__new__(cls, text)
        value.state, value.events = str(state), str(events)
        return value

    def __reduce__(self):
        return Observation, (str(self), self.state, self.events)


class Conversation:
    """The Inspect conversation as one prompt per call (DEVIATIONS 3), in append-only blocks for prefix caching.

    ``render()`` returns (blocks, index, jpegs): ``blocks`` the history (the goal, then per turn its observation with
    camera lines naming the images by turn and camera, each call and each result), never rewritten; ``index`` the
    trailing list of the attached images (the last IMAGE_HORIZON observation turns), ``jpegs`` in that order."""

    def __init__(self, instruction: str):
        self.goal = f"Goal: {instruction}"
        self.turns: list[dict] = []

    def observe(self, text: str, step: int, jpegs: dict) -> None:
        self.turns.append(dict(text=text, step=step, jpegs=jpegs, calls=[]))

    def answer(self, call: dict | None, result: str) -> None:
        if self.turns:
            self.turns[-1]["calls"].append((call, result))

    def render(self, window: int | None = None, step: int = 1, image_turns: int = IMAGE_HORIZON
               ) -> tuple[list[str], str, list[bytes]]:  # fmt: skip
        """``window`` (None: every turn): only the latest turns, at least ``window`` and fewer than ``window + step``;
        the first one shown moves ``step`` turns at a time, so the blocks stay append-only between its moves, and one
        block after the goal names the turns left out (history_window). ``image_turns``: the latest observation turns
        whose images are attached (IMAGE_HORIZON)."""
        hidden = history_window(len(self.turns), window, step)
        blocks, images, index = [self.goal], [], [IMAGE_INDEX_HEADER]
        if hidden:
            blocks.append(f"--- turns 1-{hidden} left out to save context (your earlier observations, calls and "
                          "results) ---")  # fmt: skip
        shown = {id(turn) for turn in self.turns[-max(1, int(image_turns)):]}
        for k, turn in enumerate(self.turns):
            if k < hidden:
                continue
            lines = [f"\n--- observation (turn {k + 1}) ---\n{turn['text']}"]
            for camera, jpeg in turn["jpegs"].items():
                lines.append(f"camera '{camera}' (step {turn['step']}): {image_name(k + 1, camera)}")
                if id(turn) in shown:
                    images.append(jpeg)
                    index.append(f"image {len(images)}: {image_name(k + 1, camera)}")
            blocks.append("\n".join(lines))
            for call, result in turn["calls"]:
                if call is not None:
                    blocks.append(f"--- your tool call ---\n{json.dumps(call)}")
                blocks.append(f"--- tool result ---\n{result}")
        if not images:
            index.append("none")
        index.append(IMAGE_INDEX_FOOTER)
        return blocks, "\n".join(index), images

    def render_frames(self, back: tuple = (2, 1), step_s: float = 1.0) -> tuple[list[str], str, list[bytes]]:
        """The ``frames-v1`` history (model_robot_providers.FRAME_HISTORY, settings.yaml robot.history), never rewritten:
        the goal, then per turn its sim time and events (Observation.events: arrival check, execution outcome, the
        person's lines; no robot state, no camera lines), each call and each result. ``index`` (after the last block):
        the latest turn's robot state (Observation.state), then the list of the attached images: the latest turn's and
        those of the turns ``back`` observations before it (fewer at the start), each named with its sim time."""
        blocks = [self.goal]
        for k, turn in enumerate(self.turns):
            events = getattr(turn["text"], "events", turn["text"]) or "(no new events)"
            blocks.append(f"\n--- observation (turn {k + 1}, t = {turn['step'] * step_s:.1f} s) ---\n{events}")
            for call, result in turn["calls"]:
                if call is not None:
                    blocks.append(f"--- your tool call ---\n{json.dumps(call)}")
                blocks.append(f"--- tool result ---\n{result}")
        last = len(self.turns) - 1
        now = self.turns[last]["step"] if self.turns else 0
        state = getattr(self.turns[last]["text"], "state", "") if self.turns else ""
        index = [f"--- current robot state (turn {last + 1}, t = {now * step_s:.1f} s) ---\n{state}"] if state else []
        images = []
        index.append(IMAGE_INDEX_HEADER + " (the latest observation and earlier ones, oldest first)")
        for k in sorted({last - int(b) for b in back if last - int(b) >= 0} | ({last} if self.turns else set())):
            turn = self.turns[k]
            when = "latest" if k == last else f"{(now - turn['step']) * step_s:.1f} s before the latest"
            for camera, jpeg in turn["jpegs"].items():
                images.append(jpeg)
                index.append(f"image {len(images)}: {image_name(k + 1, camera)} (t = {turn['step'] * step_s:.1f} s, "
                             f"{when})")  # fmt: skip
        if not images:
            index.append("none")
        return blocks, "\n".join(index), images
