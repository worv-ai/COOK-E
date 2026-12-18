"""Scripted human pick-and-place for RoboDojo layouts that have no recorded partner trajectory.

Produces the same gripper-style path human_retarget turns into a human clip (grasp point, hand frame with z = approach
and y = finger closing axis, finger opening, hold events), so a scripted task and a Franka replay share one pipeline.

Per item: reach above it, descend, close, lift, carry above the container, lower, open, retreat; finally back to rest.
Every segment is a minimum-jerk move (zero velocity and acceleration at both ends, bell-shaped speed) whose duration
grows with distance, the classic model of human point-to-point reaching (Flash & Hogan 1985).
"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

REPO_DIR = Path(__file__).resolve().parents[2]
RD_ASSETS = REPO_DIR / "third_party" / "RoboDojo" / "Assets"
OPEN = 0.04


def min_jerk(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    s = np.linspace(0.0, 1.0, max(n, 2))
    s = 10 * s**3 - 15 * s**4 + 6 * s**5
    return a + (b - a) * s[:, None]


def table_edge(task: str, eval_seed: int, layout: int) -> tuple[float, float]:
    """(top z, the human's edge y) of a layout's table."""
    table = json.loads(layout_path(task, eval_seed, layout).read_text())["Table"]
    return (
        float(table["default_pos"][2] + table["scale"][2] / 2),
        float(table["default_pos"][1] + table["scale"][1] / 2),
    )


EDGE_CLEARANCE = 0.13


def _off_table(point: np.ndarray, table: tuple[float, float]) -> np.ndarray:
    """A resting hand's point, moved back from the table's edge when it hangs below the top (the fingers reach
    ahead of the pinch point)."""
    point = np.array(point, float)
    if point[2] < table[0]:
        point[1] = max(point[1], table[1] + EDGE_CLEARANCE)
    return point


def hand_path(a: np.ndarray, b: np.ndarray, n: int, table: tuple[float, float] | None, *, via=None) -> np.ndarray:
    """Minimum-jerk hand path from ``a`` to ``b``. When it would cross the table's edge from below the top (a hand
    coming up from beside the thigh to an item on the table, or going back down), it bends into one smooth arc that
    rises first on the low end, as a person lifts the hand before reaching over, instead of cutting through the edge.

    Explicit ``via`` describes a pre-cleared polyline corner in the same frame.
    Only its nearest 4 cm are rounded; endpoints remain exact. This opt-in form
    does not infer obstacle clearance or require passing exactly through via.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if via is not None:
        corner = np.asarray(via, float)
        if corner.shape != (3,) or not np.isfinite(corner).all():
            raise ValueError("hand path via must be a finite 3D point")
        incoming, outgoing = corner - a, b - corner
        first, second = np.linalg.norm(incoming), np.linalg.norm(outgoing)
        if min(first, second) < 1e-9:
            return min_jerk(a, b, n)
        radius = min(0.04, first / 2, second / 2)
        entry = corner - radius * incoming / first
        leave = corner + radius * outgoing / second
        u = np.linspace(0.0, 1.0, 17)[:, None]
        bend = (1 - u) ** 2 * entry + 2 * u * (1 - u) * corner + u**2 * leave
        points = np.vstack((a, bend, b))
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        progress = min_jerk(np.array([0.0]), np.array([arc[-1]]), n)[:, 0]
        return np.column_stack([np.interp(progress, arc, points[:, axis]) for axis in range(3)])
    if table is not None:
        top, edge = table
        low, high = (a, b) if a[2] < b[2] else (b, a)
        if low[2] < top + EDGE_CLEARANCE and low[1] > edge - 0.02 and high[1] < edge:
            control = np.array([low[0], low[1], top + 2 * EDGE_CLEARANCE])
            s = np.linspace(0.0, 1.0, max(n, 2))
            s = 10 * s**3 - 15 * s**4 + 6 * s**5
            if low is b:
                s = s[::-1]
            path = (1 - s)[:, None] ** 2 * low + 2 * (s * (1 - s))[:, None] * control + s[:, None] ** 2 * high
            return path
    return min_jerk(a, b, n)


def reach_duration(distance: float) -> float:
    """Seconds for a reach of this length: ~0.5 s for short moves, ~1.2 s across the table."""
    return float(np.clip(0.45 + 1.1 * distance, 0.5, 1.6))


def layout_path(task: str, eval_seed: int, layout: int) -> Path:
    return RD_ASSETS / "Eval_Layout" / "RoboDojo" / "arx_x5" / str(eval_seed) / f"{task}_{layout}.json"


def _records(layout: dict):
    for kind in ("Rigid", "Geometry", "Articulation"):
        for category, entries in (layout.get(kind) or {}).items():
            for entry in entries:
                yield kind, category, entry


def _extents(kind: str, category: str, entry: dict) -> np.ndarray:
    folder = RD_ASSETS / "Object" / "RoboDojo" / kind / category / f"{int(entry['category_idx']):05d}"
    meta = json.loads((folder / "metadata.json").read_text())
    geometry = meta["geometry"] if isinstance(meta["geometry"], dict) else json.loads(meta["geometry"])
    corners = np.asarray(geometry["aligned_bbox"]["vertices"])
    return corners.max(axis=0) - corners.min(axis=0)


def _corners(kind: str, category: str, entry: dict) -> np.ndarray:
    folder = RD_ASSETS / "Object" / "RoboDojo" / kind / category / f"{int(entry['category_idx']):05d}"
    meta = json.loads((folder / "metadata.json").read_text())
    geometry = meta["geometry"] if isinstance(meta["geometry"], dict) else json.loads(meta["geometry"])
    return np.asarray(geometry.get("hull_points") or geometry["aligned_bbox"]["vertices"], dtype=float)


WALL = 0.008


def keep_out_boxes(task: str, eval_seed: int, layout: int) -> list:
    """What the human's hands and forearms must not pass through (human_retarget.Box): the table top, every basket's
    floor and walls, and for cutting the board and the vegetable on it. Items to be picked are not in it."""
    from cooke.human.human_retarget import Box

    layout_json = json.loads(layout_path(task, eval_seed, layout).read_text())
    table = layout_json["Table"]
    out = [Box(np.asarray(table["default_pos"], float), np.eye(3), np.asarray(table["scale"], float) / 2)]
    for kind, category, entry in _records(layout_json):
        R = Rotation.from_quat(np.roll(entry["default_ori"], -1)).as_matrix()
        c = np.asarray(entry["default_pos"], float)
        if "basket" in category:
            ex, ey, ez = _extents(kind, category, entry) / 2
            for centre, half in (
                ((0, 0, -ez + WALL / 2), (ex, ey, WALL / 2)),
                ((ex - WALL / 2, 0, 0), (WALL / 2, ey, ez)),
                ((-ex + WALL / 2, 0, 0), (WALL / 2, ey, ez)),
                ((0, ey - WALL / 2, 0), (ex, WALL / 2, ez)),
                ((0, -ey + WALL / 2, 0), (ex, WALL / 2, ez)),
            ):
                out.append(Box(c + R @ np.asarray(centre, float), R, np.asarray(half, float)))
        elif entry["label"] == "board":
            out.append(Box(c, R, _extents(kind, category, entry) / 2))
    from cooke.human.scripted_tasks import SCRIPTED_TASKS, sliced_folder, support_top, table_top

    spec = SCRIPTED_TASKS.get(task, {})
    if "sliceable" in spec:
        sliced = json.loads((sliced_folder(task) / "meta.json").read_text())
        board = next(e for _, _, e in _records(layout_json) if e["label"] == spec["sliceable"]["on"])
        length, width, height = sliced["extents"]
        x, y = np.asarray(board["default_pos"][:2], float) + spec["sliceable"].get("offset", (0.0, 0.0))
        z = table_top(task) + support_top(task, spec["sliceable"]["on"]) + height / 2
        out.append(Box(np.array([x, y, z]), np.eye(3), np.array([length, width, height]) / 2))
    return out


def basket_slots(box: dict, box_extent: np.ndarray, side: str = "any") -> list[np.ndarray]:
    """Drop spots (world xy) over a container's floor: a 3 x 2 grid of fractions of its extent, about 9 cm apart in
    a RoboDojo basket so an item never lands on the previous one; ``side`` "near"/"far" keeps the half toward/away
    from the human (+y/-y)."""
    yaw = Rotation.from_quat(np.roll(box["default_ori"], -1)).as_euler("xyz")[2]
    centre = np.asarray(box["default_pos"][:2], float)
    spots = [
        centre + Rotation.from_euler("z", yaw).apply([u * box_extent[0], v * box_extent[1], 0.0])[:2]
        for u in (-0.3, 0.0, 0.3)
        for v in (-0.22, 0.22)
    ]
    if side == "any":
        return spots
    by_y = sorted(spots, key=lambda xy: -xy[1])
    return by_y[:3] if side == "near" else by_y[3:]


def plan_pick_place(
    task: str,
    eval_seed: int,
    layout: int,
    items: list[str],
    container: str,
    start_point: np.ndarray,
    dt: float = 0.004,
    seed: int = 0,
    human_xy=(0.0, 0.70),
    facing=(0.0, -1.0),
    mobile: bool = True,
    style: str = "walk",
    hands: str = "left",
    start_point_right: np.ndarray | None = None,
    slots: str = "any",
    receive: dict | None = None,
    give: dict | None = None,
    slot_index: int = 0,
    drop_at: np.ndarray | None = None,
    grasp_from: np.ndarray | None = None,
) -> dict:
    """Gripper path that moves ``items`` (layout labels, in order) into ``container``; see module doc.

    ``slot_index``: the drop spot of the first item (in the nearest-first order); a skill segment for an agent-driven
    human (build_human_skills.py) is one item into a chosen spot. ``drops`` in the result gives each item's drop point.
    ``drop_at``: let go of the (single) item there instead of in the container (a dropped item: the seeded "drop"
    event); ``grasp_from``: take it from there instead of its layout pose (picking a dropped item up again).

    ``slots`` "near" keeps the drops in the container's half toward the human (+y), leaving the other to a robot.
    Handovers with the robot (robot_planner): ``receive`` {label: (point, t_ready)} takes that item from the robot's
    gripper at ``point`` once it is there (the hand closes at t_ready at the earliest, then holds still
    HANDOVER_PAUSE for the gripper to open); ``give`` {label: (point, t_release)} carries it to ``point`` instead of
    the container and lets go at t_release (once the gripper has closed on it). ``times`` in the result gives each
    item's attach, release and arrival (s) for the robot's side of the handover.

    ``style``: "walk" (with ``mobile``) steps to stand at each item and at the container (``base`` per waypoint, as in
    plan_microwave); "turn" stays at ``human_xy`` and turns the pelvis toward each target (TURN_SHARE of the way, at
    most TURN_MAX_DEG; the feet pivot), the trunk and arm doing the rest. ``hands``: "left", or "random" (each item's
    hand drawn per layout; switching, the free hand goes back to rest first, ``start_point_right`` being the right
    hand's rest). Each item is taken with plan_microwave's side grip (hand upright, thumb on the inner side, fingers on
    the outer, wrist->pinch ITEM_PICK_TILT_DEG down), mirrored for the right hand, held the same way from the approach
    to the drop (``opp``/``reach``/``signed`` per waypoint, NaN on the way back to rest).
    """
    yaw = float(np.arctan2(facing[1], facing[0]))
    base_now = np.array([human_xy[0], human_xy[1], yaw])
    rest_points = {"l": np.asarray(start_point, float)}
    rest_points["r"] = np.asarray(start_point_right if start_point_right is not None else start_point, float)
    table = table_edge(task, eval_seed, layout)
    rest_points = {side: _off_table(point, table) for side, point in rest_points.items()}
    hand_rng = np.random.default_rng(seed + 7 + 1000 * layout)

    def rest_at(side, base):
        """A hand's rest point carried along with the pelvis (the rest points are for it facing ``facing``), kept on
        the human's side of the table's edge: turned toward the table, a hand hanging at thigh height in front of the
        body was inside it."""
        Rz = Rotation.from_euler("z", base[2] - yaw).as_matrix()
        offset = rest_points[side] - np.array([human_xy[0], human_xy[1], 0.0])
        point = np.array([base[0], base[1], 0.0]) + Rz @ offset
        if point[2] < table[0]:
            point[1] = max(point[1], table[1] + EDGE_CLEARANCE)
        return point

    rng = np.random.default_rng(seed + 1000 * layout)
    records = {
        entry["label"]: (kind, category, entry)
        for kind, category, entry in _records(json.loads(layout_path(task, eval_seed, layout).read_text()))
    }

    def draw_hand(label):
        """Random, but as a person would: the hand on the item's side, a coin toss only for one in front (GR1's
        shoulder cannot bring an arm across the body's midline, so a far cross-body reach also fell short)."""
        if hands != "random":
            return "l"
        across = Rotation.from_euler("z", yaw).inv().apply(np.asarray(records[label][2]["default_pos"], float))[1]
        across -= Rotation.from_euler("z", yaw).inv().apply([human_xy[0], human_xy[1], 0.0])[1]
        return "l" if hand_rng.random() < 1.0 / (1.0 + np.exp(-across / HAND_CHOICE_SCALE)) else "r"

    item_sides = [draw_hand(label) for label in items]
    side_now = item_sides[0] if item_sides else "l"
    sides = []

    kind, category, box = records[container]
    box_extent = _extents(kind, category, box)
    box_floor = box["default_pos"][2] - box_extent[2] / 2 + 0.01
    approach = np.array([0.0, 0.0, -1.0])

    points, closings, widths, events, bases, opps, reaches, signs = [], [], [], [], [], [], [], []
    shapes = dict(shape=[], shape_width=[], shape_closure=[], shape_axes=[])
    current, closing = rest_points[side_now].copy(), np.array([1.0, 0.0, 0.0])
    frame = None
    cup = None

    def hand_rows(n):
        sides.extend([side_now] * n)
        opps.extend([frame[0] if frame else np.full(3, np.nan)] * n)
        reaches.extend([frame[1] if frame else np.full(3, np.nan)] * n)
        signs.extend([frame is not None] * n)
        if cup is None:
            shapes["shape"].extend([""] * n)
            shapes["shape_width"].extend([0.0] * n)
            shapes["shape_closure"].extend([0.0] * n)
            shapes["shape_axes"].extend([np.full((2, 3), np.nan)] * n)
            return
        s = np.linspace(0.0, 1.0, n) if n > 1 else np.ones(1)
        palm0, palm1 = cup["palm"]
        shapes["shape"].extend(["cup"] * n)
        shapes["shape_width"].extend([cup["width"]] * n)
        shapes["shape_closure"].extend(list(cup["closure"][0] + (cup["closure"][1] - cup["closure"][0]) * s))
        for k in s:
            palm = _unit(palm0 * np.cos(k * np.pi / 2) + palm1 * np.sin(k * np.pi / 2)) if palm1 is not None else palm0
            shapes["shape_axes"].append(np.array([cup["fingers"], palm]))
        cup["closure"] = (cup["closure"][1], cup["closure"][1])
        if palm1 is not None:
            cup["palm"] = (palm1, None)

    def move(target, seconds=None, width=None, walk_to=None):
        nonlocal current, base_now
        seconds = seconds or reach_duration(np.linalg.norm(target - current))
        walk = None
        travel = np.linalg.norm(walk_to[:2] - base_now[:2]) if walk_to is not None else 0.0
        turn = abs(walk_to[2] - base_now[2]) if walk_to is not None else 0.0
        if walk_to is not None and (travel > 0.02 or turn > 0.05):
            seconds = max(seconds, WALK_TIME + travel / WALK_SPEED + turn / TURN_SPEED)
            walk = min_jerk(base_now, walk_to, max(int(round(seconds / dt)), 2))
        steps = int(round(seconds / dt))
        points.extend(hand_path(current, target, steps, table))
        closings.extend([closing] * max(steps, 2))
        widths.extend([OPEN if width is None else width] * max(steps, 2))
        bases.extend(list(walk) if walk is not None else [base_now] * max(steps, 2))
        hand_rows(max(steps, 2))
        if walk is not None:
            base_now = np.asarray(walk[-1], float)
        current = np.asarray(target, dtype=float)

    def now():
        return len(points) * dt

    def fingers(start, end, seconds):
        steps = int(round(seconds / dt))
        points.extend([current] * steps)
        closings.extend([closing] * steps)
        widths.extend(np.linspace(start, end, steps))
        bases.extend([base_now] * steps)
        hand_rows(steps)

    def stance(point):
        if style == "turn":
            out = np.asarray(point[:2], float) - np.asarray(human_xy, float)
            sign = 1.0 if side_now == "l" else -1.0
            toward = np.arctan2(out[1], out[0]) - np.arctan2(sign * SHOULDER_OFFSET, max(np.linalg.norm(out), 0.2))
            turn = (toward - yaw + np.pi) % (2 * np.pi) - np.pi
            turn = float(np.clip(TURN_SHARE * turn, -np.radians(TURN_MAX_DEG), np.radians(TURN_MAX_DEG)))
            base = np.array([human_xy[0], human_xy[1], yaw + turn])
            left = np.array([-np.sin(base[2]), np.cos(base[2])])
            shoulder = base[:2] + (1.0 if side_now == "l" else -1.0) * left * SHOULDER_OFFSET
            out = np.asarray(point[:2], float) - shoulder
            excess = np.linalg.norm(out) - TURN_REACH
            if excess > 0:
                base[:2] += _unit([*out, 0.0])[:2] * min(excess, STEP_MAX)
                base[1] = np.clip(base[1], *STANCE_Y)
            base[1] = max(base[1], table[1] + TABLE_GAP + SIDE_ON_GAP * abs(np.sin(turn)))
            return base
        return _stance(point, yaw, side_now) if mobile else base_now.copy()

    slot_side = slots
    slots = basket_slots(box, box_extent, slot_side)
    slots.sort(key=lambda xy: np.linalg.norm(np.asarray(xy) - np.asarray(human_xy)))
    halves = [slots[: (len(slots) + 1) // 2], slots[(len(slots) + 1) // 2 :]]
    for half in halves:
        rng.shuffle(half)
    slots = [*halves[0], *halves[1]]
    rim = box["default_pos"][2] + box_extent[2] / 2
    fill = [0.0] * len(slots)
    times, n_dropped, drops = {}, slot_index, {}
    for k, label in enumerate(items):
        kind, category, entry = records[label]
        R_obj = Rotation.from_quat(np.roll(entry["default_ori"], -1)).as_matrix()
        corners = _corners(kind, category, entry) @ R_obj.T
        extent = corners.max(axis=0) - corners.min(axis=0)
        grasp = np.asarray(entry["default_pos"], dtype=float)
        if grasp_from is not None:
            grasp = np.asarray(grasp_from, dtype=float)
        if receive and label in receive:
            grasp = np.asarray(receive[label][0], dtype=float)
        if item_sides[k] != side_now:
            frame = None
            move(rest_at(side_now, base_now))
            side_now = item_sides[k]
            current = rest_at(side_now, base_now)
        at_item = stance(grasp)
        side_sign = 1.0 if side_now == "l" else -1.0
        face = np.array([np.cos(at_item[2]), np.sin(at_item[2])])
        left = np.array([-np.sin(at_item[2]), np.cos(at_item[2])])
        shoulder = at_item[:2] + side_sign * left * SHOULDER_OFFSET
        heading = _narrow_side(_unit([*(_unit(grasp[:2] - shoulder) + face), 0.0]), corners, GRIP_TURN_DEG)
        closing = _unit(side_sign * np.cross([0.0, 0.0, 1.0], heading))
        frame = (closing, _tilted(heading, ITEM_PICK_TILT_DEG))
        along = corners @ closing
        width = float(along.max() - along.min())
        hold_position = max(width / 2 - 0.005, -0.01)

        taking = receive is not None and label in receive
        item_width = float(max(extent[0], extent[1]))
        if taking:
            toward = _unit([*(grasp[:2] - at_item[:2]), 0.0])
            cup = dict(
                width=item_width, closure=(0.0, 0.0), fingers=toward, palm=(_palm_up(toward, at_item, side_now), None)
            )
            frame = None
            move(grasp - toward * 0.08 - [0.0, 0.0, 0.07], walk_to=at_item)
            if receive[label][1] - 0.9 > now():
                fingers(OPEN, OPEN, receive[label][1] - 0.9 - now())
            move(grasp - [0.0, 0.0, 0.03], 0.5)
            move(grasp, 0.4)
            attach = len(points) - 1
            times[label] = dict(attach=attach * dt)
            fingers(OPEN, OPEN, HANDOVER_PAUSE + RECEIVE_CLEAR)
            cup["closure"] = (0.0, CUP_CARRY)
            fingers(OPEN, OPEN, 0.4)
            move(grasp - toward * 0.10 + [0.0, 0.0, 0.02], 0.6)
        else:
            pregrasp = grasp - heading * 0.07 + np.array([0.0, 0.0, 0.05])
            move(pregrasp, walk_to=at_item)
            move(grasp, 0.55)
            fingers(OPEN, hold_position, 0.30)
            attach = len(points) - 1
            times[label] = dict(attach=attach * dt)
            move(grasp + [0.0, 0.0, 0.12], 0.5, hold_position)
        if give is not None and label in give:
            point, t_release = give[label]
            point = np.asarray(point, dtype=float)
            at_point = stance(point)
            toward = _unit([*(point[:2] - at_point[:2]), 0.0])
            cup = dict(
                width=item_width, closure=(1.0, 1.0), fingers=toward, palm=(_palm_up(toward, at_point, side_now), None)
            )
            frame = None
            move(
                point - toward * 0.08 - [0.0, 0.0, 0.03],
                max(1.2, reach_duration(np.linalg.norm(point - current))),
                hold_position,
                walk_to=at_point,
            )
            move(point, 0.5, hold_position)
            cup["closure"] = (1.0, 0.0)
            fingers(hold_position, hold_position, 0.4)
            times[label]["arrive"] = now()
            if t_release is None:
                t_release = now() + 2.0
            fingers(hold_position, hold_position, max(t_release - now(), 0.2))
            release = len(points)
            times[label]["release"] = release * dt
            fingers(OPEN, OPEN, 0.2)
            cup["palm"] = (_palm_up(toward, at_point, side_now), _medial(toward, at_point, side_now))
            move(point - toward * 0.10 - [0.0, 0.0, 0.08], 0.7)
            cup = None
            events.append((attach, release, label))
            continue
        spot = n_dropped % len(slots)
        drop = np.array([*slots[spot], box_floor + fill[spot] + extent[2] / 2 + 0.015])
        if drop_at is not None:
            drop = np.asarray(drop_at, dtype=float)
        fill[spot] += extent[2]
        if np.linalg.norm(drop[:2] - np.asarray(human_xy)) > DROP_REACH:
            drop[2] = max(drop[2], rim + extent[2] / 2 + 0.02)
        drops[label] = drop.tolist()
        n_dropped += 1
        if cup is not None:
            at_drop = stance(drop)
            cup["fingers"] = _unit([*(drop[:2] - at_drop[:2]), 0.0])
            move(drop + [0.0, 0.0, 0.10], None, hold_position, walk_to=at_drop)
            move(drop + [0.0, 0.0, 0.03], 0.45, hold_position)
            cup["palm"] = (_palm_up(cup["fingers"], at_drop, side_now), _medial(cup["fingers"], at_drop, side_now))
            cup["closure"] = (CUP_CARRY, 0.0)
            fingers(hold_position, hold_position, CUP_TIP_SECONDS)
            release = len(points)
            times[label]["release"] = release * dt
            fingers(OPEN, OPEN, 0.15)
            move(drop + [0.0, 0.0, 0.12], 0.45)
            cup = None
            events.append((attach, release, label))
            continue
        move(drop + [0.0, 0.0, 0.12], None, hold_position, walk_to=stance(drop))
        move(drop, 0.55, hold_position)
        release = len(points)
        fingers(hold_position, OPEN, 0.25)
        times[label]["release"] = release * dt
        move(drop + [0.0, 0.0, 0.12], 0.45)
        events.append((attach, release, label))
    frame = None
    move(rest_points[side_now], walk_to=np.array([human_xy[0], human_xy[1], yaw]))

    points = np.asarray(points)
    rotations = np.zeros((len(points), 3, 3))
    for i, y in enumerate(closings):
        z = approach
        x = np.cross(y, z)
        rotations[i] = np.column_stack([x / np.linalg.norm(x), y, z])
    return dict(
        points=points,
        rotations=rotations,
        width=np.asarray(widths),
        events=events,
        source="scripted",
        drops=drops,
        base=np.asarray(bases, float),
        side=np.asarray(sides),
        times=times,
        opp=np.asarray(opps, float),
        reach=np.asarray(reaches, float),
        signed=np.asarray(signs, bool),
        shape=np.asarray(shapes["shape"]),
        shape_width=np.asarray(shapes["shape_width"], float),
        shape_closure=np.asarray(shapes["shape_closure"], float),
        shape_axes=np.asarray(shapes["shape_axes"], float),
    )


FINGER_GAP_OPEN = 0.10


def _stance(point, yaw: float, side: str = "l") -> np.ndarray:
    """Pelvis (x, y, yaw) for working at ``point``: that hand's shoulder STANCE_REACH behind it, clear of the table."""
    forward, left = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    xy = np.asarray(point[:2], float) - forward * STANCE_REACH - (1.0 if side == "l" else -1.0) * left * SHOULDER_OFFSET
    xy[1] = np.clip(xy[1], *STANCE_Y)
    return np.array([xy[0], xy[1], yaw])


def _narrow_side(heading: np.ndarray, corners: np.ndarray, max_turn_deg: float) -> np.ndarray:
    """Turn a side grip's heading (up to ``max_turn_deg``) so the fingers close across the object's narrow side.

    The grip spans the object across the heading; a can lying on its side is 8 cm long, more than the hand opens.
    Each degree of turn costs 0.5 mm of width, so a round item keeps the natural heading.
    """
    best = None
    for turn in np.radians(np.arange(-max_turn_deg, max_turn_deg + 1e-9, 5.0)):
        h = Rotation.from_euler("z", turn).apply(heading)
        across = _unit(np.cross([0.0, 0.0, 1.0], h))
        along = corners @ across
        cost = float(along.max() - along.min()) + 0.0005 * abs(np.degrees(turn))
        if best is None or cost < best[0]:
            best = (cost, h)
    return best[1]


def _medial(fingers: np.ndarray, base: np.ndarray, side: str) -> np.ndarray:
    """Horizontal, across ``fingers``, toward the body's midline from that hand: where a palm-up hand's palm faces once
    it turns thumb up (pronation)."""
    left = np.array([-np.sin(base[2]), np.cos(base[2]), 0.0])
    medial = _unit(np.cross(fingers, [0.0, 0.0, 1.0]))
    return medial if (medial @ left < 0) == (side == "l") else -medial


def _palm_up(fingers: np.ndarray, base: np.ndarray, side: str) -> np.ndarray:
    """An offering palm: up, tilted PALM_UP_TILT_DEG toward the body's midline, as a forearm turned nearly fully
    supinated holds it (more tilt raised the palm's outer edge into the gripper's finger)."""
    t = np.radians(PALM_UP_TILT_DEG)
    return _unit(np.cos(t) * np.array([0.0, 0.0, 1.0]) + np.sin(t) * _medial(fingers, base, side))


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / max(np.linalg.norm(v), 1e-9)


SHOULDER_OFFSET = 0.19
STANCE_REACH = 0.48
STANCE_Y = (0.68, 1.0)
WALK_TIME, WALK_SPEED = 0.6, 0.5
TURN_SPEED = 1.2
HANDOVER_PAUSE = 0.6
RECEIVE_CLEAR = (
    0.8
)
PALM_UP_TILT_DEG = 10.0
CUP_CARRY = 0.6
CUP_TIP_SECONDS = 0.5
TURN_SHARE, TURN_MAX_DEG = 0.9, 60.0
HAND_CHOICE_SCALE = 0.06
TURN_REACH, STEP_MAX = 0.36, 0.40
DROP_REACH = 0.55
TABLE_GAP, SIDE_ON_GAP = 0.18, 0.04
GRIP_TURN_DEG = 60.0
ITEM_PICK_TILT_DEG = 35.0
ITEM_INSERT_TILT_DEG = 10.0


def _tilted(out: np.ndarray, degrees: float) -> np.ndarray:
    """Horizontal ``out`` tilted ``degrees`` downward."""
    t = np.radians(degrees)
    return _unit(np.cos(t) * _unit(out) + np.sin(t) * np.array([0.0, 0.0, -1.0]))


def plan_microwave(
    task: str,
    eval_seed: int,
    layout: int,
    items: list[str],
    fixture_label: str,
    start_point: np.ndarray,
    dt: float = 0.004,
    open_deg: float = 88.0,
    knob_turn_deg: float = 75.0,
    knob_grip_deg: float = -90.0,
    side: str = "l",
    human_xy=(0.0, 0.70),
    mobile: bool = True,
) -> dict:
    """Open the door by its handle, put ``items`` on the turntable, push the door shut, turn the knob; back to rest.

    With ``mobile`` the human walks: for each action it stands where its left shoulder is STANCE_REACH behind the
    hand target (``base``: pelvis x, y, yaw per waypoint; human_retarget.gait animates the steps), steps back while it
    pulls the door open and forward while it pushes it shut, instead of reaching everything from one spot.

    Per waypoint, besides the gripper-style fields of plan_pick_place: the hand frame the IK should take
    (``opp`` thumb->fingers axis and ``reach`` wrist->pinch direction, NaN where the natural top pinch applies), the
    finger pad gap ``grip`` (NaN: open, or the hold's squeeze for carried items), ``signed`` (the ``opp`` sign is
    meant: thumb near, fingers far; otherwise either sign will do, as round a bar) and ``drives`` (joint angle per
    waypoint while the hand moves a joint, NaN otherwise) for the fixture's door and knob.
    """
    records = {
        entry["label"]: (kind, category, entry)
        for kind, category, entry in _records(json.loads(layout_path(task, eval_seed, layout).read_text()))
    }
    _, fixture_category, fixture = records[fixture_label]
    table = table_edge(task, eval_seed, layout)
    start_point = _off_table(np.asarray(start_point, float), table)
    meta = json.loads(
        (RD_ASSETS / "Object" / "RoboDojo" / "Articulation" / fixture_category / "00000" / "metadata.json").read_text()
    )
    T_fix = np.eye(4)
    T_fix[:3, :3] = Rotation.from_quat(np.roll(fixture["default_ori"], -1)).as_matrix()
    T_fix[:3, 3] = fixture["default_pos"]
    R_fix = T_fix[:3, :3]
    world = lambda p: R_fix @ np.asarray(p, float) + T_fix[:3, 3]  # noqa: E731
    door_joint, knob_joint = meta["interaction"]["joints"]["door"], meta["interaction"]["joints"]["knob"]
    hinge = meta["joints"][door_joint]
    knob = meta["joints"][knob_joint]
    into = R_fix @ np.array([0.0, 1.0, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    lateral = _unit(np.cross(up, into))

    def door_rot(angle: float) -> np.ndarray:
        """World rotation of the door link for a door joint angle (about the hinge axis)."""
        return R_fix @ Rotation.from_rotvec(np.asarray(hinge["axis"]) * angle).as_matrix() @ R_fix.T

    def on_door(p_obj, angle: float) -> np.ndarray:
        anchor = world(hinge["anchor"])
        return anchor + door_rot(angle) @ (world(p_obj) - anchor)

    handle = meta["interaction"]["points"]["handle"]
    handle_half = meta["interaction"]["boxes"]["handle"]["half"]
    bar = 2 * min(handle_half[:2])
    cavity = meta["interaction"]["boxes"]["cavity"]
    cavity_center, cavity_half = world(cavity["center"]), np.asarray(cavity["half"])
    floor = cavity_center[2] - cavity_half[2]
    knob_center = world(knob["anchor"]) - into * 0.012
    knob_axis = R_fix @ np.asarray(knob["axis"])

    joints = [door_joint, knob_joint]
    nan3 = np.full(3, np.nan)
    rows = dict(points=[], closings=[], widths=[], opp=[], reach=[], grip=[], drive=[], signed=[], base=[])
    events = []
    yaw = -np.pi / 2
    forward, left = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    state = dict(
        current=np.asarray(start_point, float),
        closing=np.array([1.0, 0.0, 0.0]),
        base=np.array([human_xy[0], human_xy[1], yaw]),
    )

    def shoulder(base=None):
        base = state["base"] if base is None else base
        return base[:2] + left * SHOULDER_OFFSET

    def stance(point):
        """Where the human stands to work at ``point``: left shoulder STANCE_REACH behind it, clear of the table."""
        return _stance(point, yaw) if mobile else state["base"].copy()

    def emit(points, opp=None, reach=None, grip=np.nan, width=OPEN, drive=None, signed=False, base=None):
        n = len(points)
        if base is None:
            rows["base"].extend([state["base"]] * n)
        else:
            rows["base"].extend(list(np.asarray(base, float)))
            state["base"] = np.asarray(base[-1], float)
        rows["points"].extend(points)
        rows["closings"].extend([state["closing"]] * n)
        rows["widths"].extend(np.broadcast_to(width, n).tolist() if np.ndim(width) else [width] * n)
        for key, value in (("opp", opp), ("reach", reach)):
            if value is None:
                rows[key].extend([nan3] * n)
            else:
                value = np.asarray(value, float)
                rows[key].extend(list(value) if value.ndim == 2 else [value] * n)
        rows["grip"].extend(np.broadcast_to(grip, n).tolist() if np.ndim(grip) else [grip] * n)
        rows["signed"].extend([signed] * n)
        row = np.full(len(joints), np.nan)
        for k in range(n):
            r = row.copy()
            if drive is not None:
                joint, angles = drive
                r[joints.index(joint)] = angles[k]
            rows["drive"].append(r)
        state["current"] = np.asarray(points[-1], float)

    def move(target, seconds=None, walk_to=None, **kwargs):
        """Hand to ``target``; with ``walk_to`` (a stance) the human walks there at the same time."""
        target = np.asarray(target, float)
        if seconds is None:
            distance = np.linalg.norm(target - state["current"])
            seconds = reach_duration(distance) + (0.5 * min(distance / 0.4, 1.0) if distance > 0.2 else 0.0)
        base = None
        if walk_to is not None:
            travel = np.linalg.norm(walk_to[:2] - state["base"][:2])
            if travel > 0.02:
                seconds = max(seconds, WALK_TIME + travel / WALK_SPEED)
                base = min_jerk(state["base"], walk_to, max(int(round(seconds / dt)), 2))
        steps = max(int(round(seconds / dt)), 2)
        emit(hand_path(state["current"], target, steps, table), base=base, **kwargs)

    def hold_still(seconds, **kwargs):
        emit([state["current"]] * max(int(round(seconds / dt)), 2), **kwargs)

    def bar_frame(point, base=None):
        """Grip on a vertical bar: the hand may rotate around the bar, so the forearm points from the shoulder to it.

        The hand comes in from above (the bar is at belly height), tilted 25 deg down: an oblique wrap a standing
        person uses instead of bowing to bring the forearm level.
        """
        reach = point[:2] - shoulder(base)
        reach = _unit([*reach, 0.0])
        return _unit(np.cross(up, reach)), _tilted(reach, 25.0)

    def ramp(start, end, seconds):
        return np.linspace(start, end, max(int(round(seconds / dt)), 2))

    at_handle = stance(world(handle))
    handle_opp, handle_reach = bar_frame(world(handle), at_handle)
    pregrasp = world(handle) - handle_reach * 0.09
    move(pregrasp, walk_to=at_handle, opp=handle_opp, reach=handle_reach)
    move(world(handle) - handle_reach * 0.012, 0.5, opp=handle_opp, reach=handle_reach)
    hold_still(0.3, opp=handle_opp, reach=handle_reach, grip=ramp(FINGER_GAP_OPEN, bar, 0.3))
    s = np.linspace(0.0, 1.0, max(int(round(1.6 / dt)), 2))
    s = 10 * s**3 - 15 * s**4 + 6 * s**5
    opening = -1.0 if hinge["lower"] is not None and hinge["lower"] < 0 else 1.0
    angles = np.radians(open_deg) * s * opening
    path = np.array([on_door(handle, a) - door_rot(a) @ into * 0.012 for a in angles])
    bases = np.array([at_handle + (stance(p) - at_handle) * 0.8 for p in path]) if mobile else None
    frames = [bar_frame(p, None if bases is None else b) for p, b in zip(path, bases if bases is not None else path)]
    emit(
        path,
        opp=np.array([f[0] for f in frames]),
        reach=np.array([f[1] for f in frames]),
        grip=bar,
        drive=(door_joint, angles),
        base=bases,
    )
    open_angle = angles[-1]
    R_open = door_rot(open_angle)
    end_opp, end_reach = frames[-1]
    hold_still(0.25, opp=end_opp, reach=end_reach, grip=ramp(bar, FINGER_GAP_OPEN, 0.25))
    move(state["current"] - R_open @ into * 0.08, 0.4, opp=end_opp, reach=end_reach)

    tray = world(meta["interaction"]["boxes"]["tray"]["center"])
    slots = [tray + lateral * dx - into * 0.01 for dx in (-0.036, 0.036)]
    for k, label in enumerate(items):
        kind, category, entry = records[label]
        R_obj = Rotation.from_quat(np.roll(entry["default_ori"], -1)).as_matrix()
        corners = _corners(kind, category, entry) @ R_obj.T
        grasp = np.asarray(entry["default_pos"], dtype=float)
        at_item = stance(grasp)
        heading = _unit(np.array([*(_unit(grasp[:2] - shoulder(at_item)) + _unit(into[:2])), 0.0]))
        thumb_to_fingers = _unit(np.cross(up, heading))
        state["closing"] = thumb_to_fingers
        along = corners @ thumb_to_fingers
        width = float(along.max() - along.min())
        squeeze = max(width / 2 - 0.005, -0.01)
        center_height = -corners[:, 2].min()
        grip = dict(opp=thumb_to_fingers, signed=True)
        pick_reach = _tilted(heading, ITEM_PICK_TILT_DEG)
        if k == 0:
            neutral = np.asarray(start_point, float) + np.array([*(at_item[:2] - np.asarray(human_xy, float)), 0.0])
            move(neutral, walk_to=at_item)
        move(grasp + up * 0.10, walk_to=at_item, reach=pick_reach, **grip)
        move(grasp, 0.55, reach=pick_reach, **grip)
        emit([grasp] * max(int(round(0.3 / dt)), 2), reach=pick_reach, width=ramp(OPEN, squeeze, 0.3), **grip)
        attach = len(rows["points"]) - 1
        move(grasp + up * 0.12, 0.5, reach=pick_reach, width=squeeze, **grip)
        slot = slots[k % len(slots)].copy()
        slot[2] = floor + center_height + 0.006
        entrance = slot - into * (cavity_half[1] + 0.12) + up * 0.015
        level = _tilted(heading, ITEM_INSERT_TILT_DEG)
        move(entrance, None, walk_to=stance(slot), reach=level, width=squeeze, **grip)
        move(slot + up * 0.015, 0.8, reach=level, width=squeeze, **grip)
        move(slot, 0.35, reach=level, width=squeeze, **grip)
        release = len(rows["points"])
        emit([slot] * max(int(round(0.25 / dt)), 2), reach=level, width=ramp(squeeze, OPEN, 0.25), **grip)
        move(entrance + up * 0.02, 0.7, reach=level, **grip)
        events.append((attach, release, label))

    door_box = meta["interaction"]["boxes"]["door"]
    push_point = np.array(
        [
            handle[0] + 0.45 * (hinge["anchor"][0] - handle[0]),
            door_box["center"][1] - door_box["half"][1] - 0.05,
            handle[2],
        ]
    )
    start = on_door(push_point, open_angle)
    at_door = stance(start)
    push_opp, push_reach = bar_frame(start, at_door)
    move(start - R_open @ into * 0.06, walk_to=at_door, opp=push_opp, reach=push_reach)
    move(start, 0.35, opp=push_opp, reach=push_reach)
    s = np.linspace(0.0, 1.0, max(int(round(1.3 / dt)), 2))
    s = 10 * s**3 - 15 * s**4 + 6 * s**5
    angles = open_angle * (1.0 - s)
    path = np.array([on_door(push_point, a) for a in angles])
    bases = np.array([at_door + (stance(p) - at_door) * 0.8 for p in path]) if mobile else None
    frames = [bar_frame(p, None if bases is None else b) for p, b in zip(path, bases if bases is not None else path)]
    emit(
        path,
        opp=np.array([f[0] for f in frames]),
        reach=np.array([f[1] for f in frames]),
        drive=(door_joint, angles),
        base=bases,
    )
    move(state["current"] - into * 0.08, 0.4, opp=frames[-1][0], reach=frames[-1][1])

    knob_opp0 = Rotation.from_rotvec(knob_axis * np.radians(knob_grip_deg)).apply(up)
    knob_reach = _tilted(into, 35.0)
    move(knob_center - into * 0.08, walk_to=stance(knob_center), opp=knob_opp0, reach=knob_reach)
    move(knob_center, 0.45, opp=knob_opp0, reach=knob_reach)
    knob_size = 0.04
    hold_still(0.3, opp=knob_opp0, reach=knob_reach, grip=ramp(FINGER_GAP_OPEN, knob_size, 0.3))
    s = np.linspace(0.0, 1.0, max(int(round(1.0 / dt)), 2))
    s = 10 * s**3 - 15 * s**4 + 6 * s**5
    turn = np.radians(knob_turn_deg) * s
    emit(
        [knob_center] * len(turn),
        opp=np.array([Rotation.from_rotvec(knob_axis * t).apply(knob_opp0) for t in turn]),
        reach=knob_reach,
        grip=knob_size,
        drive=(knob_joint, turn),
    )
    knob_opp1 = Rotation.from_rotvec(knob_axis * turn[-1]).apply(knob_opp0)
    hold_still(0.25, opp=knob_opp1, reach=knob_reach, grip=ramp(knob_size, FINGER_GAP_OPEN, 0.25))
    move(knob_center - into * 0.08, 0.4, opp=knob_opp1, reach=knob_reach)
    move(np.asarray(start_point, float), walk_to=np.array([human_xy[0], human_xy[1], yaw]))

    points = np.asarray(rows["points"])
    rotations = np.zeros((len(points), 3, 3))
    for i, y in enumerate(rows["closings"]):
        z = np.array([0.0, 0.0, -1.0])
        x = np.cross(y, z)
        rotations[i] = np.column_stack([_unit(x), _unit(y), z])
    return dict(
        points=points,
        rotations=rotations,
        width=np.asarray(rows["widths"], float),
        events=events,
        source="scripted",
        side=np.full(len(points), side),
        opp=np.asarray(rows["opp"], float),
        reach=np.asarray(rows["reach"], float),
        grip=np.asarray(rows["grip"], float),
        signed=np.asarray(rows["signed"], bool),
        drive_joints=joints,
        drive_label=fixture_label,
        drives=np.asarray(rows["drive"], float),
        base=np.asarray(rows["base"], float),
    )


KNIFE_TILT_DEG = 20.0
CUT_STROKE_SECONDS = 1.4
SAW_AMPLITUDE = 0.02
SAW_CYCLES = 1.5
HOLD_BEHIND = 0.085
HOLD_FINGERS_DOWN_DEG = 0.0
CUT_BOTTOM = 0.004
REGRIP_SECONDS = 0.4
