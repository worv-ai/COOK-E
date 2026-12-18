"""RoboDojo task setups defined in this repo: objects converted from RoboCasa, generated eval layouts, a scripted human.

Environment-agnostic (no Isaac, no MuJoCo at import): the xr-robotics side builds assets, layouts and human clips from
these definitions, and the Isaac side registers the matching task classes.

Layouts are written in RoboDojo's own format to Assets/Eval_Layout/RoboDojo/arx_x5/<eval_seed>/<task>_<n>.json, next to
RoboDojo's, so its SeedManager replays them like any benchmark layout. The room, table, ground, background, camera
stand and basket records are copied from imitate_sorting_sequence layout 0.
"""

import copy
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

REPO_DIR = Path(__file__).resolve().parents[2]
RD_ASSETS = REPO_DIR / "third_party" / "RoboDojo" / "Assets"
TABLE_TOP = 0.765
COUNTER_TOP = 0.95
TURN_TOP = 1.03
TEMPLATE = ("imitate_sorting_sequence", 0, 0)

SCRIPTED_TASKS = {
    "objaverse_pick_place": dict(
        description="The human moves five RoboCasa Objaverse food items (the lemon was dropped: PhysX tips it 31 deg on landing, past RoboDojo stability limit) from the far side of the table into basket1.",
        objects=("yogurt/yogurt_1", "tomato/tomato_0", "egg/egg_1", "peach/peach_0", "can/can_2"),
        item_prefix="item",
        container="basket1",
        region=dict(x=(-0.22, 0.12), y=(0.08, 0.24)),
        container_xy=(0.30, 0.15),
        min_spacing=0.09,
        layouts=10,
        step_lim=800,
        table_top=COUNTER_TOP,
    ),
    "objaverse_pick_place_turn": dict(
        description="objaverse_pick_place (same layouts) with a human that stays where it stands and turns its body "
        "to reach, taking each item with its left or right hand at random.",
        objects=("yogurt/yogurt_1", "tomato/tomato_0", "egg/egg_1", "peach/peach_0", "can/can_2"),
        item_prefix="item",
        container="basket1",
        region=dict(x=(-0.22, 0.12), y=(0.08, 0.24)),
        container_xy=(0.30, 0.15),
        min_spacing=0.09,
        layouts=10,
        step_lim=800,
        table_top=TURN_TOP,
        style="turn",
        hands="random",
        human_slots="near",
    ),
    "collab_pick_place": dict(
        description="The human and the Panda clear the table together into one basket in the middle: three items on "
        "the human's side for the human, two in front of the Panda for the Panda, at the same time, each dropping "
        "into its own half of the basket.",
        objects=("yogurt/yogurt_1", "can/can_2", "peach/peach_0"),
        item_prefix="item",
        region=dict(x=(-0.12, 0.22), y=(0.33, 0.42)),
        robot_objects=("tomato/tomato_0", "egg/egg_1"),
        robot_region=dict(x=(-0.22, -0.08), y=(-0.05, 0.05)),
        container="basket1",
        container_xy=(0.08, 0.16),
        min_spacing=0.09,
        layouts=5,
        step_lim=900,
        table_top=COUNTER_TOP,
        human_slots="near",
    ),
    "collab_pick_place_x5": dict(
        description="collab_pick_place on RoboDojo's two ARX X5 arms: three items on the human's side, one robot item "
        "before each arm, the basket between the arms.",
        robot="x5",
        results_name="collab_pick_place",
        objects=("yogurt/yogurt_1", "can/can_2", "peach/peach_0"),
        item_prefix="item",
        region=dict(x=(-0.12, 0.22), y=(0.33, 0.42)),
        robot_objects=("tomato/tomato_0", "egg/egg_1"),
        robot_region=[dict(x=(-0.42, -0.26), y=(-0.12, 0.0)), dict(x=(0.26, 0.42), y=(-0.12, 0.0))],
        container="basket1",
        container_xy=(0.0, -0.08),
        container_yaw_deg=0.0,
        min_spacing=0.09,
        layouts=5,
        step_lim=900,
        table_top=COUNTER_TOP,
        human_slots="near",
        human_clip_from="collab_pick_place",
    ),
    "collab_pick_place_x5_mid": dict(
        description="collab_pick_place_x5 with the basket in the middle of the table, within reach of the human and "
        "of both X5 arms.",
        robot="x5",
        results_name="collab_pick_place_mid",
        objects=("yogurt/yogurt_1", "can/can_2", "peach/peach_0"),
        item_prefix="item",
        region=dict(x=(-0.12, 0.22), y=(0.33, 0.42)),
        robot_objects=("tomato/tomato_0", "egg/egg_1"),
        robot_region=[dict(x=(-0.42, -0.26), y=(-0.12, 0.0)), dict(x=(0.26, 0.42), y=(-0.12, 0.0))],
        container="basket1",
        container_xy=(0.0, 0.0),
        container_yaw_deg=0.0,
        min_spacing=0.09,
        layouts=5,
        step_lim=900,
        table_top=COUNTER_TOP,
        human_slots="near",
        human_clip_from="collab_pick_place",
    ),
    "handover_r2h": dict(
        description="The basket is beside the human; two items lie in front of the Panda, out of the human's reach. "
        "The human clears its own two, and the Panda hands it the other two at points between them.",
        objects=("yogurt/yogurt_1", "can/can_2"),
        item_prefix="item",
        region=dict(x=(-0.20, 0.0), y=(0.36, 0.44)),
        robot_objects=(
            "tomato/tomato_0",
            "peach/peach_0",
        ),
        robot_region=dict(x=(-0.15, 0.12), y=(-0.05, 0.05)),
        container="basket1",
        container_xy=(0.22, 0.36),
        handover="r2h",
        handover_points=((-0.12, 0.26, 0.18), (-0.02, 0.26, 0.18)),
        min_spacing=0.09,
        layouts=5,
        step_lim=1100,
        table_top=COUNTER_TOP,
    ),
    "handover_h2r": dict(
        description="The basket is in front of the Panda, out of the human's reach; the items lie by the human. The "
        "human hands them over one by one at points between them and the Panda puts them in the basket.",
        objects=("tomato/tomato_0", "peach/peach_0"),
        item_prefix="item",
        region=dict(x=(-0.15, 0.20), y=(0.34, 0.44)),
        container="basket1",
        container_xy=(0.0, -0.02),
        handover="h2r",
        handover_points=((-0.12, 0.26, 0.18), (-0.02, 0.26, 0.18)),
        min_spacing=0.09,
        layouts=5,
        step_lim=1100,
        table_top=COUNTER_TOP,
    ),
    "cut_vegetable": dict(
        description="The human takes a chef's knife and cuts rounds off a cucumber on a cutting board, holding the "
        "cucumber with its other hand. The cucumber is cut physically: slices joined by joints that the blade breaks.",
        placements=(
            dict(object="cutting_board/cutting_board_0", label="board", xy=(0.0, 0.37), mass=1.2, yaw_deg=90.0),
            dict(
                object="knife/knife_18",
                label="knife",
                xy=(-0.12, 0.405),
                mass=0.2,
                on="board",
                tip=(0.0, -1.0),
                scale=1.3,
            ),
        ),
        sliceable=dict(
            object="cucumber/cucumber_0", label="cucumber", on="board", cuts=4, thickness=0.012, offset=(0.03, -0.01)
        ),
        jitter=0.015,
        layouts=3,
        step_lim=1500,
        table_top=COUNTER_TOP,
        stand_y=0.72,
        scene_views=dict(board=dict(eye=(-0.32, 0.0, 0.26), target=(0.02, 0.37, 0.03), fov=45.0)),
    ),
}


def _identifiers(spec: dict) -> list[str]:
    ids = list(spec.get("objects", ())) + list(spec.get("robot_objects", ()))
    ids += [p["object"] for p in spec.get("placements", ())]
    return ids + ([spec["sliceable"]["object"]] if "sliceable" in spec else [])


_BASE_IDS = {identifier for spec in SCRIPTED_TASKS.values() for identifier in _identifiers(spec)}
_BASE_CATEGORIES = {identifier.split("/")[-2] for identifier in _BASE_IDS}


def swap_objects(swaps: dict[str, str]) -> None:
    """Replace objects in every task spec (RoboCasa id -> RoboCasa id): the same task with other items, tools or
    vegetables, for testing how the scripted human and Panda generalise. Set through ROBODOJO_SWAP
    ("tomato/tomato_0=lime/lime_1,cucumber/cucumber_0=carrot/carrot_2") for the builder and the Isaac run alike."""
    for spec in SCRIPTED_TASKS.values():
        for key in ("objects", "robot_objects"):
            if key in spec:
                spec[key] = tuple(swaps.get(identifier, identifier) for identifier in spec[key])
        if "placements" in spec:
            spec["placements"] = tuple({**p, "object": swaps.get(p["object"], p["object"])} for p in spec["placements"])
        if "sliceable" in spec:
            spec["sliceable"] = {
                **spec["sliceable"],
                "object": swaps.get(spec["sliceable"]["object"], spec["sliceable"]["object"]),
            }


if __import__("os").environ.get("ROBODOJO_SWAP"):
    swap_objects(dict(pair.split("=") for pair in __import__("os").environ["ROBODOJO_SWAP"].split(",") if pair))


def table_top(task: str) -> float:
    """World z of the table top for a task: a scripted task's own ``table_top``, else RoboDojo's."""
    return float(SCRIPTED_TASKS.get(task, {}).get("table_top", TABLE_TOP))


def table_raise(task: str) -> float:
    """How far a task's table (and everything RoboDojo places relative to it) sits above RoboDojo's."""
    return table_top(task) - TABLE_TOP


def category_of(identifier: str) -> str:
    """RoboDojo category of a converted RoboCasa object (objaverse_import.CATEGORY_PREFIX + its category; a swapped-in
    instance of a category the tasks already use, another knife say, by its instance name)."""
    category, instance = identifier.split("/")[-2:]
    if identifier not in _BASE_IDS and category in _BASE_CATEGORIES:
        return "ov_" + instance
    return "ov_" + category


def _template() -> dict:
    task, seed, layout = TEMPLATE
    path = RD_ASSETS / "Eval_Layout" / "RoboDojo" / "arx_x5" / str(seed) / f"{task}_{layout}.json"
    return json.loads(path.read_text())


def _resting(category: str) -> tuple[np.ndarray, float]:
    """Resting orientation (wxyz) and bbox-centre height above the table, from the converter's drop test."""
    meta = json.loads((RD_ASSETS / "Object" / "RoboDojo" / "Rigid" / category / "00000" / "metadata.json").read_text())
    up = meta["active"]["place"]["up"]
    return np.asarray(up["orientation"], dtype=float), float(up["rest_center_height"])


def sliced_folder(task: str) -> Path:
    """Where build_sliced puts a task's pre-cut vegetable (pieces.npz, meta.json, textures)."""
    spec = SCRIPTED_TASKS[task]["sliceable"]
    return RD_ASSETS / "Object" / "RoboDojo" / "Sliceable" / category_of(spec["object"]) / "00000"


def _rest(identifier: str) -> dict:
    path = RD_ASSETS / "Object" / "RoboDojo" / "Rigid" / category_of(identifier) / "00000" / "metadata.json"
    return json.loads(path.read_text())


def support_top(task: str, label: str) -> float:
    """Height above the table top of a placed flat support's upper face (a board resting as dropped)."""
    placement = next(p for p in SCRIPTED_TASKS[task]["placements"] if p["label"] == label)
    return 2.0 * float(_rest(placement["object"])["active"]["place"]["up"]["rest_center_height"])


def _placed_record(placement: dict, template: dict, top: float, xy) -> dict:
    """A RoboDojo Rigid record for a placed object, resting as dropped, its tip (if any) turned to ``tip``."""
    category = category_of(placement["object"])
    meta = _rest(placement["object"])
    up = meta["active"]["place"]["up"]
    rest = Rotation.from_quat(np.roll(up["orientation"], -1))
    yaw = np.radians(placement.get("yaw_deg", 0.0))
    if "tip" in placement and "tool" in meta:
        tip = rest.apply(meta["tool"]["tip"])
        yaw = np.arctan2(placement["tip"][1], placement["tip"][0]) - np.arctan2(tip[1], tip[0])
    x, y, z, w = (Rotation.from_euler("z", yaw) * rest).as_quat()
    record = copy.deepcopy(template)
    record.update(
        category=category,
        category_idx=0,
        label=placement["label"],
        xlim=[float(xy[0])] * 2,
        ylim=[float(xy[1])] * 2,
        qpos=[1, 0, 0, 0],
        rotate_deg=0,
        rotate_rand=False,
        default_pos=[float(xy[0]), float(xy[1]), top + float(up["rest_center_height"]) + 0.002],
        default_ori=[float(w), float(x), float(y), float(z)],
        scale=[1.0, 1.0, 1.0],
        physics={"mass": placement.get("mass", 0.15), "friction": 1.0, "type": "rigid"},
        visual={},
    )
    return record


def write_layouts(task: str, eval_seed: int = 0) -> list[Path]:
    """Generate the task's eval layouts (deterministic per eval seed and layout index)."""
    spec = SCRIPTED_TASKS[task]
    template = _template()
    folder = RD_ASSETS / "Eval_Layout" / "RoboDojo" / "arx_x5" / str(eval_seed)
    rigid_template = next(iter(template["Rigid"].values()))[0]
    top, dz = table_top(task), table_raise(task)
    template["Table"]["default_pos"][2] += dz
    geometry = {}
    if "container_xy" in spec:
        geometry["basket"] = [
            copy.deepcopy(e) for e in template["Geometry"]["basket"] if e["label"] == spec["container"]
        ]
        for basket in geometry["basket"]:
            basket["default_pos"][:2] = list(spec["container_xy"])
            basket["xlim"] = [spec["container_xy"][0]] * 2
            basket["ylim"] = [spec["container_xy"][1]] * 2
            basket["default_pos"][2] += dz
            if "container_yaw_deg" in spec:
                x, y, z, w = Rotation.from_euler("z", spec["container_yaw_deg"], degrees=True).as_quat()
                basket["default_ori"] = basket["qpos"] = [float(w), float(x), float(y), float(z)]
    written = []
    for n in range(spec["layouts"]):
        rng = np.random.default_rng(eval_seed * 100_000 + n)
        layout = {key: copy.deepcopy(template[key]) for key in ("Room", "Table", "Ground", "Background")}
        layout["Geometry"] = copy.deepcopy(geometry)
        layout["Rigid"] = {}
        if "placements" in spec:
            shift = rng.uniform(-1, 1, 2) * spec.get("jitter", 0.0)
            for placement in spec["placements"]:
                lift = support_top(task, placement["on"]) if "on" in placement else 0.0
                record = _placed_record(placement, rigid_template, top + lift, np.asarray(placement["xy"]) + shift)
                layout["Rigid"].setdefault(record["category"], []).append(record)
            path = folder / f"{task}_{n}.json"
            path.write_text(json.dumps(layout, indent=1))
            written.append(path)
            continue
        placed = []
        groups = [(spec["objects"], spec["region"], spec["item_prefix"])]
        if "robot_objects" in spec and isinstance(spec["robot_region"], list):
            for k, (identifier, region) in enumerate(zip(spec["robot_objects"], spec["robot_region"])):
                groups.append(((identifier,), region, "robot_item", k))
        elif "robot_objects" in spec:
            groups.append((spec["robot_objects"], spec["robot_region"], "robot_item"))
        for objects, region, prefix, *first in groups:
            _place_group(rng, layout, objects, region, prefix, placed, spec, rigid_template, top, task, n, *first)
        path = folder / f"{task}_{n}.json"
        path.write_text(json.dumps(layout, indent=1))
        written.append(path)
    return written


def _place_group(rng, layout, objects, region, prefix, placed, spec, rigid_template, top, task, n, first=0) -> None:
    """Scatter one group of items over ``region``, ``min_spacing`` apart from everything placed so far (labels
    ``prefix`` + ``first`` on)."""
    order = rng.permutation(len(objects))
    for k, index in enumerate(order):
        identifier = objects[index]
        category = category_of(identifier)
        rest_quat, center_height = _resting(category)
        for _ in range(500):
            xy = np.array([rng.uniform(*region["x"]), rng.uniform(*region["y"])])
            if all(np.linalg.norm(xy - other) >= spec["min_spacing"] for other in placed):
                break
        else:
            raise ValueError(f"{task} layout {n}: no spot {spec['min_spacing']} m from the other items")
        placed.append(xy)
        yaw = rng.uniform(-np.pi, np.pi)
        rest = Rotation.from_quat(np.roll(rest_quat, -1))
        x, y, z, w = (Rotation.from_euler("z", yaw) * rest).as_quat()
        record = copy.deepcopy(rigid_template)
        record.update(
            category=category,
            category_idx=0,
            label=f"{prefix}{first + k}",
            xlim=list(region["x"]),
            ylim=list(region["y"]),
            qpos=[1, 0, 0, 0],
            rotate_deg=180,
            rotate_rand=True,
            default_pos=[float(xy[0]), float(xy[1]), top + center_height + 0.003],
            default_ori=[float(w), float(x), float(y), float(z)],
            scale=[1.0, 1.0, 1.0],
            physics={"mass": 0.15, "friction": 1.0, "type": "rigid"},
            visual={},
        )
        layout["Rigid"].setdefault(category, []).append(record)


def items(task: str) -> list[str]:
    spec = SCRIPTED_TASKS[task]
    return [f"{spec['item_prefix']}{k}" for k in range(len(spec.get("objects", ())))]
