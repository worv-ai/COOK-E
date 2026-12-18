"""Props and counter stations of the kitchen scenes: the scenarios ``sandwich`` (a plate-assembly scene) and ``scene``
(a bare table), each built from a task's scene file (configs/tasks/<task>/scene.yaml).

All prop shapes are authored here. Bowls, bottles, the oven and the smoke puffs feed the rule-based colour changes in
``cooke/kitchen/effects``; collision-free drop and smoke geoms stay transparent without them.
"""

from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import yaml

INITIAL_POSE = Path(__file__).resolve().parents[2] / "configs/kitchens/initial_pose.yaml"
SCENARIOS = ("sandwich", "scene")
PREFIX = "prop_"
RACK_STEEL_COLOR = (0.72, 0.77, 0.82, 1)
BONE_COLOR = (0.92, 0.84, 0.65, 1)
SAUCE_COLOR = (0.38, 0.12, 0.055, 1)
SAUCE_LEVEL = 0.030
MEAT_SURFACE_CONTYPE = "2"
BRUSH_BRISTLE_CONTYPE = "3"
SMOKE_PUFFS = 10
SMOKE_RADIUS = 0.012
SMOKE_COLOR = (0.22, 0.22, 0.24, 0)
POUR_DROPS = 14
POUR_RADIUS = 0.0055
BOTTLE_SPOUT = (0.0, 0.0, 0.117)
OVEN_DOOR_HINGE = (0.196, 0.0, 0.032)
OVEN_DOOR_HALF = (0.008, 0.198, 0.103)
OVEN_DOOR_RANGE = (0.0, 1.57)
OVEN_DOOR_HANDLE = (0.022, 0.060, 0.190, 0.008)
OVEN_DOOR_MASS = (0.12, 0.03)
OVEN_DOOR_FRICTIONLOSS = 0.35
OVEN_DOOR_DAMPING = 0.15
OVEN_DOOR_ARMATURE = 0.002
OVEN_DOOR_SOLREFFRICTION = ".002 1"
OVEN_DOOR_SOLIMPFRICTION = ".999 .9999 .001 .5 2"
OVEN_DOOR_COLOR = (0.30, 0.34, 0.38, 1)
OVEN_DIAL_PRESET_RAD = 1.536


def load_config(scenario="sandwich") -> dict:
    """The task's scene file for ``scenario`` (``--scenario <file>``), with an active layout file merged in
    (scene_layout.py)."""
    from cooke.kitchen.scene_layout import active_base, merge_active, normalize_scenario, read_layout

    path = active_base(scenario)
    if path is None:
        raise ValueError(f"--scenario {scenario}: pass the task's scene file, configs/tasks/<task>/scene.yaml")
    config = normalize_scenario(read_layout(path))
    return merge_active(scenario, config)


def initial_pose(scenario) -> dict:
    """Start joint angles {"gr1": {...}, "panda": {...}}; configs/kitchens/initial_pose.yaml unless the scene sets its
    own, and an active layout file's captured ``robots`` start pose overrides joint by joint (scene_layout.py)."""
    config = load_config(scenario)
    pose = deepcopy(config.get("initial_pose") or yaml.safe_load(INITIAL_POSE.read_text()))
    for robot, joints in (config.get("start_pose") or {}).items():
        pose.setdefault(robot, {}).update(joints)
    return pose


def _numbers(values):
    return " ".join(str(float(v)) for v in values)


def _geom(body, kind, size, pos=(0, 0, 0), color=(0.6, 0.6, 0.6, 1), visual=False, **attributes):
    name = body.get("name") + f"_g{len(body.findall('geom'))}"
    settings = dict(
        name=name,
        type=kind,
        size=_numbers(size),
        pos=_numbers(pos),
        rgba=_numbers(color),
        contype="0" if visual else "1",
        conaffinity="0" if visual else "1",
        mass="0" if visual else "0.01",
        group="1" if visual else "0",
        condim="4",
        friction="1.2 .01 .001",
        solref=".01 1",
    )
    settings.update(attributes)
    return ET.SubElement(body, "geom", **settings)


def _volume(geom) -> float:
    size = [float(v) for v in geom.get("size").split()]
    kind = geom.get("type")
    if kind == "box":
        return 8 * size[0] * size[1] * size[2]
    if kind == "ellipsoid":
        return 4 / 3 * np.pi * size[0] * size[1] * size[2]
    if kind == "cylinder":
        return 2 * np.pi * size[0] ** 2 * size[1]
    ends = np.array([float(v) for v in geom.get("fromto").split()])
    return np.pi * size[0] ** 2 * np.linalg.norm(ends[3:] - ends[:3]) + 4 / 3 * np.pi * size[0] ** 3


def distribute_mass(body, mass: float) -> None:
    """Share a prop's mass by volume, so a thin blade or wire does not outweigh the grip it hangs from.

    Every geom that can collide with something takes a share: the rib meat surface (contype 2) and the brush
    bristles (contype 3) carry mass like the rest of the prop (HRI-55).
    """
    collision = [g for g in body.findall("geom") if g.get("contype") != "0"]
    total = sum(_volume(g) for g in collision)
    for geom in collision:
        geom.set("mass", str(mass * _volume(geom) / total))


def _bar(body, a, b, radius, color, visual=False):
    return _geom(body, "capsule", [radius], color=color, visual=visual, fromto=_numbers([*a, *b]))


def _handles(body, half_y, height, color):
    for side in (-1, 1):
        y = side * (half_y + 0.035)
        for x in (-0.05, 0.05):
            _bar(body, [x, side * half_y, height], [x, y, height], 0.007, color)
        _bar(body, [-0.05, y, height], [0.05, y, height], 0.007, color)


def _tray(body, platter=False):
    color = (0.91, 0.89, 0.81, 1) if platter else (0.22, 0.25, 0.29, 1)
    hx, hy, height = (0.13, 0.10, 0.018) if platter else (0.13, 0.095, 0.045)
    _geom(body, "box", [hx, hy, 0.005], pos=[0, 0, 0.005], color=color)
    for side in (-1, 1):
        _geom(body, "box", [0.004, hy, height / 2], [side * (hx - 0.004), 0, 0.01 + height / 2], color)
        _geom(body, "box", [hx, 0.004, height / 2], [0, side * (hy - 0.004), 0.01 + height / 2], color)
    _handles(body, hy, 0.01 + height, color)


def _ribs(body):
    steel = RACK_STEEL_COLOR
    for x in (-0.07, 0.07):
        _bar(body, [x, 0, 0.028], [x, 0, 0.085], 0.005, steel)
    _geom(body, "box", [0.07, 0.008, 0.010], [0, 0, 0.085], steel)
    _geom(body, "box", [0.092, 0.044, 0.014], [0, 0, 0.014], (0.48, 0.14, 0.10, 1))
    name = body.get("name")
    for i, x in enumerate(np.linspace(-0.075, 0.075, 6)):
        meat = _geom(body, "ellipsoid", [0.016, 0.047, 0.018], [x, 0, 0.022], (0.68, 0.26, 0.20, 1), visual=True)
        meat.set("name", f"{name}_meat_{i}")
        meat.set("contype", MEAT_SURFACE_CONTYPE)
        _bar(body, [x, -0.060, 0.017], [x, 0.060, 0.017], 0.006, BONE_COLOR)
        fat = _bar(
            body, [x - 0.005, -0.032, 0.036], [x - 0.005, 0.032, 0.036], 0.0015, (0.93, 0.62, 0.48, 1), visual=True
        )
        fat.set("name", f"{name}_fat_{i}")


def smoke_geom_names(prop: str) -> list[str]:
    """Names of the smoke puff geoms of a cookable prop (``prop`` is the prefixed body name)."""
    return [f"{prop}_smoke_{i}" for i in range(SMOKE_PUFFS)]


def _smoke_puffs(world, prop: str, pos):
    for name in smoke_geom_names(prop):
        ET.SubElement(
            world,
            "geom",
            name=name,
            type="sphere",
            size=str(SMOKE_RADIUS),
            pos=_numbers(pos),
            rgba=_numbers(SMOKE_COLOR),
            contype="0",
            conaffinity="0",
            group="1",
            mass="0",
        )


def pour_geom_names(prop: str) -> list[str]:
    """Names of the stream drops of a pouring bottle (``prop`` is the prefixed body name)."""
    return [f"{prop}_pour_{i}" for i in range(POUR_DROPS)]


def spout_site_name(prop: str) -> str:
    """Name of a bottle's spout site: the cap top, on the bottle axis."""
    return f"{prop}_spout"


def _pour_drops(world, prop: str, pos, color):
    for name in pour_geom_names(prop):
        ET.SubElement(
            world,
            "geom",
            name=name,
            type="sphere",
            size=str(POUR_RADIUS),
            pos=_numbers(pos),
            rgba=_numbers([*color[:3], 0]),
            contype="0",
            conaffinity="0",
            group="1",
            mass="0",
        )


CORN_RADIUS, CORN_HALF_LENGTH = 0.021, 0.07


def _corn(body):
    r, half = CORN_RADIUS, CORN_HALF_LENGTH
    _geom(
        body, "capsule", [r], color=(0.95, 0.78, 0.22, 1), fromto=_numbers([-half, 0, r, half, 0, r]), condim="6",
        friction="1.2 .02 .006",
    )  # fmt: skip
    for angle in np.linspace(0, 2 * np.pi, 10, endpoint=False):
        y, z = (r + 0.0015) * np.cos(angle), r + (r + 0.0015) * np.sin(angle)
        shade = (0.99, 0.86, 0.30, 1) if int(round(angle / (2 * np.pi / 10))) % 2 else (0.90, 0.70, 0.16, 1)
        _bar(body, [-half + 0.008, y, z], [half - 0.012, y, z], 0.0045, shade, visual=True)
    _geom(
        body,
        "cylinder",
        [0.009, 0.012],
        [-half - r - 0.006, 0, r],
        (0.62, 0.72, 0.36, 1),
        visual=True,
        quat=".70710678 0 .70710678 0",
    )  # fmt: skip  (cut stem: tells the two ends apart)


def _butter(body):
    _geom(body, "box", [0.055, 0.016, 0.016], [0, 0, 0.016], (0.98, 0.90, 0.55, 1))
    _geom(body, "box", [0.030, 0.0165, 0.0165], [-0.02, 0, 0.016], (0.93, 0.93, 0.90, 1), visual=True)


def _shaker(body):
    _geom(body, "cylinder", [0.020, 0.035], [0, 0, 0.035], (0.93, 0.92, 0.88, 1))
    _geom(body, "cylinder", [0.021, 0.008], [0, 0, 0.078], (0.72, 0.77, 0.82, 1))
    _geom(body, "cylinder", [0.0205, 0.012], [0, 0, 0.03], (0.20, 0.20, 0.22, 1), visual=True)


def _bowl(body, contents=SAUCE_COLOR):
    _geom(body, "cylinder", [0.085, 0.005], [0, 0, 0.005], (0.72, 0.76, 0.80, 1))
    for angle in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        _geom(
            body,
            "box",
            [0.006, 0.012, 0.027],
            [0.083 * np.cos(angle), 0.083 * np.sin(angle), 0.032],
            (0.72, 0.76, 0.80, 1),
            quat=_numbers([np.cos(angle / 2), 0, 0, np.sin(angle / 2)]),
        )
    surface = _geom(body, "cylinder", [0.073, 0.001], [0, 0, SAUCE_LEVEL], contents, visual=True)
    surface.set("name", body.get("name") + "_sauce_surface")
    for suffix in ("_sauce", "_marinade"):
        ET.SubElement(
            body,
            "site",
            name=body.get("name") + suffix,
            type="cylinder",
            size=_numbers([0.073, (SAUCE_LEVEL - 0.010) / 2]),
            pos=_numbers([0, 0, (SAUCE_LEVEL + 0.010) / 2]),
            rgba="0 0 0 0",
        )


def _tool(body, kind):
    wood, steel = (0.45, 0.24, 0.10, 1), (0.72, 0.77, 0.82, 1)
    _bar(body, [-0.09, 0, 0.013], [0.025, 0, 0.013], 0.011, wood)
    if kind == "knife":
        _geom(body, "box", [0.046, 0.018, 0.0025], [0.068, 0, 0.013], steel)
    elif kind == "brush":
        _geom(body, "box", [0.02, 0.026, 0.008], [0.045, 0, 0.013], wood)
        for i, y in enumerate(np.linspace(-0.022, 0.022, 9)):
            bristle = _bar(body, [0.06, y, 0.012], [0.095, y, 0.012], 0.0025, (0.90, 0.68, 0.29, 1))
            bristle.set("name", f"{body.get('name')}_bristle_{i}")
            bristle.set("contype", BRUSH_BRISTLE_CONTYPE)
            bristle.set("conaffinity", BRUSH_BRISTLE_CONTYPE)
        ET.SubElement(body, "site", name=body.get("name") + "_tip", pos="0.0975 0 0.012", size="0.002", rgba="0 0 0 0")
    else:
        _bar(body, [0.025, 0, 0.013], [0.07, 0, 0.013], 0.005, steel)
        _geom(body, "ellipsoid", [0.025, 0.016, 0.006], [0.084, 0, 0.013], steel)


HOLDERS = {
    "knife": ((0.016, 0.050), 0.114, (0.36, 0.20, 0.09, 1)),
    "brush": ((0.030, 0.066), 0.0975, (0.80, 0.82, 0.84, 1)),
    "spoon": ((0.018, 0.036), 0.109, (0.80, 0.82, 0.84, 1)),
}
HOLDER_DEPTH, HOLDER_WALL = 0.08, 0.006


def add_held_tool(world, name, kind, xy, surface, mass):
    """A fixed slotted holder on the counter with the tool standing in it, handle up; returns the tool body."""
    (inner_x, inner_y), tip, color = HOLDERS[kind]
    holder = ET.SubElement(world, "body", name=PREFIX + name + "_holder", pos=_numbers([*xy, surface]))
    wall, depth = HOLDER_WALL, HOLDER_DEPTH
    _geom(holder, "box", [inner_x / 2 + wall, inner_y / 2 + wall, wall / 2], [0, 0, wall / 2], color)
    for side in (-1, 1):
        _geom(
            holder, "box", [wall / 2, inner_y / 2 + wall, depth / 2], [side * (inner_x + wall) / 2, 0, depth / 2], color
        )
        _geom(holder, "box", [inner_x / 2, wall / 2, depth / 2], [0, side * (inner_y + wall) / 2, depth / 2], color)
    body = ET.SubElement(
        world,
        "body",
        name=PREFIX + name,
        pos=_numbers([xy[0] - 0.013, xy[1], surface + wall + tip + 0.002]),
        quat=".70710678 0 .70710678 0",
    )
    ET.SubElement(body, "freejoint", name=PREFIX + name + "_free")
    _tool(body, kind)
    distribute_mass(body, mass)
    return body


def _bottle(body, color):
    _geom(body, "cylinder", [0.025, 0.047], [0, 0, 0.047], color)
    _geom(body, "cylinder", [0.014, 0.012], [0, 0, 0.105], (0.15, 0.15, 0.16, 1))
    _geom(body, "box", [0.017, 0.001, 0.021], [0, -0.025, 0.052], (0.94, 0.89, 0.72, 1), visual=True)
    name = spout_site_name(body.get("name"))
    ET.SubElement(body, "site", name=name, pos=_numbers(BOTTLE_SPOUT), size="0.004", rgba="0 0 0 0")


def _block(body, size, color):
    half = np.asarray(size) / 2
    _geom(body, "box", half, [0, 0, half[2]], color)


def oven_door_joint_name() -> str:
    """Hinge joint of the oven door; the cooking rule base reads its angle (HRI-62)."""
    return PREFIX + "oven_door_joint"


def _oven_door(body):
    """Bottom-hinged door across the cavity opening, with a grab bar a gripper can pinch from the front or above."""
    hx, hy, hz = OVEN_DOOR_HALF
    door = ET.SubElement(body, "body", name=PREFIX + "oven_door", pos=_numbers(OVEN_DOOR_HINGE))
    ET.SubElement(
        door,
        "joint",
        name=oven_door_joint_name(),
        type="hinge",
        axis="0 1 0",
        limited="true",
        range=_numbers(OVEN_DOOR_RANGE),
        damping=str(OVEN_DOOR_DAMPING),
        frictionloss=str(OVEN_DOOR_FRICTIONLOSS),
        solreffriction=OVEN_DOOR_SOLREFFRICTION,
        solimpfriction=OVEN_DOOR_SOLIMPFRICTION,
        armature=str(OVEN_DOOR_ARMATURE),
    )
    panel = _geom(door, "box", [hx, hy, hz], [0, 0, hz], OVEN_DOOR_COLOR)
    panel.set("name", PREFIX + "oven_door_panel")
    panel.set("mass", str(OVEN_DOOR_MASS[0]))
    x, half_y, z, radius = OVEN_DOOR_HANDLE
    handle = _bar(door, [x, -half_y, z], [x, half_y, z], radius, (0.72, 0.77, 0.82, 1))
    handle.set("name", PREFIX + "oven_door_handle")
    handle.set("mass", str(OVEN_DOOR_MASS[1]))


def _oven(world, xy, surface, dial_rad: float = 0.0):
    body = ET.SubElement(world, "body", name=PREFIX + "oven", pos=_numbers([*xy, surface]))
    dark, steel = (0.08, 0.10, 0.12, 1), (0.35, 0.39, 0.43, 1)
    _geom(body, "box", [0.19, 0.225, 0.015], [0, 0, 0.015], steel)
    _geom(body, "box", [0.19, 0.225, 0.015], [0, 0, 0.29], steel)
    _geom(body, "box", [0.012, 0.225, 0.13], [-0.178, 0, 0.15], dark)
    for side in (-1, 1):
        _geom(body, "box", [0.19, 0.012, 0.13], [0, side * 0.213, 0.15], steel)
    _geom(body, "box", [0.172, 0.198, 0.005], [0, 0, 0.05], (0.52, 0.55, 0.58, 1))
    ET.SubElement(
        body, "site", name=PREFIX + "oven_interior", type="box", size=".16 .19 .10", pos="0 0 .15", rgba="0 0 0 0"
    )
    element = _geom(body, "box", [0.003, 0.19, 0.10], [-0.162, 0, 0.155], (0.25, 0.25, 0.27, 1), visual=True)
    element.set("name", PREFIX + "oven_element")
    _geom(body, "box", [0.016, 0.20, 0.035], [0.19, 0, 0.275], dark)
    dial = ET.SubElement(body, "body", name=PREFIX + "oven_dial", pos=".214 0 .275")
    ET.SubElement(
        dial,
        "joint",
        name=PREFIX + "oven_dial_joint",
        type="hinge",
        axis="1 0 0",
        limited="true",
        range="0 1.57",
        ref=str(float(np.clip(dial_rad, 0.0, 1.57))),
        damping=".02",
        frictionloss=".002",
    )
    _geom(dial, "cylinder", [0.024, 0.012], color=(0.7, 0.72, 0.75, 1), quat=".70710678 0 .70710678 0")
    _geom(dial, "box", [0.003, 0.004, 0.018], [0.014, 0, 0.005], (0.9, 0.24, 0.10, 1))
    _oven_door(body)


def add_kitchen_scene(
    scene: ET.Element, surface_height: float, scenario="sandwich", smoke: bool = True, pour: bool = True
) -> None:
    """Attach props in GR1 world coordinates; all heights are worktop-relative.

    ``smoke=False`` / ``pour=False`` omit the invisible smoke puffs above the rib racks / the stream drops of the
    pouring bottles (both are collision-free and massless, so the physics is the same either way).
    """
    cfg = load_config(scenario)
    if scenario == "scene":
        from cooke.kitchen.scene_only import add_scene_only

        add_scene_only(scene, surface_height, cfg)
        return
    if scenario == "sandwich":
        from cooke.kitchen.props import add_sandwich_scene

        add_sandwich_scene(scene, surface_height, cfg, pour=pour)
        return
    for geom in scene.iter("geom"):
        if geom.get("name") == "kitchen_hri_zone_shared_handover_zone":
            geom.set("rgba", "0 0 0 0")
    option = scene.find("option")
    if option is None:
        option = ET.SubElement(scene, "option")
    option.set("cone", "elliptic")
    option.set("impratio", "10")
    world = scene.find("worldbody")
    for name, spec in cfg["stations"].items():
        body = ET.SubElement(world, "body", name=PREFIX + name, pos=_numbers([*spec["xy"], surface_height]))
        marker = name == "serving_area"
        height = 0.0005 if marker else 0.004
        _geom(body, "box", [*(np.asarray(spec["size"]) / 2), height], [0, 0, height], spec["color"], visual=marker)
        ET.SubElement(
            body,
            "site",
            name=PREFIX + name + "_region",
            type="box",
            size=_numbers([*(np.asarray(spec["size"]) / 2), 0.10]),
            pos="0 0 .10",
            rgba="0 0 0 0",
        )
    for name, spec in cfg["objects"].items():
        if spec.get("holder"):
            add_held_tool(world, name, spec["kind"], spec["xy"], surface_height + 0.004, spec["mass"])
            continue
        body = ET.SubElement(
            world,
            "body",
            name=PREFIX + name,
            pos=_numbers([*spec["xy"], surface_height + 0.004 + spec.get("z", 0)]),
            quat=_numbers([np.cos(spec.get("yaw", 0) / 2), 0, 0, np.sin(spec.get("yaw", 0) / 2)]),
        )
        ET.SubElement(body, "freejoint", name=PREFIX + name + "_free")
        kind = spec["kind"]
        if kind in ("pan", "platter"):
            _tray(body, platter=kind == "platter")
        elif kind == "ribs":
            _ribs(body)
        elif kind == "bowl":
            _bowl(body, *([spec["contents"]] if "contents" in spec else []))
            if spec.get("handles", False):
                _handles(body, 0.09, 0.06, (0.72, 0.76, 0.80, 1))
        elif kind == "corn":
            _corn(body)
        elif kind == "butter":
            _butter(body)
        elif kind == "shaker":
            _shaker(body)
        elif kind == "bottle":
            _bottle(body, spec["color"])
        elif kind == "block":
            _block(body, spec.get("size", [0.04, 0.04, 0.07]), spec["color"])
        else:
            _tool(body, kind)
        distribute_mass(body, spec["mass"])
        if smoke and kind == "ribs":
            _smoke_puffs(world, PREFIX + name, [*spec["xy"], surface_height + 0.1])
        if pour and kind == "bottle" and "pour" in spec:
            _pour_drops(world, PREFIX + name, [*spec["xy"], surface_height + 0.1], spec["pour"]["color"])
    if "oven" in cfg:
        _oven(world, cfg["oven"]["xy"], surface_height, cfg["oven"].get("dial", 0.0))
    print(f"{cfg['name']} scene: {len(cfg['objects'])} movable props; no scoring or automatic task progression.")


