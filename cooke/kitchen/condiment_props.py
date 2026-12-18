"""Authored v1 physical proxies for the collaborative hot-dog task.

The scene uses primitive collision geometry only.  All dimensions are metres,
all free props are real contact bodies, and no prop is welded to a robot or to
another prop.  The passive tongs close only when their two handles are pinched.
"""

import xml.etree.ElementTree as ET

import numpy as np

from cooke.kitchen.kitchen_scene import PREFIX, _bar, _geom, _numbers

PROXY_VERSION = "hotdog-physical-proxies-v1"

SAUSAGE_HALF_LENGTH = 0.070
SAUSAGE_RADIUS = 0.0095
BUN_CAVITY_HALF_SIZE = (0.080, 0.021, 0.025)
PAN_INTERIOR_RADIUS = 0.105
PLATE_REGION_RADIUS = 0.100
BOTTLE_RADIUS, BOTTLE_HALF_HEIGHT = 0.026, 0.045
POUR_DROPS = 64
POUR_BEADS = 256
POUR_DROP_RADIUS = 0.0030
POUR_BEAD_SIZE = (0.0055, 0.0055, 0.00275)
TOPPING_STRIPES_VISIBLE = False

STOVE_KNOB_JOINT = PREFIX + "stove_knob_joint"
STOVE_KNOB_ON_RAD = 0.65
STOVE_KNOB_OFF_RAD = 0.20

SAUSAGE_MEAT_GEOM = PREFIX + "sausage_meat"
SAUSAGE_SIDE_A_GEOM = PREFIX + "sausage_side_a_indicator"
KETCHUP_TOPPING_GEOM = PREFIX + "hotdog_bun_ketchup_topping"
MUSTARD_TOPPING_GEOM = PREFIX + "hotdog_bun_mustard_topping"
BURNER_INDICATOR_GEOM = PREFIX + "stove_burner_indicator"
VISUAL_GEOM_NAMES = (
    SAUSAGE_MEAT_GEOM,
    SAUSAGE_SIDE_A_GEOM,
    KETCHUP_TOPPING_GEOM,
    MUSTARD_TOPPING_GEOM,
    BURNER_INDICATOR_GEOM,
)


def _named_geom(body, name, kind, size, pos=(0, 0, 0), color=(0.6, 0.6, 0.6, 1), visual=False, **attrs):
    geom = _geom(body, kind, size, pos, color, visual, **attrs)
    geom.set("name", name)
    return geom


def _named_bar(body, name, a, b, radius, color, visual=False, **attrs):
    geom = _bar(body, a, b, radius, color, visual)
    geom.set("name", name)
    for key, value in attrs.items():
        geom.set(key, str(value))
    return geom


def _distribute_tree_mass(body: ET.Element, mass: float) -> None:
    """Distribute mass over every collision geom in a possibly articulated prop."""
    geoms = [geom for geom in body.iter("geom") if geom.get("contype") != "0"]
    volumes = []
    for geom in geoms:
        size = np.fromstring(geom.get("size"), sep=" ")
        kind = geom.get("type")
        if kind == "box":
            volume = 8 * np.prod(size[:3])
        elif kind == "cylinder":
            volume = 2 * np.pi * size[0] ** 2 * size[1]
        elif kind == "ellipsoid":
            volume = 4 * np.pi * np.prod(size[:3]) / 3
        else:
            ends = np.fromstring(geom.get("fromto"), sep=" ")
            length = np.linalg.norm(ends[3:] - ends[:3])
            volume = np.pi * size[0] ** 2 * length + 4 * np.pi * size[0] ** 3 / 3
        volumes.append(volume)
    total = sum(volumes)
    for geom, volume in zip(geoms, volumes):
        geom.set("mass", str(mass * volume / total))


def _site(body, name, kind, size, pos=(0, 0, 0)):
    return ET.SubElement(
        body,
        "site",
        name=name,
        type=kind,
        size=_numbers(size),
        pos=_numbers(pos),
        rgba="0 0 0 0",
    )


def _condiment(body, color):
    _named_geom(
        body, body.get("name") + "_bottle", "cylinder", [BOTTLE_RADIUS, BOTTLE_HALF_HEIGHT], [0, 0, 0.045], color
    )
    _named_geom(body, body.get("name") + "_shoulder", "cylinder", [0.019, 0.010], [0, 0, 0.100], color)
    _named_geom(
        body,
        body.get("name") + "_cap",
        "cylinder",
        [0.011, 0.005],
        [0, 0, 0.115],
        (0.92, 0.91, 0.84, 1),
    )
    ET.SubElement(body, "site", name=body.get("name") + "_spout", pos="0 0 .120", size=".003", rgba="0 0 0 0")


def condiment_volume() -> float:
    """m^3 of sauce in a full condiment bottle (fill 1): its body cylinder, about 191 mL."""
    return float(np.pi * BOTTLE_RADIUS**2 * 2 * BOTTLE_HALF_HEIGHT)


def pour_drop_names(prop: str) -> list[str]:
    """Rope drop geoms of a pouring condiment (``prop`` is the prefixed body name)."""
    return [f"{prop}_pour_{i}" for i in range(POUR_DROPS)]


def pour_bead_names(prop: str) -> list[str]:
    """Sauce bead geoms of a pouring condiment, in laying order."""
    return [f"{prop}_bead_{i}" for i in range(POUR_BEADS)]


def _pour_geoms(world, prop: str, pos, color, drops: int = POUR_DROPS, beads: int = POUR_BEADS) -> None:
    common = dict(rgba=_numbers([*color[:3], 0]), contype="0", conaffinity="0", group="1", mass="0", pos=_numbers(pos))
    for name in pour_drop_names(prop)[:drops]:
        ET.SubElement(world, "geom", name=name, type="sphere", size=str(POUR_DROP_RADIUS), **common)
    for name in pour_bead_names(prop)[:beads]:
        ET.SubElement(world, "geom", name=name, type="ellipsoid", size=_numbers(POUR_BEAD_SIZE), **common)


def _plate(body):
    ceramic = (0.90, 0.92, 0.93, 1)
    _named_geom(body, PREFIX + "plate_floor", "cylinder", [0.108, 0.004], [0, 0, 0.004], ceramic)
    for i, angle in enumerate(np.linspace(0, 2 * np.pi, 24, endpoint=False)):
        _named_geom(
            body,
            f"{PREFIX}plate_rim_{i}",
            "box",
            [0.005, 0.016, 0.010],
            [0.105 * np.cos(angle), 0.105 * np.sin(angle), 0.013],
            ceramic,
            quat=_numbers([np.cos(angle / 2), 0, 0, np.sin(angle / 2)]),
        )
    for side in (-1, 1):
        _named_bar(
            body,
            f"{PREFIX}plate_handle_{'left' if side > 0 else 'right'}",
            [-0.042, side * 0.125, 0.020],
            [0.042, side * 0.125, 0.020],
            0.007,
            ceramic,
        )
    _site(body, PREFIX + "plate_region", "cylinder", [PLATE_REGION_RADIUS, 0.018], [0, 0, 0.022])


def _station(world, name, spec, surface_height):
    body = ET.SubElement(world, "body", name=PREFIX + name, pos=_numbers([*spec["xy"], surface_height]))
    _named_geom(
        body,
        PREFIX + name + "_marker",
        "box",
        [*(np.asarray(spec["size"]) / 2), 0.0005],
        [0, 0, 0.0005],
        spec["color"],
        visual=True,
    )
    _site(body, PREFIX + name + "_region", "box", [*(np.asarray(spec["size"]) / 2), 0.101], [0, 0, 0.099])


