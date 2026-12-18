"""Authored v1 physical proxies for the sandwich-line task (task team's reviewed ``p4_sandwich_line``).

Primitive collision geometry only, metres, every prop a free contact body; nothing is welded to a robot or to another
prop. The cutting board and the knife block are fixed fixtures (the task never moves them); the knife stands in
the block handle-up, so a hand pulls it straight out (the corn scene's block and knife). The plate is an oblong
serving plate with a drawer-pull handle that Panda drags it by. The tomato slice is authored *parked*: under
the floor, gravity-compensated and without contacts, until the runtime swaps it in for the whole tomato when the
tomato is cut (``sandwich_runtime.TomatoCut``); the swap is a qpos write, so recordings replay it from qpos alone.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from cooke.kitchen.condiment_props import (
    _condiment,
    _distribute_tree_mass,
    _named_bar,
    _named_geom,
    _pour_geoms,
    _site,
    _station,
)
from cooke.kitchen.objaverse_objects import insert_objaverse_body
from cooke.kitchen.effects import cut as cut_effect
from cooke.kitchen.kitchen_scene import PREFIX, _numbers, add_held_tool
from cooke.kitchen.effects.spread import add_spread
from cooke.kitchen.effects.toast import add_toast_materials

PROXY_VERSION = "sandwich-physical-proxies-v1"

BREAD_HALF = (0.047, 0.032, 0.007)
SESAME_SEEDS = (
    (-0.026, 0.012, 0.4),
    (-0.009, -0.014, -0.6),
    (0.004, 0.016, 1.2),
    (0.021, -0.006, 0.2),
    (0.031, 0.017, -1.0),
    (-0.031, -0.015, 0.9),
    (0.012, 0.001, -0.3),
)
TURKEY_HALF = (0.040, 0.029, 0.005)
PICKLE_RADIUS, PICKLE_HALF_HEIGHT, PICKLE_PITCH = 0.017, 0.005, 0.034
TOMATO_RADII = (0.034, 0.034, 0.030)
TOMATO_SLICE_RADIUS, TOMATO_SLICE_HALF_HEIGHT = 0.032, 0.005
PLATE_HALF = (0.100, 0.050, 0.008)
PLATE_FOOT_HEIGHT = 0.010
PLATE_REGION_HALF = (0.085, 0.040)
HANDLE_OPENING_X = (0.116, 0.142)
HANDLE_OPENING_HALF_Y = 0.032
HANDLE_WALL = 0.008
HANDLE_WALL_Z = (0.010, 0.040)
PARK_DEPTH = 1.5

BOTTLE_POURS = {
    "ketchup/*": (0.62, 0.05, 0.03),
    "aigen/ketchup/*": (0.62, 0.05, 0.03),
    "custom/mustard/*": (0.90, 0.70, 0.10),
    "lightwheel/mustard/*": (0.90, 0.70, 0.10),
    "custom/mayonnaise/*": (0.97, 0.95, 0.84),
    "lightwheel/mayonnaise/*": (0.97, 0.95, 0.84),
    "custom/hot_sauce/*": (0.72, 0.10, 0.04),
}
BOTTLE_DROPS, BOTTLE_BEADS = 48, 160

KNIFE_BLADE_GEOM = PREFIX + "knife_blade"
MODEL_KINDS = ("knife", "plate", "tomato", "tomato_slice", "bread", "turkey_slice", "pickle_slice", "condiment")
BLADE_THICKNESS_RATIO = 0.6
CUTTING_BOARD_GEOM = (
    PREFIX + "cutting_board_top"
)
BOARD_SURFACE_SITE = PREFIX + "cutting_board_surface"


def _box_piece(body, name, half, color, top_color):
    """A flat box resting on its body origin, with a slightly inset lighter top face (visual only)."""
    _named_geom(body, name, "box", half, [0, 0, half[2]], color)
    _named_geom(
        body,
        name + "_top",
        "box",
        [half[0] - 0.004, half[1] - 0.004, 0.0006],
        [0, 0, 2 * half[2] + 0.0004],
        top_color,
        visual=True,
    )


def _bread(body):
    name = body.get("name")
    if not name.endswith("bread_top"):
        _box_piece(body, name + "_slice", BREAD_HALF, (0.79, 0.56, 0.30, 1), (0.96, 0.88, 0.68, 1))
        return
    _box_piece(body, name + "_slice", BREAD_HALF, (0.58, 0.34, 0.14, 1), (0.83, 0.58, 0.27, 1))
    top = 2 * BREAD_HALF[2] + 0.0012
    for i, (x, y, yaw) in enumerate(SESAME_SEEDS):
        _named_geom(
            body,
            f"{name}_seed_{i}",
            "ellipsoid",
            [0.0032, 0.0017, 0.0009],
            [x, y, top],
            (0.98, 0.93, 0.78, 1),
            visual=True,
            euler=f"0 0 {yaw}",
        )


ROCO_FOOD = Path(__file__).resolve().parents[2] / "assets/roco_food"


def _skin_asset(scene: ET.Element, mesh: str, scale, texture: str) -> tuple[str, str]:
    """The scene's mesh asset (a unit mesh of assets/roco_food scaled to ``scale``) and textured material, made once."""
    asset = scene.find("asset")
    if asset is None:
        asset = ET.SubElement(scene, "asset")
    material = f"roco_{texture}"
    if asset.find(f"material[@name='{material}']") is None:
        ET.SubElement(asset, "texture", name=material, type="2d", file=str(ROCO_FOOD / "textures" / f"{texture}.png"))
        ET.SubElement(asset, "material", name=material, texture=material, specular="0.1", shininess="0.1")
    mesh_name = f"roco_{mesh}_" + "_".join(f"{v:.4f}" for v in scale).replace(".", "p")
    if asset.find(f"mesh[@name='{mesh_name}']") is None:
        ET.SubElement(
            asset, "mesh", name=mesh_name, file=str(ROCO_FOOD / "meshes" / f"{mesh}.obj"), scale=_numbers(scale)
        )
    return mesh_name, material


def _food_slice(body, spec):
    """A non-recipe food prop (``kind: food_slice``, always skinned): a slab (box) or a disk (cylinder, ``shape:
    disk``) of half extents ``half`` [x, y, z] resting on its body origin, e.g. cheese, bacon or tomato rounds."""
    hx, hy, hz = (float(v) for v in spec["half"])
    if spec.get("shape", "slab") == "disk":
        _named_geom(body, body.get("name") + "_food", "cylinder", [max(hx, hy), hz], [0, 0, hz], (0.8, 0.6, 0.4, 1))
    else:
        _named_geom(body, body.get("name") + "_food", "box", [hx, hy, hz], [0, 0, hz], (0.8, 0.6, 0.4, 1))


def _roco_skin(scene: ET.Element, body: ET.Element, spec: dict) -> None:
    """``skin: roco``: dress a food proxy in RoCo's photos on UV meshes. Its collision shapes stay (same size, mass and
    grasp), hidden in group 3; its visual-only parts (contype 0) are dropped. ``skin_texture`` picks another photo
    (e.g. ``patty`` for a beef patty built as a turkey slice)."""
    kind, name, texture = spec["kind"], body.get("name"), spec.get("skin_texture")
    if kind == "bread":
        texture = texture or ("bread_toast" if name.endswith("bread_top") else "bread_slice")
        pieces = [("bread_slice", (BREAD_HALF[0], BREAD_HALF[1], 2 * BREAD_HALF[2]), (0, 0, 0))]
    elif kind == "turkey_slice":
        texture = texture or "ham"
        pieces = [("disk", (TURKEY_HALF[0], TURKEY_HALF[1] + 0.004, 2 * TURKEY_HALF[2]), (0, 0, 0))]
    elif kind == "pickle_slice":
        texture = texture or "pickle"
        r, h = PICKLE_RADIUS, 2 * PICKLE_HALF_HEIGHT
        pieces = [("disk", (r, r, h), (x, 0, 0)) for x in (-PICKLE_PITCH, 0.0, PICKLE_PITCH)]
    elif kind == "food_slice":
        hx, hy, hz = (float(v) for v in spec["half"])
        pieces = [("disk" if spec.get("shape") == "disk" else "slab", (hx, hy, 2 * hz), (0, 0, 0))]
    else:
        raise ValueError(f"{name}: no RoCo skin for kind {kind!r}")
    for geom in list(body.findall("geom")):
        if geom.get("contype") == "0":
            body.remove(geom)
        else:
            geom.set("group", "3")
    for i, (mesh, scale, pos) in enumerate(pieces):
        mesh_name, material = _skin_asset(scene, mesh, scale, texture)
        ET.SubElement(
            body,
            "geom",
            name=f"{name}_skin{i}",
            type="mesh",
            mesh=mesh_name,
            material=material,
            pos=_numbers(pos),
            contype="0",
            conaffinity="0",
            mass="0",
            group="1",
        )


def _recolor(body, color, top_color):
    """Give a built proxy other colours: ``top_color`` for its inset top faces (``*_top``), ``color`` for the rest."""
    for geom in body.iter("geom"):
        geom.set("rgba", _numbers(top_color if geom.get("name", "").endswith("_top") else color))


def _turkey(body):
    _box_piece(body, PREFIX + "turkey_slice", TURKEY_HALF, (0.84, 0.58, 0.53, 1), (0.92, 0.72, 0.66, 1))


def _pickle(body):
    for i, x in enumerate((-PICKLE_PITCH, 0.0, PICKLE_PITCH)):
        _named_geom(
            body,
            f"{PREFIX}pickle_chip_{i}",
            "cylinder",
            [PICKLE_RADIUS, PICKLE_HALF_HEIGHT],
            [x, 0, PICKLE_HALF_HEIGHT],
            (0.33, 0.52, 0.18, 1),
        )
        _named_geom(
            body,
            f"{PREFIX}pickle_chip_{i}_flesh",
            "cylinder",
            [PICKLE_RADIUS - 0.005, 0.0006],
            [x, 0, 2 * PICKLE_HALF_HEIGHT + 0.0004],
            (0.62, 0.74, 0.36, 1),
            visual=True,
        )


def _tomato(body):
    _named_geom(
        body,
        PREFIX + "tomato_flesh",
        "ellipsoid",
        TOMATO_RADII,
        [0, 0, TOMATO_RADII[2]],
        (0.84, 0.12, 0.07, 1),
        condim="6",
        friction="1.1 .02 .006",
    )
    _named_geom(
        body, PREFIX + "tomato_stem", "cylinder", [0.006, 0.004], [0, 0, 2 * TOMATO_RADII[2]], (0.25, 0.45, 0.15, 1)
    )
    _named_geom(
        body,
        PREFIX + "tomato_calyx",
        "cylinder",
        [0.013, 0.0008],
        [0, 0, 2 * TOMATO_RADII[2] - 0.001],
        (0.25, 0.45, 0.15, 1),
        visual=True,
    )


def _tomato_slice(body):
    _named_geom(
        body,
        PREFIX + "tomato_slice_disc",
        "cylinder",
        [TOMATO_SLICE_RADIUS, TOMATO_SLICE_HALF_HEIGHT],
        [0, 0, TOMATO_SLICE_HALF_HEIGHT],
        (0.86, 0.15, 0.09, 1),
    )
    _named_geom(
        body,
        PREFIX + "tomato_slice_flesh",
        "cylinder",
        [TOMATO_SLICE_RADIUS - 0.006, 0.0006],
        [0, 0, 2 * TOMATO_SLICE_HALF_HEIGHT + 0.0004],
        (0.95, 0.38, 0.30, 1),
        visual=True,
    )


def _knife_in_block(world, spec, surface_height):
    """The corn scene's knife block and knife: handle up, the round handle 0.10-0.21 m above the worktop."""
    body = add_held_tool(world, "knife", "knife", spec["xy"], surface_height + 0.004, spec["mass"])
    blade = next(geom for geom in body.findall("geom") if geom.get("type") == "box")
    blade.set("name", KNIFE_BLADE_GEOM)
    return body


def _plate(body):
    """Oblong slab on two end feet with a drawer-pull handle on its +x end."""
    ceramic = (0.92, 0.93, 0.94, 1)
    lx, ly, lz = PLATE_HALF
    foot = PLATE_FOOT_HEIGHT
    _named_geom(body, PREFIX + "plate_floor", "box", PLATE_HALF, [0, 0, foot + lz], ceramic)
    for side in (-1, 1):
        _named_geom(
            body,
            f"{PREFIX}plate_foot_{'a' if side > 0 else 'b'}",
            "box",
            [0.012, ly - 0.004, foot / 2],
            [side * (lx - 0.012), 0, foot / 2],
            (0.84, 0.85, 0.86, 1),
        )
    for side in (-1, 1):
        _named_bar(
            body,
            f"{PREFIX}plate_edge_mark_{'l' if side > 0 else 'r'}",
            [-lx + 0.006, side * (ly - 0.004), foot + 2 * lz + 0.0004],
            [lx - 0.006, side * (ly - 0.004), foot + 2 * lz + 0.0004],
            0.0012,
            (0.62, 0.70, 0.78, 1),
            visual=True,
        )
    steel = (0.36, 0.40, 0.45, 1)
    (x0, x1), hy, w = HANDLE_OPENING_X, HANDLE_OPENING_HALF_Y, HANDLE_WALL
    z0, z1 = HANDLE_WALL_Z
    hz, zc = (z1 - z0) / 2, (z0 + z1) / 2
    near = (lx - 0.002, x0)
    walls = {
        "near": ([(near[1] - near[0]) / 2, hy + w, hz], [(near[0] + near[1]) / 2, 0, zc]),
        "far": ([w / 2, hy + w, hz], [x1 + w / 2, 0, zc]),
        "left": ([(x1 - x0) / 2, w / 2, hz], [(x0 + x1) / 2, hy + w / 2, zc]),
        "right": ([(x1 - x0) / 2, w / 2, hz], [(x0 + x1) / 2, -hy - w / 2, zc]),
    }
    for tag, (half, pos) in walls.items():
        _named_geom(body, f"{PREFIX}plate_handle_{tag}", "box", half, pos, steel, friction="1.4 .02 .002")
    top = foot + 2 * lz
    _site(body, PREFIX + "plate_region", "box", [*PLATE_REGION_HALF, 0.020], [0, 0, top + 0.016])


def _cutting_board(world, spec, surface_height):
    sx, sy = np.asarray(spec["size"]) / 2
    thickness = float(spec["thickness"])
    body = ET.SubElement(world, "body", name=PREFIX + "cutting_board", pos=_numbers([*spec["xy"], surface_height]))
    _named_geom(body, CUTTING_BOARD_GEOM, "box", [sx, sy, thickness / 2], [0, 0, thickness / 2], (0.70, 0.50, 0.29, 1))
    _site(body, PREFIX + "cutting_board_region", "box", [sx, sy, 0.07], [0, 0, thickness + 0.066])
    _site(body, BOARD_SURFACE_SITE, "sphere", [0.004], [0, 0, thickness])
    return body


def _model_board(scene: ET.Element, spec: dict, surface_height: float) -> ET.Element:
    """The cutting board built from its layout ``asset`` (scene_layout.py): a fixed body resting on the worktop, whose
    collision hulls are the surface the "on the board" contact check uses, with the same region and surface sites the
    proxy board has, placed over the model's footprint and its highest point."""
    source, low, high = objaverse_prop("cutting_board", {**spec, "mass": 1.0})
    yaw = float(spec.get("yaw", 0.0))
    origin = objaverse_origin(spec["xy"], yaw, low, high, surface_height)
    origin[2] -= 0.0025
    body = insert_objaverse_body(
        scene, source, PREFIX + "cutting_board", origin, [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], free=False
    )
    centre, half = (np.asarray(low) + np.asarray(high)) / 2, (np.asarray(high) - np.asarray(low)) / 2
    top = float(high[2])
    _site(body, PREFIX + "cutting_board_region", "box", [half[0], half[1], 0.07], [centre[0], centre[1], top + 0.066])
    _site(body, BOARD_SURFACE_SITE, "sphere", [0.004], [centre[0], centre[1], top])
    return body


def park(body: ET.Element) -> None:
    """Author a prop out of the scene: no gravity, no contacts. ``TomatoCut`` activates it (mass stays authored)."""
    body.set("gravcomp", "1")
    for geom in body.iter("geom"):
        geom.set("contype", "0")
        geom.set("conaffinity", "0")


def _yaw_product(yaw: float, quat) -> list[float]:
    """Quaternion (w, x, y, z) of a turn ``yaw`` about world +z applied after ``quat``."""
    c, s = np.cos(yaw / 2), np.sin(yaw / 2)
    w, x, y, z = (float(v) for v in quat)
    return [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]


def _turn_about(bodies, pivot_xy, yaw: float) -> None:
    """Turn fixed or free bodies ``yaw`` about the vertical through ``pivot_xy`` (layout ``yaw`` of the board, a region,
    the knife block with its knife); world children only, like every scenario body."""
    if not yaw:
        return
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    for body in bodies:
        pos = np.array([float(v) for v in body.get("pos").split()])
        pos[:2] = pivot_xy + rotation @ (pos[:2] - pivot_xy)
        body.set("pos", _numbers(pos))
        body.set("quat", _numbers(_yaw_product(yaw, body.get("quat", "1 0 0 0").split())))


def geom_points(model, data, geom_ids) -> np.ndarray:
    """World corners of the geoms' local bounding boxes."""
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    points = []
    for g in geom_ids:
        centre, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        if "_cream_cell" in (model.geom(int(g)).name or ""):
            centre, half = np.zeros(3), model.geom_size[g]
        local = centre + signs * half
        points.append(data.geom_xpos[g] + local @ data.geom_xmat[g].reshape(3, 3).T)
    return np.concatenate(points) if points else np.zeros((0, 3))


def removed_marker(name: str) -> str:
    """Site that marks a prop the layout removed (``removed: true``, scene_layout.py); see :func:`is_removed`."""
    return f"{PREFIX}{name}_removed"


def is_removed(model, name: str) -> bool:
    """Whether the scene was built with ``name`` (a prop, ``knife`` or ``cutting_board``) out of play."""
    import mujoco

    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, removed_marker(name)) >= 0


def _remove_from_play(world: ET.Element, name: str, bodies) -> None:
    """Park removed bodies under the floor like the uncut slice: no gravity, no contacts, out of every camera. The
    bodies stay in the model because the task runtime and the recorder look props up by name."""
    for body in bodies:
        x, y, z = (float(v) for v in body.get("pos").split())
        body.set("pos", _numbers([x, y, z - PARK_DEPTH]))
        park(body)
    ET.SubElement(world, "site", name=removed_marker(name), size="0.001", rgba="0 0 0 0", group="5")


def _unique_part_names(body: ET.Element, taken: set[str], instance: str) -> None:
    """Rename a prop's parts whose names are already taken, so a scene can hold several props of one kind.

    The builders name some parts by kind (``turkey_slice``, ``plate_region``, ...). The first prop of a kind keeps
    those names, which the sandwich checks read; a further instance (``turkey_2``) gets ``<name>__<instance>``.
    """
    for element in body.iter():
        name = element.get("name")
        if element is body or name is None:
            continue
        if name in taken:
            element.set("name", f"{name}__{instance}")
        taken.add(element.get("name"))


def add_sandwich_scene(scene: ET.Element, surface_height: float, config: dict, pour: bool = True) -> None:
    """Add the v1 sandwich proxies in GR1 world coordinates."""
    if config.get("proxy_version") != PROXY_VERSION:
        raise ValueError(f"Sandwich proxy version must be {PROXY_VERSION!r}")
    world = scene.find("worldbody")
    if world is None:
        raise ValueError("MJCF scene has no worldbody")
    option = scene.find("option")
    if option is None:
        option = ET.SubElement(scene, "option")
    option.set("cone", "elliptic")
    option.set("impratio", "10")
    if config.get("multiccd", False):
        flag = option.find("flag")
        if flag is None:
            flag = ET.SubElement(option, "flag")
        flag.set("multiccd", "enable")

    for geom in scene.iter("geom"):
        if geom.get("name") == "kitchen_hri_zone_shared_handover_zone":
            geom.set("rgba", "0 0 0 0")

    for name, spec in config["stations"].items():
        _station(world, name, spec, surface_height)
        _turn_about([world.find(f"body[@name='{PREFIX}{name}']")], spec["xy"], spec.get("yaw", 0.0))
    if config["cutting_board"].get("asset"):
        board = _model_board(scene, config["cutting_board"], surface_height)
    else:
        board = _cutting_board(world, config["cutting_board"], surface_height)
        _turn_about([board], config["cutting_board"]["xy"], config["cutting_board"].get("yaw", 0.0))
    if config["cutting_board"].get("removed"):
        _remove_from_play(world, "cutting_board", [board])
    else:
        cut_effect.mark_board(scene, board)

    builders = {
        "bread": _bread,
        "turkey_slice": _turkey,
        "pickle_slice": _pickle,
        "tomato": _tomato,
        "tomato_slice": _tomato_slice,
        "plate": _plate,
    }
    taken = {element.get("name") for element in scene.iter() if element.get("name")}
    for name, spec in config["objects"].items():
        if spec["kind"] in MODEL_KINDS and spec.get("asset"):
            body = _model_task_prop(scene, name, spec, surface_height)
            _unique_part_names(body, taken, name)
            if spec.get("removed"):
                _remove_from_play(world, name, [body])
            continue
        if spec["kind"] == "knife":
            knife = _knife_in_block(world, spec, surface_height)
            holder = world.find(f"body[@name='{PREFIX}knife_holder']")
            _turn_about([holder, knife], spec["xy"], spec.get("yaw", 0.0))
            if spec.get("removed"):
                _remove_from_play(world, name, [knife, holder])
            continue
        if spec["kind"] == "objaverse":
            source, low, high = objaverse_prop(name, spec)
            body = insert_objaverse_body(
                scene,
                source,
                PREFIX + name,
                objaverse_origin(
                    spec["xy"], spec.get("yaw", 0.0), low, high, float(spec.get("surface_z", surface_height))
                ),
                [np.cos(spec.get("yaw", 0) / 2), 0, 0, np.sin(spec.get("yaw", 0) / 2)],
                free=not spec.get("fixed", False),
            )
            add_toast_materials(scene, body, spec["asset"])
            add_spread(scene, body, spec, spec["asset"])
            cut_effect.mark(scene, body, spec["asset"])
            cut_effect.add_cut(scene, body, spec, low, high, surface_height)
            if pour and bottle_rgb(spec) is not None:
                centre = (np.asarray(low) + np.asarray(high)) / 2
                ET.SubElement(body, "site", name=PREFIX + name + "_spout", pos=_numbers([*centre[:2], high[2]]),
                              size="0.004", rgba="0 0 0 0")  # fmt: skip
            continue
        if spec["kind"] == "fixture":
            add_fixture(scene, name, spec, surface_height)
            continue
        z = (
            surface_height - PARK_DEPTH
            if spec.get("parked")
            else surface_height + (0.0 if spec.get("fixed") else 0.004)
        )
        body = ET.SubElement(
            world,
            "body",
            name=PREFIX + name,
            pos=_numbers([*spec["xy"], z]),
            quat=_numbers([np.cos(spec.get("yaw", 0) / 2), 0, 0, np.sin(spec.get("yaw", 0) / 2)]),
        )
        if not spec.get("fixed", False):
            ET.SubElement(body, "freejoint", name=PREFIX + name + "_free")
        if spec["kind"] == "condiment":
            _condiment(body, spec["color"])
        elif spec["kind"] == "food_slice":
            _food_slice(body, spec)
        else:
            builders[spec["kind"]](body)
            if spec.get("color"):
                _recolor(body, spec["color"], spec.get("top_color", spec["color"]))
        if spec.get("skin") == "roco" or spec["kind"] == "food_slice":
            _roco_skin(scene, body, spec)
        _unique_part_names(body, taken, name)
        _distribute_tree_mass(body, spec["mass"])
        if spec.get("parked"):
            park(body)
        elif spec.get("removed"):
            _remove_from_play(world, name, [body])
    for name, spec in config["objects"].items():
        if not spec.get("z") or spec.get("parked") or spec.get("removed"):
            continue
        bodies = [world.find(f"body[@name='{PREFIX}{name}']")]
        if spec["kind"] == "knife" and not spec.get("asset"):
            bodies.append(world.find(f"body[@name='{PREFIX}knife_holder']"))
        for body in bodies:
            if body is None:
                raise ValueError(f"objects.{name}: no body to raise by its z")
            body.set("pos", _numbers(np.fromstring(body.get("pos", "0 0 0"), sep=" ") + [0, 0, float(spec["z"])]))
    for name, spec in config["objects"].items():
        apply_pose(world, name, spec)
        if "contact_solref" in spec and not spec.get("removed") and not spec.get("parked"):
            solref = np.asarray(spec["contact_solref"], dtype=float)
            if solref.shape != (2,) or not np.all(np.isfinite(solref)) or np.any(solref <= 0):
                raise ValueError(f"objects.{name}.contact_solref must be [positive time constant, damping ratio]")
            body = world.find(f"body[@name='{PREFIX}{name}']")
            if body is None:
                raise ValueError(f"objects.{name}: no body for contact_solref")
            for geom in body.iter("geom"):
                if geom.get("contype", "1") != "0" or geom.get("conaffinity", "1") != "0":
                    geom.set("solref", _numbers(solref))
    if pour:
        for name, spec in config["objects"].items():
            if spec["kind"] == "condiment" and "pour" in spec and not spec.get("removed"):
                _pour_geoms(world, PREFIX + name, [*spec["xy"], surface_height + 0.15], spec["pour"]["color"])
            elif (rgb := bottle_rgb(spec)) is not None:
                _pour_geoms(world, PREFIX + name, [*spec["xy"], surface_height + 0.15], rgb, BOTTLE_DROPS, BOTTLE_BEADS)
    from cooke.kitchen.food_skin import active_skin, apply_food_skin

    skin = active_skin()
    skinned = apply_food_skin(scene, skin, config["objects"]) if skin else []
    objects = config["objects"].values()
    active = sum(
        not s.get("parked") and not s.get("removed") and s["kind"] not in ("objaverse", "fixture")
        for s in objects
    )
    added = sum(s["kind"] == "objaverse" for s in objects)
    fixtures = [f"{n} = {s['asset']}" for n, s in config["objects"].items() if s["kind"] == "fixture"]
    models = [
        f"{n} = {s['asset']}" for n, s in config["objects"].items() if s["kind"] in MODEL_KINDS and s.get("asset")
    ]
    if config["cutting_board"].get("asset"):
        models.append(f"cutting_board = {config['cutting_board']['asset']}")
    removed = [n for n, s in config["objects"].items() if s.get("removed")]
    removed += ["cutting_board"] if config["cutting_board"].get("removed") else []
    print(
        f"{config['name']} scene: {active} movable authored proxies ({PROXY_VERSION})"
        + (f" and {added} added Objaverse props" if added else "")
        + (f"; RoboCasa fixtures: {', '.join(fixtures)}" if fixtures else "")
        + (f"; task props built from Objaverse models: {', '.join(models)}" if models else "")
        + (f"; removed by the layout: {', '.join(removed)}" if removed else "")
        + (f"; food skin {skin} (visual only): {'; '.join(skinned)}" if skin else "")
        + "; physical task checks enabled."
    )


def _model_task_prop(scene: ET.Element, name: str, spec: dict, surface_height: float) -> ET.Element:
    """A task prop built from its layout ``asset`` (the knife without its block), optionally fixed, with
    the named parts its checks read; a parked prop (the tomato slice) is built out of play like the proxy."""
    source, low, high = objaverse_prop(name, spec)
    if spec["kind"] == "knife":
        name_blade(source)
    yaw = spec.get("yaw", 0.0)
    origin = objaverse_origin(spec["xy"], yaw, low, high, surface_height)
    if spec.get("fixed"):
        origin[2] -= 0.003
    if spec.get("parked"):
        origin[2] -= PARK_DEPTH + 0.004
    body = insert_objaverse_body(
        scene,
        source,
        PREFIX + name,
        origin,
        [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)],
        free=not spec.get("fixed", False),
    )
    add_toast_materials(scene, body, spec["asset"])
    add_spread(scene, body, spec, spec["asset"])
    if spec["kind"] == "condiment":
        centre = (np.asarray(low) + np.asarray(high)) / 2
        spout = PREFIX + name + "_spout"
        ET.SubElement(body, "site", name=spout, pos=_numbers([*centre[:2], high[2]]), size="0.004", rgba="0 0 0 0")
    if spec.get("parked"):
        park(body)
    if spec["kind"] == "plate":
        centre, size = (np.asarray(low) + np.asarray(high)) / 2, np.asarray(high) - np.asarray(low)
        half = max(0.03, 0.35 * float(min(size[:2])))
        bottom, top = float(low[2]) - 0.004, float(high[2]) + 0.036
        _site(body, PREFIX + "plate_region", "box", [half, half, (top - bottom) / 2], [*centre[:2], (top + bottom) / 2])
    return body


def name_blade(source: ET.Element) -> list[str]:
    """Name a knife model's blade collision hulls (the thin ones) ``knife_blade``, ``knife_blade_1``, ...; the cut
    counts contact between these and the tomato. Returns the names given."""
    import mujoco

    compiled = mujoco.MjModel.from_xml_string(ET.tostring(source, encoding="unicode"))
    data = mujoco.MjData(compiled)
    mujoco.mj_forward(compiled, data)
    geoms = list(source.find("worldbody").iter("geom"))
    thickness = {}
    for i, geom in enumerate(geoms):
        if geom.get("contype") != "1" or compiled.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = compiled.geom_dataid[i]
        start, count = compiled.mesh_vertadr[mesh], compiled.mesh_vertnum[mesh]
        points = compiled.mesh_vert[start : start + count] @ data.geom_xmat[i].reshape(3, 3).T
        thickness[i] = float((points.max(axis=0) - points.min(axis=0)).min())
    if not thickness:
        raise ValueError("A knife model needs collision meshes to find its blade")
    thickest = max(thickness.values())
    blade = [i for i, t in thickness.items() if t <= BLADE_THICKNESS_RATIO * thickest] or list(thickness)
    names = [KNIFE_BLADE_GEOM if k == 0 else f"{KNIFE_BLADE_GEOM}_{k}" for k in range(len(blade))]
    for i, geom_name in zip(blade, names):
        geoms[i].set("name", geom_name)
    return names


def apply_pose(world: ET.Element, name: str, spec: dict) -> None:
    """Put an object's body at its layout ``pose`` (scene_layout.py: the layout editor's full 3D placement, world frame),
    over what ``xy`` / ``yaw`` / ``z`` placed; a parked or removed prop stays where the builder parked it."""
    pose = spec.get("pose")
    if not pose or spec.get("parked") or spec.get("removed"):
        return
    body = world.find(f"body[@name='{PREFIX}{name}']")
    if body is None:
        raise ValueError(f"objects.{name}: no body to put at its pose")
    body.set("pos", _numbers(pose["pos"]))
    body.set("quat", _numbers(pose["quat"]))


def bottle_rgb(spec: dict):
    """The sauce rgb of an Objaverse sauce bottle in play (``BOTTLE_POURS``, or its ``pour.color``), else None."""
    from fnmatch import fnmatch

    pour = spec.get("pour")
    if spec.get("kind") != "objaverse" or pour is False or spec.get("removed") or spec.get("fixed"):
        return None
    if isinstance(pour, dict) and pour.get("color"):
        return tuple(float(v) for v in pour["color"][:3])
    asset = str(spec.get("asset") or "")
    rgb = next((rgb for pattern, rgb in BOTTLE_POURS.items() if fnmatch(asset, pattern)), None)
    if rgb is None and (pour_rgb := asset_meta(asset).get("pour_rgb")):
        rgb = tuple(float(v) for v in pour_rgb[:3])
    return rgb


def asset_meta(asset: str) -> dict:
    """The ``meta.json`` next to an asset's model.xml ({} without one or for an unknown asset). cooke_sandwich_v8's
    identical red bottles keep their content only here (``sauce``, ``pour_rgb``), not in their ids."""
    import json

    from cooke.kitchen.objaverse_objects import objaverse_model_path

    try:
        meta = objaverse_model_path(asset).with_name("meta.json")
    except (FileNotFoundError, KeyError, ValueError):
        return {}
    return json.loads(meta.read_text()) if meta.is_file() else {}


def objaverse_prop(name: str, spec: dict):
    """An added Objaverse prop (scene_layout.py): its prepared MJCF and collision bounds in its own frame."""
    from cooke.kitchen.objaverse_objects import prepare_objaverse_object

    rolling = spec.get("rolling")
    source, low, high = prepare_objaverse_object(
        spec["asset"], scale=float(spec.get("scale", 1.0)), mass=float(spec["mass"]), prefix=f"{PREFIX}{name}_",
        rolling=None if rolling is None else float(rolling),
    )
    if "friction" in spec:
        for geom in source.iter("geom"):
            if geom.get("contype") == "1":
                geom.set("friction", f"{float(spec['friction'])} .005 .0001")
                geom.set("priority", "1")
                geom.set("solmix", "0.001")
    return source, low, high


def floor_height(scene: ET.Element) -> float:
    """World height of the kitchen floor: the HRI kitchen wrapper's origin (hri_kitchen.add_hri_kitchen puts the
    kitchen's floor top at its z = 0); 0 without a kitchen."""
    kitchen = scene.find("worldbody/body[@name='hri_kitchen']")
    return float(kitchen.get("pos").split()[2]) if kitchen is not None else 0.0


def fixture_base_height(scene: ET.Element, spec: dict, surface_height: float) -> float:
    """What a fixture stands on: the worktop (``mount: counter``) or the floor (``mount: floor``); the default
    follows its category (robocasa_fixtures.default_mount)."""
    from cooke.kitchen.robocasa_fixtures import default_mount

    return floor_height(scene) if spec.get("mount", default_mount(spec["asset"])) == "floor" else surface_height


def add_fixture(scene: ET.Element, name: str, spec: dict, surface_height: float) -> ET.Element:
    """A layout's RoboCasa fixture (``kind: fixture``, scene_layout.py) as the fixed body ``prop_<name>``: its
    collision footprint centred at ``xy``, turned ``yaw``, its lowest point on the worktop or the floor; every named
    element ``prop_<name>_<original>`` and the category site ``prop_<name>_fixture_<category>``
    (robocasa_fixtures.py). Its joints keep their range; nothing drives them but contact."""
    from cooke.kitchen.robocasa_fixtures import (
        fixture_category,
        fixture_origin,
        insert_fixture_body,
        prepare_fixture,
    )

    source, low, high = prepare_fixture(spec["asset"], float(spec.get("scale", 1.0)), prefix=f"{PREFIX}{name}_")
    yaw = float(spec.get("yaw", 0.0))
    origin = fixture_origin(spec["xy"], yaw, low, high, fixture_base_height(scene, spec, surface_height))
    from cooke.kitchen.fixture_functions import decorate

    category = fixture_category(spec["asset"])
    body = insert_fixture_body(scene, source, PREFIX + name, origin, [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], category)
    decorate(category, body, f"{PREFIX}{name}_")
    return body


def objaverse_origin(xy, yaw, low, high, surface_height) -> np.ndarray:
    """Body origin that puts the object's collision footprint centre at ``xy`` and its lowest point 3 mm above the
    worktop, for a body turned ``yaw`` about +z (the footprint centre is off the origin in most assets)."""
    centre = (np.asarray(low[:2]) + np.asarray(high[:2])) / 2
    c, s = np.cos(yaw), np.sin(yaw)
    offset = np.array([c * centre[0] - s * centre[1], s * centre[0] + c * centre[1]])
    return np.array([*(np.asarray(xy, dtype=float) - offset), surface_height + 0.003 - low[2]])
