"""Visual "food skin" for the sandwich proxies (harness v4.12): RoboCasa food models drawn
over the authored physical proxies, which keep every collision shape, mass, inertia, friction, size and body frame.

``scene.food_skin: lightwheel_v1`` in a SideBySide harness file names one entry of :data:`SKINS`. A skin adds, to each
listed proxy body, visual-only mesh geoms (no contacts, zero density, group 1: drawn by MuJoCo cameras, the Isaac
export and Viser) carrying the model's mesh and texture, scaled (non-uniformly) so each layer's bounding box fills the
proxy's own box exactly: the food never looks smaller or larger than what the fingers touch. The proxy's own geoms are
hidden from every renderer without changing their physics: collision geoms move to group 3 (where the Objaverse
loader keeps collision hulls; every collision-group filter in the code base accepts 0 and 3), the proxy's visual-only
decorations (contype 0: bread faces, sesame seeds, pickle and tomato flesh discs, tomato calyx) to group 4.

The skin is applied only while a :func:`food_skin` context is active, and the SideBySide runner opens it only around
the build of the camera RENDER model (``SideBySideCameras``' human-textured copy, also what the Isaac live renderer
exports), never around the physics model: the observer reads a prop's extent from all of its geoms
(``hotdog_runtime._root_geoms``), so skin geoms in the physics model could move executor waypoints. Physics, the
recorded ``model.mjb`` and every past run are therefore unchanged by construction. The render model must keep the
physics model's nq / nv / nbody / neq (``SideBySideCameras`` checks): a skin adds geoms and assets only, no bodies.

Variant ids are fixed per skin (same for every model and episode; nothing is sampled). Assets: RoboCasa (Nasiriany et
al. 2024) object libraries, CC BY 4.0: Lightwheel food models and one RoboCasa AI-generated tomato; attribution in
paper/SideBySide/notes.md (release credits).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import xml.etree.ElementTree as ET

import numpy as np

from cooke.kitchen.kitchen_scene import PREFIX, _numbers

SKIN_VERSION = "sandwich-food-skin-v1"
VISUAL_GROUP, HIDDEN_COLLISION_GROUP, HIDDEN_DECOR_GROUP = "1", "3", "4"


@dataclass(frozen=True)
class Layer:
    """One food model fitted into an axis-aligned box of the item body's frame (centre and half extents, metres),
    after a turn ``yaw`` (radians, a multiple of pi/2) about the body's z axis. ``tint`` (RGBA) replaces the model
    material's rgba, which both MuJoCo and the Isaac export multiply into the texture (None: the model's own)."""

    asset: str
    centre: tuple[float, float, float]
    half: tuple[float, float, float]
    yaw: float = 0.0
    tint: tuple[float, float, float, float] | None = None


def _proxy_boxes():
    """The proxies' own boxes (kitchen.props constants; items rest on their body origin)."""
    from cooke.kitchen import props as sp

    bread = ((0.0, 0.0, sp.BREAD_HALF[2]), tuple(sp.BREAD_HALF))
    turkey = ((0.0, 0.0, sp.TURKEY_HALF[2]), tuple(sp.TURKEY_HALF))
    r, h = sp.PICKLE_RADIUS, sp.PICKLE_HALF_HEIGHT
    chips = [((x, 0.0, h), (r, r, h)) for x in (-sp.PICKLE_PITCH, 0.0, sp.PICKLE_PITCH)]
    rs, hs = sp.TOMATO_SLICE_RADIUS, sp.TOMATO_SLICE_HALF_HEIGHT
    tomato_slice = ((0.0, 0.0, hs), (rs, rs, hs))
    rx, ry, rz = sp.TOMATO_RADII
    tomato = ((0.0, 0.0, rz), (rx, ry, rz))
    return bread, turkey, chips, tomato_slice, tomato


TURKEY_TINT = (0.98, 0.76, 0.72, 1.0)
PICKLE_TINT = (0.58, 0.84, 0.40, 1.0)


def _lightwheel_v1() -> dict[str, tuple[Layer, ...]]:
    bread, turkey, chips, tomato_slice, tomato = _proxy_boxes()
    lw = "lightwheel/"
    return {
        "bread": (Layer(lw + "sandwich_bread/SandwichBread001", *bread),),
        "bread_top": (Layer(lw + "sandwich_bread/SandwichBread004", *bread),),
        "turkey": (Layer(lw + "turkey_slice/TurkeySlice010", *turkey, tint=TURKEY_TINT),),
        "pickle": tuple(
            Layer(lw + "pickle_slice/PickleSlice012", *chip, yaw=k * np.pi / 2, tint=PICKLE_TINT)
            for k, chip in enumerate(chips)
        ),
        "tomato_slice": (Layer(lw + "tomato_slice/TomatoSlice001", *tomato_slice),),
        "tomato": (Layer("aigen/tomato/tomato_3", *tomato),),
    }


SKINS = {"lightwheel_v1": _lightwheel_v1}
OFF = (None, False, "off", "none")

_active: list[str | None] = [None]


def check_skin(name) -> str | None:
    """The skin name a harness value selects (None: off); raises on an unknown name."""
    if name in OFF:
        return None
    if name not in SKINS:
        raise ValueError(f"scene.food_skin must be one of {sorted(SKINS)} or off, not {name!r}")
    return str(name)


@contextmanager
def food_skin(name):
    """Scene builds inside this context (``add_sandwich_scene``) carry skin ``name`` (None / "off": no skin)."""
    name = check_skin(name)
    previous = _active[0]
    _active[0] = name
    try:
        yield name
    finally:
        _active[0] = previous


def active_skin() -> str | None:
    return _active[0]


def skin_layers(name: str) -> dict[str, tuple[Layer, ...]]:
    return SKINS[check_skin(name)]()


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _visual_parts(asset: str, prefix: str):
    """(asset elements, [(mesh element, material name)]) of a prepared model's textured visual meshes."""
    from cooke.kitchen.objaverse_objects import prepare_objaverse_object

    source, _, _ = prepare_objaverse_object(asset, prefix=prefix)
    assets = {(el.tag, el.get("name")): el for el in source.find("asset")}
    parts = []
    for body in source.find("worldbody").iter("body"):
        if any(body.get(k) not in (None, "0 0 0", "1 0 0 0") for k in ("pos", "quat")) or body.get("euler"):
            raise ValueError(f"{asset}: visual meshes under a moved body are not supported")
    for geom in source.find("worldbody").iter("geom"):
        if geom.get("contype") != "0" or not geom.get("mesh") or not geom.get("material"):
            continue
        if geom.get("rgba", "1").split()[-1] in ("0", "0.0"):
            continue
        if any(geom.get(k) for k in ("pos", "quat", "euler", "axisangle")):
            raise ValueError(f"{asset}: a visual mesh with its own geom frame is not supported")
        mesh = assets[("mesh", geom.get("mesh"))]
        if mesh.get("refpos") or mesh.get("refquat", "1 0 0 0").split() not in (
            ["1", "0", "0", "0"],
            ["1.0", "0.0", "0.0", "0.0"],
        ):
            raise ValueError(f"{asset}: a mesh with refpos / refquat is not supported")
        parts.append((mesh, geom.get("material")))
    if not parts:
        raise ValueError(f"{asset} has no textured visual mesh")
    used = {("mesh", mesh.get("name")) for mesh, _ in parts}
    for _, material in parts:
        used.add(("material", material))
        texture = assets[("material", material)].get("texture")
        if texture:
            used.add(("texture", texture))
    order = {"texture": 0, "material": 1, "mesh": 2}
    return [assets[k] for k in sorted(used, key=lambda k: (order[k[0]], k[1]))], parts


def _bounds(meshes, scales, yaw: float) -> tuple[np.ndarray, np.ndarray]:
    """Body-frame bounds of the meshes drawn with the given scale attributes, turned ``yaw``."""
    import mujoco

    root = ET.Element("mujoco")
    asset = ET.SubElement(root, "asset")
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name="b")
    for k, (mesh, scale) in enumerate(zip(meshes, scales)):
        ET.SubElement(asset, "mesh", name=f"m{k}", file=mesh.get("file"), scale=_numbers(scale))
        ET.SubElement(body, "geom", type="mesh", mesh=f"m{k}", quat=_numbers(_yaw_quat(yaw)), density="0",
                      contype="0", conaffinity="0")  # fmt: skip
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    points = []
    for g in range(model.ngeom):
        m = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[m] : model.mesh_vertadr[m] + model.mesh_vertnum[m]]
        points.append(v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
    points = np.concatenate(points)
    return points.min(axis=0), points.max(axis=0)


def fit_layer(layer: Layer, prefix: str):
    """(asset elements, geom attribute dicts) that draw ``layer`` filling its box exactly."""
    quarter = layer.yaw / (np.pi / 2)
    if abs(quarter - round(quarter)) > 1e-9:
        raise ValueError("a layer's yaw must be a multiple of pi/2 (the fit scales along the body axes)")
    swap = int(round(quarter)) % 2 == 1
    assets, parts = _visual_parts(layer.asset, prefix)
    base = [np.array([float(v) for v in mesh.get("scale", "1 1 1").split()]) for mesh, _ in parts]
    low, high = _bounds([m for m, _ in parts], base, layer.yaw)
    factor = 2 * np.asarray(layer.half) / (high - low)
    if swap:
        factor = factor[[1, 0, 2]]
    scales = [b * factor for b in base]
    low, high = _bounds([m for m, _ in parts], scales, layer.yaw)
    offset = np.asarray(layer.centre) - (low + high) / 2
    for (mesh, _), scale in zip(parts, scales):
        mesh.set("scale", _numbers(scale))
    if layer.tint is not None:
        for element in assets:
            if element.tag == "material":
                element.set("rgba", _numbers(layer.tint))
    geoms = [
        dict(
            type="mesh",
            mesh=mesh.get("name"),
            material=material,
            pos=_numbers(offset),
            quat=_numbers(_yaw_quat(layer.yaw)),
            contype="0",
            conaffinity="0",
            density="0",
            group=VISUAL_GROUP,
        )
        for mesh, material in parts
    ]
    return assets, geoms


def hide_proxy(body: ET.Element) -> None:
    """Hide a proxy's own geoms from every renderer (groups > 2); contacts, masses and sizes stay as authored."""
    for geom in body.findall("geom"):
        collision = geom.get("contype", "1") != "0" or geom.get("conaffinity", "1") != "0"
        geom.set("group", HIDDEN_COLLISION_GROUP if collision else HIDDEN_DECOR_GROUP)


def apply_food_skin(scene: ET.Element, name: str, objects: dict | None = None) -> list[str]:
    """Dress the proxy bodies of ``scene`` in skin ``name``; returns ``item = asset`` lines. Items absent from the scene
    or built from a layout ``asset:`` model (``objects[item]["asset"]``) are left as they are."""
    world, asset_root = scene.find("worldbody"), scene.find("asset")
    if asset_root is None:
        asset_root = ET.SubElement(scene, "asset")
    done = []
    for item, layers in skin_layers(name).items():
        if (objects or {}).get(item, {}).get("asset"):
            continue
        body = world.find(f"body[@name='{PREFIX}{item}']")
        if body is None:
            continue
        hide_proxy(body)
        for k, layer in enumerate(layers):
            assets, geoms = fit_layer(layer, prefix=f"food_skin_{item}_{k}_")
            asset_root.extend(assets)
            for j, attributes in enumerate(geoms):
                ET.SubElement(body, "geom", name=f"{PREFIX}{item}_skin_{k}_{j}", **attributes)
        done.append(f"{item} = " + ", ".join(sorted({layer.asset for layer in layers})))
    return done
