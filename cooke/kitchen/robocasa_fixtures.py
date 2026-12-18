"""RoboCasa fixtures (microwaves, toasters, stoves, sinks, fridges, ...) as fixed, articulated scene bodies.

A fixture is a RoboCasa ``fixtures/<category>/<instance>/model.xml``; the instance may be nested
(``blenders/Blender001/Blender001_Lid``, ``accessories/outlets/simple_white``). It is built *fixed* (no free
joint: an appliance standing on the worktop or the floor) but keeps its articulated joints (doors, knobs, levers,
buttons, racks) with their ranges, springs and friction; RoboCasa's motors are dropped, so only contact moves them.
The moving parts are gravity-compensated (like a counterbalanced oven door), joints without friction get some, and dry
friction uses a near-rigid constraint, so doors stay where they are left and still open with a light pull.

Naming contract (the scene layout's ``objects: {<name>: {kind: fixture, asset: <category>/<instance>, ...}}``; the
fixture functions in ``fixture_functions.py`` rely on it): with the scenario prefix ``prop_`` the fixture's body is
``prop_<name>`` and every named element of its MJCF (bodies, joints, geoms, sites, meshes, materials, textures,
default classes) is ``prop_<name>_<original name>``, e.g. ``prop_microwave_0_microjoint``; unnamed elements
stay unnamed. The root body carries an invisible site ``prop_<name>_fixture_<category>`` so a runtime can find the
fixtures and their category in a compiled model without the configuration (:func:`find_fixtures`).

Geometry: RoboCasa collision geoms (class ``collision*``, group 0, colliding) move to group 3 (hidden in every view,
like the kitchen's and the Objaverse props'); visual geoms keep group 1 and do not collide; ``region`` / ``spawn``
helper geoms and sites keep their names but never collide and are hidden (group 4 / 5, transparent). Only the
colliding geoms have mass.
"""

from copy import deepcopy
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from cooke.kitchen.kitchen_dependencies import robocasa_root

DEFAULT_FIXTURE_ROOT = robocasa_root() / "robocasa/models/assets/fixtures"
CUSTOM_PREFIX = "custom"
CUSTOM_FIXTURE_ROOT = Path(__file__).resolve().parents[2] / "assets" / "custom_objects"
FLOOR_CATEGORIES = {"fridges", "dishwashers", "stoves", "ovens", "counters"}
MOUNTS = ("counter", "floor")
FIXTURE_SITE = "fixture_"
FIXTURE_DEFAULTS = {"yaw": 0.0, "scale": 1.0}
PART_DENSITY = 300.0
MIN_FRICTIONLOSS = {int(mujoco.mjtJoint.mjJNT_HINGE): 0.02, int(mujoco.mjtJoint.mjJNT_SLIDE): 0.5}
MIN_DAMPING = 0.05
SOLREFFRICTION = ".002 1"
SOLIMPFRICTION = ".999 .9999 .001 .5 2"
HIDDEN_GEOM_GROUP, HIDDEN_SITE_GROUP = "4", "5"
_HELPER_CLASSES = ("region", "spawn", "spawns")
_NATURAL = re.compile(r"(\d+)")


def _natural(name: str):
    return [int(t) if t.isdigit() else t for t in _NATURAL.split(name)]


def custom_fixture_catalog() -> dict[str, list[str]]:
    """{``custom/<category>``: [instance, ...]} of the articulated models under assets/custom_objects (meta.json
    ``kind: Articulation``: the toasters adapted from RoboDojo)."""
    catalog: dict[str, list[str]] = {}
    for meta in sorted(CUSTOM_FIXTURE_ROOT.glob("*/*/meta.json")) if CUSTOM_FIXTURE_ROOT.is_dir() else ():
        try:
            articulated = json.loads(meta.read_text()).get("kind") == "Articulation"
        except (OSError, ValueError):
            articulated = False
        if articulated and (meta.parent / "model.xml").is_file():
            catalog.setdefault(f"{CUSTOM_PREFIX}/{meta.parent.parent.name}", []).append(meta.parent.name)
    return {category: sorted(catalog[category], key=_natural) for category in sorted(catalog)}


def fixture_catalog(root: Path = DEFAULT_FIXTURE_ROOT) -> dict[str, list[str]]:
    """{category: [instance, ...]} of the local RoboCasa fixtures: every folder under ``root`` holding a model.xml,
    its first path part the category and the rest the instance, at any depth (``blenders/Blender001``,
    ``blenders/Blender001/Blender001_Lid``, ``accessories/outlets/simple_white``); sorted naturally. With the default
    root, the custom articulated models follow as ``custom/<category>`` (custom_fixture_catalog)."""
    root = Path(root).expanduser()
    catalog: dict[str, list[str]] = {}
    for path in sorted(root.glob("*/**/model.xml")) if root.is_dir() else ():
        parts = path.parent.relative_to(root).parts
        if len(parts) >= 2:
            catalog.setdefault(parts[0], []).append("/".join(parts[1:]))
    catalog = {category: sorted(catalog[category], key=_natural) for category in sorted(catalog)}
    if root == DEFAULT_FIXTURE_ROOT:
        catalog.update(custom_fixture_catalog())
    return catalog


def fixture_model_path(asset: str, root: Path = DEFAULT_FIXTURE_ROOT) -> Path:
    """``<category>/<instance>`` (the instance may have several parts, e.g. ``blenders/Blender001/Blender001_Lid``)
    -> the fixture's model.xml under ``root``; ``custom/<category>/<instance>`` -> a model under assets/custom_objects
    (CUSTOM_FIXTURE_ROOT, e.g. ``custom/toaster/toaster_0``)."""
    parts = asset.split("/") if isinstance(asset, str) else []
    if len(parts) < 2 or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"A fixture asset is <category>/<instance>, e.g. microwaves/Microwave011 (got {asset!r})")
    if parts[0] == CUSTOM_PREFIX:
        if len(parts) != 3:
            raise ValueError(f"A custom fixture is custom/<category>/<instance> (got {asset!r})")
        path = CUSTOM_FIXTURE_ROOT / parts[1] / parts[2] / "model.xml"
        if not path.is_file():
            raise FileNotFoundError(f"Custom fixture not found: {asset} (no {path} in assets/custom_objects)")
        return path
    path = Path(root).expanduser() / Path(*parts) / "model.xml"
    if not path.is_file():
        raise FileNotFoundError(
            f"RoboCasa fixture not found: {asset} (no {path}); the kitchen setup downloads the fixtures "
            "(bash scripts/tools/setup_kitchen.sh)"
        )
    return path


def fixture_category(asset: str) -> str:
    """``microwaves/Microwave011`` -> microwaves; a custom fixture names its own category (``custom/toaster/...``
    -> toaster, singular, so RoboCasa's fixture functions keyed ``toasters`` leave it alone)."""
    parts = asset.split("/")
    return parts[1] if parts[0] == CUSTOM_PREFIX and len(parts) > 1 else parts[0]


def default_mount(asset_or_category: str) -> str:
    return "floor" if fixture_category(asset_or_category) in FLOOR_CATEGORIES else "counter"


def default_name(category: str) -> str:
    """Base of an editor-chosen fixture name: the category's singular (``microwaves`` -> ``microwave``)."""
    base = re.sub(r"[^a-z0-9_]", "_", category.lower()).strip("_") or "fixture"
    if base.endswith("ies"):
        base = base[:-3] + "y"
    elif base.endswith("s") and len(base) > 1:
        base = base[:-1]
    return base if base[0].isalpha() else "fixture_" + base


def _model_order(worldbody: ET.Element, tag: str) -> list[ET.Element]:
    """``tag`` elements in MuJoCo's id order: body by body (pre-order), each body's own children in file order."""
    return [child for body in (worldbody, *worldbody.iter("body")) for child in body.findall(tag)]


def _scaled(text: str, scale: float) -> str:
    return " ".join(repr(float(v) * scale) for v in text.split())


def _collision_bounds(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
    """Bounds of the colliding geoms in the model frame; of the visible ones for a purely visual fixture (the wall
    outlet and light switch have no collision geometry)."""
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    geoms = [g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
    geoms = geoms or [g for g in range(model.ngeom) if model.geom_group[g] <= 2 and model.geom_rgba[g, 3] > 0]
    if not geoms:
        raise ValueError("Fixture has no geometry")
    points = [
        (model.geom_aabb[g, :3] + signs * model.geom_aabb[g, 3:]) @ data.geom_xmat[g].reshape(3, 3).T
        + data.geom_xpos[g]
        for g in geoms
    ]
    vertices = np.concatenate(points)
    return vertices.min(axis=0), vertices.max(axis=0)


def prepare_fixture(
    asset: str, scale: float = 1.0, prefix: str = "", root: Path = DEFAULT_FIXTURE_ROOT
) -> tuple[ET.Element, np.ndarray, np.ndarray]:
    """Read, scale and namespace one RoboCasa fixture; return its MJCF root (``asset``, ``default``, ``worldbody``
    ready for :func:`insert_fixture_body`) and its collision bounds (low, high) in its own frame, joints at their
    reference (doors shut)."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Fixture scale must be finite and positive")
    path = fixture_model_path(asset, root)
    source = ET.parse(path).getroot()
    if source.find("include") is not None:
        raise ValueError(f"Fixture must be a self-contained RoboCasa MJCF: {path}")
    compiler = source.find("compiler")
    if compiler is not None and (compiler.get("angle", "degree") != "radian" or set(compiler.attrib) - {"angle"}):
        raise ValueError(f"Fixture compiler settings other than angle=radian are not supported: {path}")
    excludes = [deepcopy(e) for section in source.findall("contact") for e in section.findall("exclude")]
    for tag in ("option", "compiler", "size", "actuator", "sensor", "tendon", "equality", "contact", "keyframe"):
        for section in list(source.findall(tag)):
            source.remove(section)
    if excludes:
        ET.SubElement(source, "contact").extend(excludes)
    source.insert(0, ET.Element("compiler", angle="radian"))
    if source.find("worldbody") is None or source.find("asset") is None:
        raise ValueError(f"Missing fixture geometry or assets: {path}")
    for node in source.iter():
        for attr in ("file",):
            if node.get(attr):
                node.set(attr, str((path.parent / node.get(attr)).resolve()))
        if node.tag == "freejoint":
            raise ValueError(f"A fixture has no free joints: {path}")
    if scale != 1.0:
        for node in source.iter():
            if node.tag in ("body", "geom", "site", "joint", "inertial") and node.get("pos"):
                node.set("pos", _scaled(node.get("pos"), scale))
            if node.tag in ("geom", "site"):
                for attr in ("size", "fromto"):
                    if node.get(attr):
                        node.set(attr, _scaled(node.get(attr), scale))
            if node.tag == "joint" and node.get("type") == "slide":
                for attr in ("range", "springref", "ref"):
                    if node.get(attr):
                        node.set(attr, _scaled(node.get(attr), scale))
            if node.tag == "mesh":
                node.set("scale", _scaled(node.get("scale", "1 1 1"), scale))
            if node.tag == "inertial":
                node.set("mass", repr(float(node.get("mass", "0")) * scale**3))
                for attr in ("diaginertia", "fullinertia"):
                    if node.get(attr):
                        node.set(attr, " ".join(repr(float(v) * scale**5) for v in node.get(attr).split()))
    compiled = mujoco.MjModel.from_xml_string(ET.tostring(source, encoding="unicode"))
    geoms = _model_order(source.find("worldbody"), "geom")
    if len(geoms) != compiled.ngeom:
        raise ValueError(f"Unexpected geometry in {path}")
    for geom, g in zip(geoms, range(compiled.ngeom)):
        collision = bool(compiled.geom_contype[g] or compiled.geom_conaffinity[g])
        helper = geom.get("class") in _HELPER_CLASSES or (not collision and compiled.geom_group[g] == 0)
        geom.attrib.pop("mass", None)
        if collision:
            geom.set("group", "3")
            geom.set("density", repr(PART_DENSITY))
        else:
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
            geom.set("density", "0")
            if helper:
                geom.set("group", HIDDEN_GEOM_GROUP)
                geom.set("rgba", "0 0 0 0")
                geom.attrib.pop("material", None)
    for site in source.find("worldbody").iter("site"):
        if site.get("class") in _HELPER_CLASSES or not site.get("name"):
            site.set("group", HIDDEN_SITE_GROUP)
            site.set("rgba", "0 0 0 0")
    physical = mujoco.MjModel.from_xml_string(ET.tostring(source, encoding="unicode"))
    bodies = [None, *source.find("worldbody").iter("body")]
    for b in range(1, physical.nbody):
        if physical.body_jntnum[b] and physical.body_mass[b] < 1e-3:
            body = bodies[b]
            for old in body.findall("inertial"):
                body.remove(old)
            inertial = ET.Element("inertial", pos="0 0 0", mass="0.02", diaginertia="2e-5 2e-5 2e-5")
            body.insert(0, inertial)
    physical = mujoco.MjModel.from_xml_string(ET.tostring(source, encoding="unicode"))
    for b in range(1, physical.nbody):
        if physical.body_weldid[b] != 0:
            bodies[b].set("gravcomp", "1")
    joints = _model_order(source.find("worldbody"), "joint")
    for joint, j in zip(joints, range(physical.njnt)):
        kind = int(physical.jnt_type[j])
        dof = physical.jnt_dofadr[j]
        friction = max(float(physical.dof_frictionloss[dof]), MIN_FRICTIONLOSS.get(kind, 0.02))
        if kind == int(mujoco.mjtJoint.mjJNT_HINGE) and physical.jnt_stiffness[j] > 0:
            low, high = physical.jnt_range[j] if physical.jnt_limited[j] else (-np.pi, np.pi)
            reference = physical.qpos_spring[physical.jnt_qposadr[j]]
            if physical.jnt_stiffness[j] * max(abs(low - reference), abs(high - reference)) >= friction:
                joint.set("stiffness", "0")
        joint.set("frictionloss", f"{friction:.4g}")
        joint.set("damping", f"{max(float(physical.dof_damping[dof]), MIN_DAMPING):.4g}")
        joint.set("solreffriction", SOLREFFRICTION)
        joint.set("solimpfriction", SOLIMPFRICTION)
    final = mujoco.MjModel.from_xml_string(ET.tostring(source, encoding="unicode"))
    data = mujoco.MjData(final)
    mujoco.mj_forward(final, data)
    low, high = _collision_bounds(final, data)
    if prefix:
        for node in source.iter():
            for attr in ("name", "class", "childclass", "mesh", "material", "texture", "body1", "body2"):
                if node.get(attr):
                    node.set(attr, prefix + node.get(attr))
    return source, low, high


def insert_fixture_body(
    scene: ET.Element, source: ET.Element, body_name: str, origin, quat=(1.0, 0.0, 0.0, 0.0), category: str = ""
) -> ET.Element:
    """Append a prepared fixture to ``scene`` as the fixed world body ``body_name`` at ``origin`` / ``quat``, with
    the invisible category site ``<body_name>_fixture_<category>``; return the body."""
    world, asset, defaults = scene.find("worldbody"), scene.find("asset"), scene.find("default")
    if asset is None:
        asset = ET.SubElement(scene, "asset")
    if defaults is None and source.find("default") is not None:
        defaults = ET.SubElement(scene, "default")
    asset.extend(deepcopy(list(source.find("asset"))))
    if source.find("default") is not None:
        defaults.extend(deepcopy(list(source.find("default"))))
    body = ET.SubElement(
        world,
        "body",
        name=body_name,
        pos=" ".join(repr(float(v)) for v in origin),
        quat=" ".join(repr(float(v)) for v in quat),
    )
    if category:
        ET.SubElement(
            body, "site", name=f"{body_name}_{FIXTURE_SITE}{category}", size="0.005", rgba="0 0 0 0", group="5"
        )
    body.extend(deepcopy(list(source.find("worldbody"))))
    if source.find("contact") is not None:
        contact = scene.find("contact")
        if contact is None:
            contact = ET.SubElement(scene, "contact")
        contact.extend(deepcopy(list(source.find("contact"))))
    return body


def fixture_origin(xy, yaw: float, low, high, base_height: float) -> np.ndarray:
    """Body origin that puts the fixture's collision footprint centre at ``xy`` and its lowest point 1 mm above
    ``base_height`` (the worktop or the floor), for a body turned ``yaw`` about +z. A fixed body does not settle."""
    centre = (np.asarray(low[:2], float) + np.asarray(high[:2], float)) / 2
    c, s = np.cos(yaw), np.sin(yaw)
    offset = np.array([c * centre[0] - s * centre[1], s * centre[0] + c * centre[1]])
    return np.array([*(np.asarray(xy, dtype=float) - offset), base_height + 0.001 - float(low[2])])


def find_fixtures(model: mujoco.MjModel, prefix: str = "prop_") -> dict[str, tuple[str, int]]:
    """{fixture name: (category, root body id)} of the fixtures built into a compiled model, from their category
    sites (``<prefix><name>_fixture_<category>``); a fixture's elements are ``<prefix><name>_<original name>``."""
    found = {}
    for s in range(model.nsite):
        name = model.site(s).name
        if not name.startswith(prefix) or f"_{FIXTURE_SITE}" not in name:
            continue
        body = int(model.site_bodyid[s])
        body_name = model.body(body).name
        tail = name[len(body_name) + 1 :] if name.startswith(body_name + "_") else ""
        if tail.startswith(FIXTURE_SITE) and body_name.startswith(prefix):
            found[body_name[len(prefix) :]] = (tail[len(FIXTURE_SITE) :], body)
    return found
