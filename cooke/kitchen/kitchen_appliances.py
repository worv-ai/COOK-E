"""Attach fixed, textured RoboCasa appliances to unused counter space."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

APPLIANCES = (
    ("toaster", "toasters/Toaster033", 0.19),
    ("coffee_machine", "coffee_machines/CoffeeMachine036", 0.34),
    ("electric_kettle", "electric_kettles/ElectricKettle003", 0.235),
)


def collision_bounds(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """Bound physical geometry in model coordinates, including rotated primitives."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    signs = np.array(np.meshgrid(*[[-1, 1]] * 3)).T.reshape(-1, 3)
    points = []
    for i in range(model.ngeom):
        if not (model.geom_contype[i] or model.geom_conaffinity[i]):
            continue
        center, half = model.geom_aabb[i, :3], model.geom_aabb[i, 3:]
        points.append((center + signs * half) @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i])
    if not points:
        raise ValueError("Appliance model has no collision geometry")
    vertices = np.concatenate(points)
    return vertices.min(axis=0), vertices.max(axis=0)


def _load_fixed_appliance(path: Path, name: str, height: float) -> tuple[ET.Element, np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Appliance asset missing: {path}; set --fixture-root or use --no-kitchen-appliances")
    source = ET.parse(path).getroot()
    for node in source.iter():
        if node.get("file"):
            node.set("file", str((path.parent / node.get("file")).resolve()))
        for child in list(node):
            if child.tag in ("joint", "freejoint", "inertial", "site"):
                node.remove(child)
    for tag in ("actuator", "sensor", "tendon", "equality", "keyframe", "contact"):
        for section in list(source.findall(tag)):
            source.remove(section)
    model = mujoco.MjModel.from_xml_string(ET.tostring(source, encoding="unicode"))
    low, high = collision_bounds(model)
    scale = height / (high[2] - low[2])
    for node in source.iter():
        if node.tag in ("body", "geom"):
            for attr in ("pos", "size", "fromto"):
                if node.get(attr):
                    node.set(attr, " ".join(str(float(v) * scale) for v in node.get(attr).split()))
        if node.tag == "mesh":
            node.set("scale", " ".join(str(float(v) * scale) for v in node.get("scale", "1 1 1").split()))
    for i, geom in enumerate(source.find("worldbody").iter("geom")):
        geom.set("group", "3" if model.geom_group[i] == 0 else str(model.geom_group[i]))
    model = mujoco.MjModel.from_xml_string(ET.tostring(source, encoding="unicode"))
    low, high = collision_bounds(model)
    with TemporaryDirectory(prefix="kitchen_appliance_") as temp:
        canonical = Path(temp) / "model.xml"
        mujoco.mj_saveLastXML(str(canonical), model)
        source = ET.parse(canonical).getroot()
    prefix = f"appliance_{name}_"
    for node in source.iter():
        for attr in ("name", "class", "childclass", "mesh", "material", "texture"):
            if node.get(attr):
                node.set(attr, prefix + node.get(attr))
    return source, low, high


def add_counter_appliances(
    scene: ET.Element,
    kitchen_body: ET.Element,
    counter: dict,
    fixture_root: Path,
    reserved_world_positions: list[np.ndarray],
) -> None:
    """Place three fixed appliances on the counter, clear of object spawn areas.

    Counter metadata and reserved positions use the original kitchen world frame.
    Attach under the existing kitchen transform so placement follows GR1's pose.
    """
    center, size = np.asarray(counter["pos"]), np.asarray(counter["size"])
    quat = np.asarray(counter["quat_wxyz"], dtype=float)
    quat /= np.linalg.norm(quat)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quat)
    rotation = rotation.reshape(3, 3)
    occupied = [(rotation.T @ (p - center))[:2] for p in reserved_world_positions]
    occupied = [(p, np.array([0.18, 0.18])) for p in occupied]
    for name, asset, height in APPLIANCES:
        source, low, high = _load_fixed_appliance(Path(fixture_root).expanduser() / asset / "model.xml", name, height)
        half = (high[:2] - low[:2]) / 2
        y = size[1] / 2 - half[1] - 0.10
        chosen = None
        if 2 * half[1] + 0.20 <= size[1]:
            for x in np.arange(-size[0] / 2 + half[0] + 0.10, size[0] / 2 - half[0] - 0.10, 0.06):
                candidate = np.array([x, y])
                if all(np.any(np.abs(candidate - p) >= half + extent + 0.10) for p, extent in occupied):
                    chosen = candidate
                    break
        if chosen is None:
            raise ValueError(f"No free counter space for {name}; select another counter or use --no-kitchen-appliances")
        occupied.append((chosen, half))
        offset = np.r_[chosen - (low[:2] + high[:2]) / 2, size[2] / 2 + 0.001 - low[2]]
        position = center + rotation @ offset
        prefix = f"appliance_{name}"
        defaults = source.find("default")
        defaults.set("class", prefix + "_defaults")
        scene.find("default").append(deepcopy(defaults))
        scene.find("asset").extend(deepcopy(list(source.find("asset"))))
        body = ET.SubElement(
            kitchen_body,
            "body",
            name=prefix,
            childclass=prefix + "_defaults",
            pos=" ".join(map(str, position)),
            quat=" ".join(map(str, quat)),
        )
        body.extend(deepcopy(list(source.find("worldbody"))))
        print(f"Appliance: {name}, {asset}, fixed on {counter['name']} at kitchen XY {np.round(position[:2], 3)}")
