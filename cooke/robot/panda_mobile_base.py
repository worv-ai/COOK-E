"""Import RoboCasa/robosuite's Omron base without importing its runtime stack."""

from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

MOBILE_JOINTS = tuple(
    f"panda_mobile_joint_{name}" for name in ("mobile_forward", "mobile_side", "mobile_yaw", "torso_height")
)


def resolve_mobile_model(layout: Path, python: Path | None = None) -> Path:
    """Find the Omron asset in this environment or the kitchen compiler's environment."""
    from cooke.kitchen.kitchen_dependencies import kitchen_python

    result = subprocess.run(
        [
            str(kitchen_python(python)),
            "-c",
            "import importlib.util; s=importlib.util.find_spec('robosuite'); print(s.origin if s else '')",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if result.returncode or not result.stdout.strip():
        raise FileNotFoundError(
            "Cannot find robosuite's Omron model; install requirements/benchmark.txt or set --panda-mobile-model"
        )
    root = Path(result.stdout.strip()).parent
    return root / "models/assets/bases/omron_mobile_base.xml"


def add_mobile_base(
    scene: ET.Element, kitchen: ET.Element, pose: np.ndarray, floor_z: float, model_path: Path
) -> tuple[ET.Element, dict[str, float]]:
    """Return the moving arm mount and home targets (metres/radians).

    Retain Omron's planar x/y/yaw joints, telescoping lift, meshes, and collision
    geometry. Position servos accept the host teleop's joint-target interface;
    SpaceMouse velocity commands are integrated with contact and tracking guards.
    """
    model_path = Path(model_path).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Omron base missing: {model_path}; set --panda-mobile-model")
    source = ET.parse(model_path).getroot()
    lift = float(pose[2] - floor_z - 0.7)
    if not np.isfinite(lift) or not -1e-6 <= lift <= 0.34:
        raise ValueError("Mobile Panda arm mount must be 0.70–1.04 m above the kitchen floor")
    lift = float(np.clip(lift, 0, 0.34))
    for mesh in source.findall("asset/mesh"):
        mesh.set("file", str((model_path.parent / mesh.get("file")).resolve()))
    for node in source.iter():
        for attr in ("name", "mesh", "material", "joint"):
            if node.get(attr):
                node.set(attr, "panda_mobile_" + node.get(attr))
    base = source.find('worldbody/body[@name="panda_mobile_base"]')
    support = source.find('.//body[@name="panda_mobile_support"]')
    if base is None or support is None or {j.get("name") for j in base.iter("joint")} != set(MOBILE_JOINTS):
        raise ValueError("--panda-mobile-model must be robosuite's omron_mobile_base.xml")
    base.set("pos", f"{pose[0]} {pose[1]} {floor_z}")
    base.set("quat", f"{np.cos(pose[3] / 2)} 0 0 {np.sin(pose[3] / 2)}")
    defaults = scene.find("default")
    ET.SubElement(defaults, "default", {"class": "panda_mobile_defaults"})
    base.set("childclass", "panda_mobile_defaults")
    for geom in base.iter("geom"):
        if geom.get("group", "0") == "1":
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
            geom.set("density", "0")
        else:
            geom.set("group", "3")
    for joint in base.iter("joint"):
        joint.set("frictionloss", "0")
        joint.set("damping", "10")
    scene.find("asset").extend(list(source.find("asset")))
    kitchen.append(base)
    pedestal = kitchen.find('body[@name="kitchen_pedestal_robot_station_main"]')
    if pedestal is not None:
        kitchen.remove(pedestal)
    mount = ET.SubElement(support, "body", name="panda_base")
    for i, name in enumerate(MOBILE_JOINTS):
        attributes = dict(name=name, joint=name, kp="5000", kv="500", forcelimited="true", forcerange="-600 600")
        if i == 3:
            attributes.update(kp="100000", kv="2000", ctrlrange="0 .34", ctrllimited="true", forcerange="-2000 2000")
        ET.SubElement(scene.find("actuator"), "position", attributes)
    return mount, dict(zip(MOBILE_JOINTS, (0.0, 0.0, 0.0, lift)))
