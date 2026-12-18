"""Mount an articulated Menagerie Panda at the kitchen's robot station.

The external model and meshes remain in their Apache-2.0-licensed checkout.
Arm drives retain their source gains; finger drives accept metres, matching the
teleop controller's joint-position actuator interface.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from cooke.kitchen.kitchen_dependencies import panda_model

DEFAULT_PANDA_MODEL = panda_model()
PANDA_HOME = dict(
    zip(
        [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"],
        [0.0, 0.35, 0.0, -1.65, 0.0, 2.0, np.pi / 4, 0.04, 0.04],
    )
)


def add_kitchen_panda(
    scene: ET.Element,
    layout: Path,
    model_path: Path = DEFAULT_PANDA_MODEL,
    island_depth: float | None = None,
    *,
    mobile_model: Path | None = None,
) -> dict[str, float]:
    """Return home joint targets after adding Panda under the kitchen transform.

    ``robot_base_pose`` is [x, y, z, yaw] in kitchen-world metres/radians.
    The arm's ``panda_base`` frame uses +x forward and MuJoCo wxyz quaternions;
    supplying ``mobile_model`` attaches it to the Omron lift instead of a pedestal.
    """
    kitchen = scene.find('.//body[@name="hri_kitchen"]')
    if kitchen is None:
        raise ValueError("--kitchen-panda requires --kitchen-layout")
    from cooke.kitchen.hri_kitchen import kitchen_metadata

    metadata = kitchen_metadata(layout)
    if island_depth is not None:
        from cooke.kitchen.hri_kitchen import compact_island_layout

        _, metadata = compact_island_layout(Path(layout), island_depth)
    pose = np.asarray(metadata.get("robot_base_pose", []), dtype=float)
    if pose.shape != (4,) or not np.isfinite(pose).all():
        raise ValueError("Panda placement requires a finite robot_base_pose [x, y, z, yaw] in the kitchen layout")
    model_path = Path(model_path).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Panda model absent: {model_path}. Set --panda-model to Menagerie's franka_emika_panda/panda.xml"
        )
    source = ET.parse(model_path).getroot()
    compiler = source.find("compiler")
    if compiler is None or compiler.get("angle") != "radian":
        raise ValueError("--panda-model must use the Menagerie Panda MJCF with angles in radians")
    mesh_directory = model_path.parent / compiler.get("meshdir", "")
    for mesh in source.findall("asset/mesh"):
        mesh.set("name", mesh.get("name") or Path(mesh.get("file")).stem)
        mesh.set("file", str((mesh_directory / mesh.get("file")).resolve()))
    for node in source.iter():
        for attr in ("name", "class", "childclass", "mesh", "material", "joint", "joint1", "joint2", "body1", "body2"):
            if node.get(attr):
                node.set(attr, "panda_" + node.get(attr))
    for section_name in ("asset", "default", "contact", "equality"):
        section = scene.find(section_name)
        if section is None:
            section = ET.SubElement(scene, section_name)
        section.extend(list(source.find(section_name)))
    home = PANDA_HOME.copy()
    if mobile_model is not None:
        from cooke.robot.panda_mobile_base import add_mobile_base

        floor_z = float(metadata.get("human_pose", [0, 0, 0, 0])[2])
        mount, base_home = add_mobile_base(scene, kitchen, pose, floor_z, mobile_model)
        home.update(base_home)
    else:
        mount = ET.SubElement(
            kitchen,
            "body",
            name="panda_base",
            pos=" ".join(map(str, pose[:3])),
            quat=f"{np.cos(pose[3] / 2)} 0 0 {np.sin(pose[3] / 2)}",
        )
    mount.extend(list(source.find("worldbody")))
    actuators = scene.find("actuator")
    for actuator in source.find("actuator"):
        if actuator.get("joint"):
            actuators.append(actuator)
    for name in ("panda_finger_joint1", "panda_finger_joint2"):
        ET.SubElement(
            actuators,
            "position",
            name=name,
            joint=name,
            kp="100",
            kv="10",
            ctrlrange="0 .04",
            ctrllimited="true",
            forcerange="-50 50",
            forcelimited="true",
        )
    print(f"Panda mounted at kitchen pose {pose.tolist()}; starts at home.")
    return home
