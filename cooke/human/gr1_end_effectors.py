"""Attach simulated GR1 tools without changing the checked-in robot or its arm IK model.

Dex mode reuses the bundled MuJoCo Menagerie Shadow Hand palms/meshes (see
assets/shadow_hand/xml/LICENSE). The existing GR1 wrist replaces the Shadow wrist.
Finger joints use independent position drives rather than the source tendons.
"""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from cooke.utils.path_utils import ASSET_PATH


def _absolute_files(root: ET.Element, directory: Path) -> None:
    compiler = root.find("compiler")
    meshdir = compiler.get("meshdir", "") if compiler is not None else ""
    for node in root.iter():
        if "file" in node.attrib:
            folder = directory / meshdir if node.tag == "mesh" else directory
            node.set("file", str((folder / node.get("file")).resolve()))
    if compiler is not None:
        compiler.attrib.pop("meshdir", None)


def _shadow_palm(root: ET.Element, mount: ET.Element, side: str) -> dict:
    source_path = Path(ASSET_PATH) / "shadow_hand/xml" / f"{side}_hand.xml"
    source = ET.parse(source_path).getroot()
    _absolute_files(source, source_path.parent)
    names = {}
    for node in source.find("asset"):
        name = node.get("name") or Path(node.get("file", "")).stem
        node.set("name", name)
        names[name] = f"{side}_dex_{name}"
    classes = {n.get("class"): f'{side}_dex_{n.get("class")}' for n in source.iter("default") if n.get("class")}
    for node in source.iter():
        for attr in ("class", "childclass"):
            if node.get(attr) in classes:
                node.set(attr, classes[node.get(attr)])
        for attr in ("mesh", "material"):
            if node.get(attr) in names:
                node.set(attr, names[node.get(attr)])
    for node in source.find("asset"):
        node.set("name", names[node.get("name")])
    root.find("default").extend(deepcopy(list(source.find("default"))))
    root.find("asset").extend(deepcopy(list(source.find("asset"))))
    prefix = "lh" if side == "left" else "rh"
    palm = deepcopy(source.find(f'.//body[@name="{prefix}_palm"]'))
    palm.set("childclass", classes[f"{side}_hand"])
    palm.set("pos", "0 0 -0.025")
    palm.set("quat", "0 1 0 0" if side == "left" else "0 0 1 0")
    for joint in list(palm.findall("joint")):
        palm.remove(joint)
    mount.append(palm)
    ET.SubElement(
        mount,
        "geom",
        type="cylinder",
        size=".028 .0125",
        pos="0 0 -.0125",
        rgba=".2 .2 .2 1",
        contype="0",
        conaffinity="0",
        group="1",
        density="0",
    )
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    bodies = {node.get("name") for node in root.iter("body")}
    for exclude in source.findall("./contact/exclude"):
        if exclude.get("body1") in bodies and exclude.get("body2") in bodies:
            contact.append(deepcopy(exclude))
    ET.SubElement(contact, "exclude", body1=f"{side[0]}_hand_yaw", body2=f"{prefix}_palm")
    joints = []
    closed = []
    for joint in palm.iter("joint"):
        name = joint.get("name")
        joints.append(name)
        suffix = name.split("_", 1)[1]
        if suffix.startswith("TH"):
            target = {"THJ5": 0.35, "THJ4": 0.9, "THJ3": 0, "THJ2": 0.35, "THJ1": 1.0}[suffix]
        elif suffix == "LFJ5":
            target = 0.15
        elif suffix.endswith("J4"):
            target = 0.0
        else:
            target = 1.2
        closed.append(target)
        ET.SubElement(
            root.find("actuator"),
            "position",
            name=name,
            joint=name,
            kp="3",
            kv=".1",
            forcerange="-2 2",
            forcelimited="true",
            ctrllimited="false",
        )
    return dict(
        type="parallel",
        gripper_trigger=f"{side}_trigger",
        joint_names=joints,
        open_pos=[0.0] * len(joints),
        close_pos=closed,
    )


def _parallel_gripper(root: ET.Element, mount: ET.Element, side: str) -> dict:
    base = ET.SubElement(mount, "body", name=f"{side}_gripper", pos="0 0 -.022")
    ET.SubElement(base, "geom", type="box", size=".055 .025 .022", rgba=".18 .2 .24 1", mass=".25")
    joints = []
    for label, sign in (("a", 1), ("b", -1)):
        name = f"{side}_gripper_finger_{label}"
        finger = ET.SubElement(base, "body", name=name, pos=f"{sign * .009} 0 -.065")
        ET.SubElement(
            finger, "joint", name=name, type="slide", axis=f"{sign} 0 0", range="0 .04", damping="2", armature=".005"
        )
        ET.SubElement(
            finger, "geom", type="box", size=".008 .02 .05", mass=".06", rgba=".45 .5 .55 1", friction="1 .01 .001"
        )
        ET.SubElement(
            root.find("actuator"),
            "position",
            name=name,
            joint=name,
            kp="300",
            kv="10",
            forcerange="-30 30",
            forcelimited="true",
            ctrlrange="0 .04",
            ctrllimited="true",
        )
        joints.append(name)
    return dict(
        type="parallel",
        gripper_trigger=f"{side}_trigger",
        joint_names=joints,
        open_pos=[0.04, 0.04],
        close_pos=[0.0, 0.0],
    )


@contextmanager
def gr1_scene_with_tools(
    scene_path: str,
    end_effector: str,
    objects=(),
    object_root=None,
    object_scale=1.0,
    object_mass=0.15,
    *,
    object_set=None,
    kitchen_layout=None,
    kitchen_style=1,
    kitchen_python=None,
    robocasa_root=None,
    kitchen_robot_pose=None,
    kitchen_counter="preparation_counter_island",
    kitchen_island_depth=None,
    kitchen_fixtures=None,
    kitchen_layout_patch=None,
    kitchen_panda=False,
    kitchen_robot=None,
    robot_arm=None,
    robot_finger=None,
    panda_model=None,
    panda_base="fixed",
    panda_mobile_model=None,
    panda_objects=False,
    kitchen_appliances=False,
    fixture_root=None,
    scenario=None,
    gr1_base="fixed",
):
    """Yield a temporary scene path and per-arm trigger configurations; preserve home by joint name.

    ``kitchen_robot`` (panda, arx5, yam) stands at the kitchen's robot station; ``kitchen_panda=True`` is the older
    spelling of ``kitchen_robot="panda"``. arx5 / yam are RoboDojo's two fixed arms on its rig
    (``kitchen_dual_arm.add_kitchen_dual_arm``) with ``robot_arm`` / ``robot_finger`` as the arm / finger drives
    (default: the ``real`` presets, ``kitchen_robots.arm_drive`` / ``finger_drive``); the scenario's ``kitchen.rig``
    places the rig and its ``robots.<robot>`` joints start the arms. A scenario must be built on the kitchen layout its
    file names (``layout:``).
    """
    from cooke.robot.kitchen_robots import DUAL_ARM_ROBOTS, resolve_kitchen_robot, robot_spec
    from cooke.kitchen.objaverse_objects import PANDA_OBJECTS, resolve_object_set
    from cooke.kitchen.kitchen_dependencies import robocasa_root as default_robocasa_root

    robocasa_root = Path(robocasa_root).expanduser() if robocasa_root is not None else default_robocasa_root()

    robot = resolve_kitchen_robot(kitchen_robot, kitchen_panda, None)
    dual_arm = robot in DUAL_ARM_ROBOTS
    kitchen_panda = robot == "panda"
    if gr1_base not in ("fixed", "mobile"):
        raise ValueError("GR1 base must be fixed or mobile")
    scenario_config = None
    if scenario is not None:
        from cooke.kitchen.kitchen_scene import SCENARIOS, load_config
        from cooke.kitchen.scene_layout import kitchen_file, scenario_kitchen_layout

        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario}")
        if objects or object_set is not None:
            raise ValueError(f"--scenario {scenario} supplies its own props; remove --objects/--object-set")
        scenario_config = load_config(scenario)
        required_layout = scenario_kitchen_layout(scenario_config)
        if kitchen_layout is None or Path(kitchen_layout).resolve() != kitchen_file(required_layout).resolve():
            raise ValueError(
                f"--scenario {scenario} is laid out on {required_layout}; it requires --kitchen-layout "
                f"{kitchen_file(required_layout)}"
            )
        if kitchen_robot_pose is not None or kitchen_counter != "preparation_counter_island":
            raise ValueError(f"{scenario} stations require the kitchen's default GR1 pose and preparation counter")
        if object_scale != 1.0 or object_mass != 0.15:
            raise ValueError(f"{scenario} sizes/masses are set in its scene file")
        panda_objects = kitchen_appliances = False
    objects = resolve_object_set(objects, object_set)
    if kitchen_panda and kitchen_layout is None:
        raise ValueError("--kitchen-panda requires --kitchen-layout")
    if (robot_arm is not None or robot_finger is not None) and not dual_arm:
        raise ValueError("robot_arm / robot_finger are the drives of the dual-arm robots (arx5, yam)")
    if dual_arm:
        from cooke.robot.kitchen_dual_arm import DUAL_ARM_SCENARIOS

        label = robot_spec(robot).label
        if kitchen_layout is None:
            raise ValueError(f"--kitchen-robot {robot} requires --kitchen-layout")
        if scenario is not None and scenario not in DUAL_ARM_SCENARIOS:
            raise ValueError(
                f"--scenario {scenario} is set up for the Panda; the {label} rig runs --scenario "
                f"{', '.join(DUAL_ARM_SCENARIOS)}"
            )
        if panda_base != "fixed":
            raise ValueError(f"--panda-base mobile mounts the Panda; the {label} arms stand fixed on the RoboDojo rig")
        if panda_objects:
            raise ValueError(f"Panda objects (--panda-objects) belong to the Panda, not the {label}")
    if panda_base not in ("fixed", "mobile"):
        raise ValueError("Panda base must be fixed or mobile")
    if panda_base == "mobile" and not kitchen_panda:
        raise ValueError("--panda-base mobile requires --kitchen-panda")
    if panda_objects and not kitchen_panda:
        raise ValueError("Panda objects require --kitchen-panda")
    if kitchen_appliances and kitchen_layout is None:
        raise ValueError("Kitchen appliances require --kitchen-layout")
    panda_items = PANDA_OBJECTS if panda_objects else ()
    if end_effector not in ("none", "dex", "gripper"):
        raise ValueError(f"Unsupported end effector: {end_effector}")
    if end_effector == "none" and not objects and kitchen_layout is None and gr1_base == "fixed":
        yield scene_path, {}
        return
    path = Path(scene_path).resolve()
    original = mujoco.MjModel.from_xml_path(str(path))
    root = ET.parse(path).getroot()
    _absolute_files(root, path.parent)
    for include in list(root.findall("include")):
        included_path = Path(include.get("file"))
        included = ET.parse(included_path).getroot()
        _absolute_files(included, included_path.parent)
        index = list(root).index(include)
        root.remove(include)
        for child in reversed(list(included)):
            root.insert(index, child)
    for section in list(root.findall("keyframe")):
        root.remove(section)
    configs = {}
    builder = _shadow_palm if end_effector == "dex" else _parallel_gripper
    for side in (() if end_effector == "none" else ("left", "right")):
        mount = root.find(f'.//body[@name="{side}_eef"]')
        if mount is None:
            raise ValueError(f"GR1 attachment frame {side}_eef is absent in {scene_path}")
        configs[f"{side}_arm"] = builder(root, mount, side)
    positions, surface_height = None, 0.0
    robot_targets = {}
    if kitchen_layout is not None:
        from cooke.kitchen.hri_kitchen import add_hri_kitchen
        from cooke.kitchen.scene_layout import (
            scenario_kitchen_counter_sizes,
            scenario_kitchen_counter_tops,
        )

        counter_sizes = scenario_kitchen_counter_sizes(scenario_config)

        positions, surface_height = add_hri_kitchen(
            root,
            original,
            kitchen_layout,
            kitchen_style,
            kitchen_python,
            robocasa_root,
            kitchen_robot_pose,
            kitchen_counter,
            require_surface=bool(objects or panda_items or scenario),
            object_count=len(objects),
            panda_object_count=len(panda_items),
            appliances=kitchen_appliances,
            fixture_root=fixture_root or Path(robocasa_root) / "robocasa/models/assets/fixtures",
            island_depth=kitchen_island_depth,
            fixture_moves=kitchen_fixtures,
            layout_patch=kitchen_layout_patch,
            counter_colors=scenario_kitchen_counter_tops(scenario_config),
            counter_sizes=counter_sizes,
        )
        if kitchen_panda:
            from cooke.robot.kitchen_panda import DEFAULT_PANDA_MODEL, add_kitchen_panda

            mobile_model = None
            if panda_base == "mobile":
                from cooke.robot.panda_mobile_base import resolve_mobile_model

                mobile_model = panda_mobile_model or resolve_mobile_model(kitchen_layout, kitchen_python)
            robot_targets = add_kitchen_panda(
                root,
                kitchen_layout,
                panda_model or DEFAULT_PANDA_MODEL,
                kitchen_island_depth,
                mobile_model=mobile_model,
            )
        elif dual_arm:
            from cooke.robot.kitchen_dual_arm import add_kitchen_dual_arm
            from cooke.robot.kitchen_robots import arm_drive, finger_drive
            from cooke.kitchen.scene_layout import scenario_kitchen

            robot_targets = add_kitchen_dual_arm(
                root,
                robot,
                kitchen_layout,
                scenario_kitchen(scenario_config)["rig"] if scenario_config is not None else None,
                finger=robot_finger if robot_finger is not None else finger_drive(robot),
                arm=robot_arm if robot_arm is not None else arm_drive(robot),
                island_depth=kitchen_island_depth,
                counter_sizes=counter_sizes,
            )
    if objects or panda_items:
        from cooke.kitchen.objaverse_objects import add_objaverse_objects

        add_objaverse_objects(
            root,
            objects + panda_items,
            object_root or Path(robocasa_root) / "robocasa/models/assets/objects/objaverse",
            object_scale,
            object_mass,
            positions=positions,
            surface_height=surface_height,
        )
    if scenario is not None:
        from cooke.kitchen.kitchen_scene import add_kitchen_scene

        add_kitchen_scene(root, surface_height, scenario)
    if gr1_base == "mobile":
        from cooke.human.gr1_mobile_base import add_mobile_base, add_pelvis_control

        add_mobile_base(root)
        if end_effector == "dex":
            add_pelvis_control(root)
    compiled = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    qpos = compiled.qpos0.copy()
    original_home = original.key("home").qpos
    for i in range(original.njnt):
        name = original.joint(i).name
        new_id = compiled.joint(name).id
        qpos[compiled.jnt_qposadr[new_id]] = original_home[original.jnt_qposadr[i]]
    for config in configs.values():
        for name, value in zip(config["joint_names"], config["open_pos"]):
            qpos[compiled.joint(name).qposadr[0]] = value
    for name, value in robot_targets.items():
        qpos[compiled.joint(name).qposadr[0]] = value
    if scenario is not None:
        from cooke.kitchen.kitchen_scene import initial_pose

        pose = initial_pose(scenario)
        targets = dict(pose["gr1"])
        bases = {"gr1": targets.pop("base", None)}
        if kitchen_panda:
            panda = dict(pose["panda"])
            bases["panda"] = panda.pop("base", None)
            targets.update(panda)
        elif dual_arm:
            arm_start = dict(pose.get(robot) or {})
            unknown = sorted(set(arm_start) - set(robot_spec(robot).hold_joints()))
            if unknown:
                raise ValueError(
                    f"robots.{robot}: {', '.join(unknown)} are not {robot_spec(robot).label} joints "
                    f"({robot}_left_joint1..8, {robot}_right_joint1..8)"
                )
            targets.update(arm_start)
        for name, value in targets.items():
            qpos[compiled.joint(name).qposadr[0]] = value
        for actor, base in bases.items():
            if base:
                from cooke.robot.robot_bases import BASE_FLAGS, LABELS, base_joints, base_pose
                from cooke.robot.robot_bases import solve_base

                if base_joints(compiled, actor) is None:
                    print(
                        f"WARNING: the scenario's robots.{actor}.base is ignored: the {LABELS[actor]} stands on a "
                        f"fixed base ({BASE_FLAGS[actor]} places it there)",
                        flush=True,
                    )
                    continue
                data = mujoco.MjData(compiled)
                data.qpos[:] = qpos
                mujoco.mj_kinematics(compiled, data)
                yaw = base["yaw"] if "yaw" in base else base_pose(compiled, data, actor)[1]
                targets.update(solve_base(compiled, actor, base["xy"], yaw, qpos))
        for name, value in targets.items():
            joint = compiled.joint(name)
            if not np.isfinite(value) or (joint.limited[0] and not joint.range[0] <= value <= joint.range[1]):
                raise ValueError(f"Invalid {scenario} initial joint position: {name}={value}")
            qpos[joint.qposadr[0]] = value
    ctrl = np.array([qpos[compiled.jnt_qposadr[jid]] for jid in compiled.actuator_trnid[:, 0]])
    keyframe = ET.SubElement(root, "keyframe")
    ET.SubElement(keyframe, "key", name="home", qpos=" ".join(map(str, qpos)), ctrl=" ".join(map(str, ctrl)))
    with TemporaryDirectory(prefix=f"gr1_{end_effector}_") as temp:
        output = Path(temp) / "scene.xml"
        ET.ElementTree(root).write(output, encoding="unicode")
        yield str(output), configs
