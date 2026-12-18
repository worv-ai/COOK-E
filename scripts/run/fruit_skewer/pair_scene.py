"""Two fruit people at one table: the v3 fruit scene with the robot rig replaced by a second GR1.

The second person (B) stands where the robot stood, facing the first (A), so the table between them is shared. Their
own things are laid out the same way around each of them: B's board, holder and skewers (the scene's robot board,
holder and skewers, renamed in B's view) sit where A's are, turned 180 degrees about the table's midline x = P_X.
The far table edge is cropped to 2 * P_X - 0.2 so B stands as far behind his edge as A does (sandwich pair_scene.py's
crop, same idea).

The fruit person's skills are written in one table frame (A's). B runs the same code unchanged in **his own view of the
world**: a second compiled model (``b``) of the same scene in which (1) A's and B's names are swapped, and (2) the
whole world sits in a frame turned 180 degrees about x = P_X (``<frame pos="2P 0 0" euler="0 0 pi">``). Both models
have the same bodies, joints, actuators and geoms in the same order (asserted), so B's view only needs B's MjData kept
in step with the real one: free joints turned by the half turn, everything else copied (fruit_skewer_pair.py).

    build(scenario) -> (a, b, info): a = the real model (A's names), b = B's view, info = stance / crop / mapping.
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

P_X = float(os.environ.get("FRUIT_PAIR_PX", "0.67"))
NEAR_EDGE_X = 0.2
PREFIX = "prop_"
OWN = (("skewer_person_1", "skewer_robot_1"), ("skewer_person_2", "skewer_robot_2"), ("skewer_person_3", "skewer_robot_3"),
       ("skewer_person_4", "skewer_robot_4"),
       ("board_person", "board_robot"), ("holder_person", "holder_robot"))
REF_KEYS = ("name", "joint", "joint1", "joint2", "body", "body1", "body2", "geom", "geom1", "geom2", "site", "site1",
            "site2", "camera", "target", "tendon", "tendon1", "tendon2", "actuator", "objname")  # fmt: skip


def half_turn(p):
    """A world point turned 180 degrees about the vertical line x = P_X, y = 0."""
    p = np.asarray(p, float)
    return np.r_[2 * P_X - p[0], -p[1], p[2:]]


def half_turn_quat(q):
    """wxyz quaternion of a body turned 180 degrees about the vertical (q_z(pi) * q)."""
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.array([0.0, 0.0, 0.0, 1.0]), np.asarray(q, float))
    return out


def _remap(el, mapping):
    for x in el.iter():
        if x.tag in ("mesh", "texture", "material", "hfield", "default"):
            continue
        for key, value in list(x.attrib.items()):
            if key in REF_KEYS:
                x.set(key, mapping.get(value, value))


def _crop_table(root, model, data, edge):
    edits = []
    for element in root.iter("geom"):
        name = element.get("name", "")
        if not name.startswith("kitchen_preparation_counter_island_"):
            continue
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid < 0 or model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        R = data.geom_xmat[gid].reshape(3, 3)
        half = model.geom_size[gid].copy()
        centre = data.geom_xpos[gid]
        ext = np.abs(R) @ half
        if centre[2] > 2 or centre[0] + ext[0] <= edge:
            continue
        low = centre[0] - ext[0]
        if low >= edge:
            element.set("size", " ".join(map(str, np.r_[half[:2] * 0 + 1e-4, 1e-4])))
            element.set("contype", "0")
            element.set("conaffinity", "0")
            element.set("rgba", "0 0 0 0")
            edits.append(name + " (hidden)")
            continue
        axis = int(np.argmax(np.abs(R[0])))
        if abs(R[0, axis]) < 0.999:
            raise ValueError("table crop needs an axis-aligned box: " + name)
        new_centre = centre.copy()
        new_centre[0] = (low + edge) / 2
        body = int(model.geom_bodyid[gid])
        br = data.xmat[body].reshape(3, 3)
        pos = model.geom_pos[gid] + br.T @ (new_centre - centre)
        half[axis] = (edge - low) / 2
        element.set("pos", " ".join(map(str, pos)))
        element.set("size", " ".join(map(str, half)))
        edits.append(name)
    return edits


def _all_names(root) -> set:
    return {e.get("name") for e in root.iter() if e.get("name")}


def transform(xml_path: Path, out: Path) -> tuple[Path, Path, dict]:
    """Write pair_a.xml (real) and pair_b.xml (B's view) next to ``xml_path`` (its assets resolve there)."""
    out.mkdir(parents=True, exist_ok=True)
    root = ET.parse(xml_path).getroot()
    original = mujoco.MjModel.from_xml_path(str(xml_path))
    od = mujoco.MjData(original)
    if original.nkey:
        mujoco.mj_resetDataKeyframe(original, od, original.key("home").id)
    mujoco.mj_forward(original, od)
    edge = 2 * P_X - NEAR_EDGE_X
    edits = _crop_table(root, original, od, edge)
    world = root.find("worldbody")
    human = world.find("body[@name='base']")
    robot = world.find("body[@name='robot_rig']")
    human_names = {x.get("name") for x in human.iter() if x.get("name")}
    robot_names = {x.get("name") for x in robot.iter() if x.get("name")} if robot is not None else set()
    if robot is not None:
        world.remove(robot)
    for body in human.iter("body"):
        body.set("gravcomp", "1")
    second = copy.deepcopy(human)
    to_other = {n: "other__" + n for n in human_names}
    _remap(second, to_other)
    world.insert(list(world).index(human) + 1, second)
    for section in ("actuator", "contact", "equality", "sensor", "tendon", "exclude"):
        for parent in root.iter(section):
            for elem in list(parent):
                vals = set(elem.attrib.values())
                if vals & robot_names:
                    parent.remove(elem)
                    continue
                if vals & human_names:
                    dup = copy.deepcopy(elem)
                    mapping = dict(to_other)
                    if elem.get("name"):
                        mapping[elem.get("name")] = "other__" + elem.get("name")
                    _remap(dup, mapping)
                    parent.append(dup)
    for key in list(root.iter("keyframe")):
        root.remove(key)
    a_path = Path(xml_path).with_name("fruit_pair_a.xml")
    ET.ElementTree(root).write(a_path)
    alt = copy.deepcopy(root)
    names = _all_names(root)
    swap = {}
    for n in names:
        if n.startswith("other__"):
            swap[n] = n[len("other__"):]
        elif "other__" + n in names:
            swap[n] = "other__" + n
    for a_tok, b_tok in OWN:
        for n in names:
            if a_tok in n and n.replace(a_tok, b_tok) in names:
                swap[n] = n.replace(a_tok, b_tok)
            elif b_tok in n and n.replace(b_tok, a_tok) in names:
                swap[n] = n.replace(b_tok, a_tok)
    _remap(alt, swap)
    wb = alt.find("worldbody")
    frame = ET.Element("frame", pos=f"{2 * P_X} 0 0", euler="0 0 3.141592653589793")
    for child in list(wb):
        if child.tag == "body" and child.get("name") in ("base", "other__base"):
            continue
        wb.remove(child)
        frame.append(child)
    wb.append(frame)
    b_path = Path(xml_path).with_name("fruit_pair_b.xml")
    ET.ElementTree(alt).write(b_path)
    info = dict(p_x=P_X, edge_x=edge, cropped=edits, removed_robot=robot is not None, swapped=len(swap))
    return a_path, b_path, info


def initial_state(a, original, od):
    """Pair qpos: A and every prop as in the scene's home keyframe; B's joints as A's, his base turned about P_X;
    B's things (board, holder, skewers) placed as A's, turned."""
    d = mujoco.MjData(a)
    for j in range(a.njnt):
        name = a.joint(j).name
        src = name.removeprefix("other__")
        oj = mujoco.mj_name2id(original, mujoco.mjtObj.mjOBJ_JOINT, src)
        if oj < 0:
            continue
        size = 7 if a.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 4 if a.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL else 1
        d.qpos[a.jnt_qposadr[j]: a.jnt_qposadr[j] + size] = od.qpos[original.jnt_qposadr[oj]: original.jnt_qposadr[oj] + size]
    mujoco.mj_forward(a, d)
    base_a, base_b = a.body("base").id, a.body("other__base").id
    for _ in range(3):
        mujoco.mj_forward(a, d)
        want = half_turn(d.xpos[base_a])
        have = d.xpos[base_b]
        d.qpos[a.joint("other__gr1_mobile_x").qposadr[0]] += want[0] - have[0]
        d.qpos[a.joint("other__gr1_mobile_y").qposadr[0]] += want[1] - have[1]
    d.qpos[a.joint("other__gr1_mobile_yaw").qposadr[0]] = d.qpos[a.joint("gr1_mobile_yaw").qposadr[0]] + math.pi
    mujoco.mj_forward(a, d)
    for a_tok, b_tok in OWN:
        if os.environ.get("FRUIT_PAIR_PLACE_OWN", "1") == "0":
            break
        if (mujoco.mj_name2id(a, mujoco.mjtObj.mjOBJ_BODY, PREFIX + a_tok) < 0
                or mujoco.mj_name2id(a, mujoco.mjtObj.mjOBJ_BODY, PREFIX + b_tok) < 0):
            continue
        ja = a.body(PREFIX + a_tok).jntadr[0]
        jb = a.body(PREFIX + b_tok).jntadr[0]
        if ja < 0 or jb < 0 or a.jnt_type[ja] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        qa, qb = a.jnt_qposadr[ja], a.jnt_qposadr[jb]
        d.qpos[qb: qb + 3] = half_turn(d.qpos[qa: qa + 3])
        d.qpos[qb + 3: qb + 7] = half_turn_quat(d.qpos[qa + 3: qa + 7])
    mujoco.mj_forward(a, d)
    return d


def build(scenario: Path, out: Path, robot: str = "yam", render: bool = False):
    """(a, b, d0, info, rm) for ``scenario`` (the v3 fruit scene): the real model, B's view, the start state, and with
    ``render`` the avatar-wearing render copy of ``a`` (both people dressed as the Rocketbox avatar, as the sandwich
    pair_run.py does), else None."""
    from scripts.tools.scene_model import ROOT, scenario_name, scene_build_kwargs
    from cooke.human.gr1_end_effectors import gr1_scene_with_tools
    from cooke.robot.kitchen_robots import arm_drive, finger_drive
    from cooke.kitchen.scene_layout import active_base, active_layout, use_layout

    name = scenario_name(Path(scenario))
    previous = active_base(name) or active_layout(name)
    use_layout(name, Path(scenario))
    try:
        kw = scene_build_kwargs(Path(scenario), robot)
        kw["kitchen_appliances"] = True
        kw["robot_arm"], kw["robot_finger"] = arm_drive(robot, "real"), finger_drive(robot, "real")
        with gr1_scene_with_tools(str(ROOT / "assets/fourier/gr1_robosuite/scene_gr1.xml"), "dex", **kw) as (path, _):
            original = mujoco.MjModel.from_xml_path(path)
            od = mujoco.MjData(original)
            mujoco.mj_resetDataKeyframe(original, od, original.key("home").id)
            mujoco.mj_forward(original, od)
            a_path, b_path, info = transform(Path(path), Path(out))
            a = mujoco.MjModel.from_xml_path(str(a_path))
            b = mujoco.MjModel.from_xml_path(str(b_path))
            rm = render_model(a, b, a_path) if render else None
    finally:
        use_layout(name, previous)
    assert (a.nq, a.nv, a.nu, a.nbody, a.ngeom, a.njnt) == (b.nq, b.nv, b.nu, b.nbody, b.ngeom, b.njnt)
    for attr in ("jnt_qposadr", "jnt_dofadr", "jnt_type", "actuator_trnid", "body_parentid", "body_mass", "geom_bodyid"):
        assert np.array_equal(getattr(a, attr), getattr(b, attr)), attr
    d0 = initial_state(a, original, od)
    info["first_base"] = d0.xpos[a.body("base").id].tolist()
    info["second_base"] = d0.xpos[a.body("other__base").id].tolist()
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "stance.json").write_text(json.dumps(info, indent=1))
    return a, b, d0, info, rm


def render_model(a, b, a_path: Path):
    """Both people wear the video avatar: B's parts come from his own view ``b`` (he is the canonical GR1 there);
    body indices are the same in both models, so his parts land on a's other__ bodies."""
    from cooke.human.avatar_video import VIDEO_AVATAR
    from cooke.human.gr1_human_avatar import Gr1HumanAvatar

    ava = Gr1HumanAvatar(a, assets=VIDEO_AVATAR, hands="human", texture_size=512)
    avb = Gr1HumanAvatar(b, assets=VIDEO_AVATAR, hands="human", texture_size=512)
    ava.parts.update(avb.parts)
    ava._robot_body_ids = set(ava.hidden_body_ids) | set(avb.hidden_body_ids)
    return ava.render_model(a_path, texture_size=512)
