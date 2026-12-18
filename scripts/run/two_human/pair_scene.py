"""Two physical human proxies, one shared MuJoCo world; per-actor name views only."""

import copy
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np


def place_initial_stack(model, data, support, items):
    """Initial geometry placement only; all objects remain freely simulated.

    Ray-cast the open support's centre floor, preserve each item's yaw, and
    align its collision bounds over the support without initial penetration.
    """
    from cooke.kitchen.props import geom_points
    def geoms(body):
        return [g for g in range(model.ngeom) if model.geom_bodyid[g] == body
                and (model.geom_contype[g] or model.geom_conaffinity[g])]
    support_geoms = geoms(model.body(support).id)
    points = geom_points(model, data, support_geoms)
    xy = (points.min(0) + points.max(0))[:2] / 2
    origin = np.r_[xy, points[:, 2].max() + 1]
    groups = model.geom_group.copy()
    try:
        model.geom_group[:] = 5
        model.geom_group[support_geoms] = 3
        distance = mujoco.mj_ray(model, data, origin, np.array([0., 0., -1.]),
            np.array([0, 0, 0, 1, 0, 0], np.uint8), 1, -1, np.zeros(1, np.int32))
    finally:
        model.geom_group[:] = groups
    if distance < 0:
        raise ValueError(f'No support floor beneath stack: {support}')
    level = origin[2] - distance
    for name in items:
        body = model.body(name).id
        joint_body = body
        while joint_body and model.body_jntnum[joint_body] == 0:
            joint_body = int(model.body_parentid[joint_body])
        joint = int(model.body_jntadr[joint_body])
        if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f'Stack item is not a free object: {name}')
        adr, dof = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
        R = data.xmat[body].reshape(3, 3)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        data.qpos[adr+3:adr+7] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
        mujoco.mj_forward(model, data)
        points = geom_points(model, data, geoms(body))
        data.qpos[adr:adr+2] += xy - (points.min(0)+points.max(0))[:2]/2
        data.qpos[adr+2] += level + .0005 - points[:, 2].min()
        data.qvel[dof:dof+6] = 0
        mujoco.mj_forward(model, data)
        level = geom_points(model, data, geoms(body))[:, 2].max()


ROBOT_GUARD_BIT = 2
MENU_PLATES = ("prop_plate_1", "prop_plate_2", "prop_plate_3")


def fix_menu_plates(root):
    """Inactive welds holding each menu plate to the world (collaboration). The robot knocked plate 3 25 cm and later
    off the table (a private run, seed 3) and lifted plate 2 with a canape on it (seed 1); a canape plate has no
    reason to move. pair_run activates them once the plates have settled, at their resting pose (qpos0 sits 3 mm
    above it). The free joints stay, so the state layout is unchanged; side dishes and bowls stay free."""
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    names = {b.get("name") for b in root.iter("body")}
    for plate in MENU_PLATES:
        if plate in names:
            ET.SubElement(equality, "weld", name=plate + "_fixed", body1=plate, active="false", solref="0.001 1",
                          solimp="0.99 0.999 0.0005")


def _plate_frame_vertices(model, g):
    """A mesh geom's vertices in its body's frame (MuJoCo stores them in the geom's re-centred mesh frame)."""
    mesh = model.geom_dataid[g]
    a, n = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.geom_quat[g])
    return model.mesh_vert[a : a + n] @ rot.reshape(3, 3).T + model.geom_pos[g]


ROBOT_PLATE_GUARD_KINDS = ("legacy", "mesh")


def robot_plate_guard(root, robot, original, thickness=0.006, kind="legacy"):
    """Robot-only solid contact proxies for the menu plates (collaboration).

    A menu plate is a 1.4 mm bed plus 32 thin sloped rim sheets (1.4 mm at the inner edge). The YAM's stiff
    position drive pushed a fingertip 2.5-4 mm into it; the tip ended inside the thin shell, its faces pressed
    the tip from both sides (2-3 kN) and the 0.14 kg plate rose with it (a private run, seed 1, t=86.6). For robot
    geoms only, each menu plate collides through a child body holding solid copies: the bed as a cylinder of
    ``thickness`` half-height with the same top surface, and each rim piece as the convex hull of its own
    vertices plus the same vertices lowered to the bottom of that solid bed. Robot-to-original-plate contacts
    are excluded. Food and the person keep the original contacts; the plates stay free bodies. Robot
    collision geoms gain ROBOT_GUARD_BIT; the proxies use only that bit.

    ``kind`` (the release keeps the paper's Canape numbers, the fixed guard is opt-in):
    "legacy" (default) is the guard every paper Canape run used: it reads the bed's geom size as a cylinder's
    (radius, half-height), but the v43 bed is a mesh whose size is its bounding box with the thin axis first, so the
    rim pieces are extruded UP to ~6.7 cm over the bed (a robot-only wall ring) and the bed guard is a 0.7 mm pin.
    "mesh" takes the bed disc from the bed mesh's vertices: a solid copy of the real plate.
    """
    if kind not in ROBOT_PLATE_GUARD_KINDS:
        raise ValueError(f"robot plate guard must be one of {ROBOT_PLATE_GUARD_KINDS}, not {kind!r}")
    robot_bodies = [b.get("name") for b in robot.iter("body") if b.get("name")]
    for geom in robot.iter("geom"):
        name = geom.get("name")
        if not name:
            continue
        g = original.geom(name)
        if g.contype[0] or g.conaffinity[0]:
            geom.set("contype", str(int(g.contype[0]) | ROBOT_GUARD_BIT))
            geom.set("conaffinity", str(int(g.conaffinity[0]) | ROBOT_GUARD_BIT))
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    for plate_name in MENU_PLATES:
        plate = root.find(f".//body[@name='{plate_name}']")
        if plate is None:
            continue
        guard = ET.SubElement(plate, "body", name=plate_name + "_robot_guard")
        bed = original.geom(plate_name + "_v43_bed")
        if kind == "mesh":
            if (
                original.geom_type[bed.id] != mujoco.mjtGeom.mjGEOM_MESH
                or original.geom_bodyid[bed.id] != original.body(plate_name).id
            ):
                raise ValueError("menu plate bed must be a mesh geom of the plate body: " + plate_name)
            bed_verts = _plate_frame_vertices(original, bed.id)
            centre = (bed_verts.min(0) + bed_verts.max(0))[:2] / 2
            radius = float(np.hypot(*(bed_verts[:, :2] - centre).T).max())
            top = float(bed_verts[:, 2].max())
            bottom = top - 2 * thickness
            bed_size, bed_pos = f"{radius} {thickness}", f"{centre[0]} {centre[1]} {top - thickness}"
        else:
            bottom = float(bed.pos[2] + bed.size[1]) - 2 * thickness
            bed_size, bed_pos = f"{float(bed.size[0])} {thickness}", f"0 0 {bottom + thickness}"
        common = dict(density="0", contype=str(ROBOT_GUARD_BIT), conaffinity=str(ROBOT_GUARD_BIT), group="3",
                      rgba="0 0 0 0", condim=str(int(bed.condim[0])), friction=" ".join(map(str, bed.friction)),
                      solref=" ".join(map(str, bed.solref)), solimp=" ".join(map(str, bed.solimp)))
        ET.SubElement(guard, "geom", name=plate_name + "_bed_robot_guard", type="cylinder",
                      size=bed_size, pos=bed_pos, **common)
        for g in range(original.ngeom):
            name = original.geom(g).name or ""
            if original.geom_bodyid[g] != original.body(plate_name).id or "_rim_" not in name:
                continue
            verts = _plate_frame_vertices(original, g)
            low = verts.copy()
            low[:, 2] = bottom
            solid = np.concatenate([verts, low])
            ET.SubElement(asset, "mesh", name=name + "_robot_guard",
                          vertex=" ".join(f"{v:.6f}" for v in solid.ravel()))
            ET.SubElement(guard, "geom", name=name + "_robot_guard", type="mesh", mesh=name + "_robot_guard", **common)
        for body in robot_bodies:
            ET.SubElement(contact, "exclude", name=f"guard_{body}_{plate_name}", body1=body, body2=plate_name)
    if os.environ.get("PAIR_ROBOT_DISH_GUARD", "0") == "1":
        dish_guard(root, robot_bodies, original, contact, asset, common_bit=ROBOT_GUARD_BIT)


def dish_guard(root, robot_bodies, original, contact, asset, common_bit=ROBOT_GUARD_BIT):
    """The same robot-only solid proxies for every ingredient dish (``*sauce_bowl_*``; in a private run the YAM
    carried sauce_bowl_r_9 up to 157 mm with both grippers open). A dish is a few thin bed discs plus 72 slanted
    rim slats 3 mm thick; each collision cylinder becomes a solid cylinder from the dish bottom to its own top,
    and each slat the convex hull of its corners plus the same corners lowered to the dish bottom."""
    data = mujoco.MjData(original)
    mujoco.mj_kinematics(original, data)
    parent = original.body_parentid
    for b in range(original.nbody):
        name = original.body(b).name
        if "sauce_bowl_" not in name or name.endswith("_object") or original.body_jntnum[b] == 0:
            continue
        dish = root.find(f".//body[@name='{name}']")
        if dish is None:
            continue
        subtree = {b}
        for c in range(b + 1, original.nbody):
            if parent[c] in subtree:
                subtree.add(c)
        rot_b = data.xmat[b].reshape(3, 3)
        pieces = []
        for g in range(original.ngeom):
            if original.geom_bodyid[g] not in subtree or not (original.geom_contype[g] or original.geom_conaffinity[g]):
                continue
            rot = rot_b.T @ data.geom_xmat[g].reshape(3, 3)
            pos = rot_b.T @ (data.geom_xpos[g] - data.xpos[b])
            size = original.geom_size[g]
            if original.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                pieces.append(("cylinder", pos, size, g))
            elif original.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * size[:3]
                pieces.append(("box", corners @ rot.T + pos, None, g))
        if not pieces:
            continue
        bottom = min(p[1][2] - p[2][1] if p[0] == "cylinder" else p[1][:, 2].min() for p in pieces)
        guard = ET.SubElement(dish, "body", name=name + "_robot_guard")
        for kind, geo, size, g in pieces:
            common = dict(density="0", contype=str(common_bit), conaffinity=str(common_bit), group="3", rgba="0 0 0 0",
                          condim=str(int(original.geom_condim[g])), friction=" ".join(map(str, original.geom_friction[g])),
                          solref=" ".join(map(str, original.geom_solref[g])), solimp=" ".join(map(str, original.geom_solimp[g])))
            gname = (original.geom(g).name or f"{name}_g{g}") + "_robot_guard"
            if kind == "cylinder":
                top = geo[2] + size[1]
                ET.SubElement(guard, "geom", name=gname, type="cylinder", size=f"{size[0]} {(top - bottom) / 2}",
                              pos=f"{geo[0]} {geo[1]} {(top + bottom) / 2}", **common)
            else:
                low = geo.copy()
                low[:, 2] = bottom
                ET.SubElement(asset, "mesh", name=gname, vertex=" ".join(f"{v:.6f}" for v in np.concatenate([geo, low]).ravel()))
                ET.SubElement(guard, "geom", name=gname, type="mesh", mesh=gname, **common)
        owners = sorted({original.body(int(original.geom_bodyid[p[3]])).name for p in pieces})
        for body in robot_bodies:
            for owner in owners:
                ET.SubElement(contact, "exclude", name=f"guard_{body}_{owner}", body1=body, body2=owner)


def build(path, out, people=2, keep_robot=False, *, scene_config=None):
    if keep_robot and people != 1:
        raise ValueError("keep_robot supports one person only")
    root = ET.parse(path).getroot()
    for field in root.findall("./custom/text"):
        if field.get("data") is None and field.text and field.text.strip():
            field.set("data", field.text.strip())
            field.text = None
    from cooke.runtime import shared_physics

    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("timestep", repr(shared_physics.settings()["timestep_s"]))
    original = mujoco.MjModel.from_xml_path(str(path))
    od = mujoco.MjData(original)
    mujoco.mj_resetDataKeyframe(original, od, original.key("home").id)
    mujoco.mj_forward(original, od)
    edge = float((scene_config or {}).get("pair_table_edge") or os.environ.get("PAIR_TABLE_EDGE", "1.02"))
    edits = []
    for element in root.iter("geom"):
        name = element.get("name", "")
        if not name.startswith("kitchen_preparation_counter_island_"):
            continue
        gid = mujoco.mj_name2id(original, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid < 0 or original.geom_type[gid] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        R = od.geom_xmat[gid].reshape(3, 3)
        half = original.geom_size[gid].copy()
        centre = od.geom_xpos[gid]
        ext = np.abs(R) @ half
        if centre[2] > 2 or centre[0] + ext[0] <= edge:
            continue
        low = centre[0] - ext[0]
        if low >= edge:
            raise ValueError("Unsupported table part entirely beyond crop: " + name)
        axis = int(np.argmax(np.abs(R[0])))
        if abs(R[0, axis]) < 0.999:
            raise ValueError("Table crop requires axis aligned box")
        new_centre = centre.copy()
        new_centre[0] = (low + edge) / 2
        body = int(original.geom_bodyid[gid])
        br = od.xmat[body].reshape(3, 3)
        pos = original.geom_pos[gid] + br.T @ (new_centre - centre)
        half[axis] = (edge - low) / 2
        element.set("pos", " ".join(map(str, pos)))
        element.set("size", " ".join(map(str, half)))
        edits.append(name)
    plate = root.find(".//body[@name='prop_plate']")
    if os.environ.get("PAIR_PLATE_FLOOR", "1") == "1" and plate is not None:
        for geom in plate.iter("geom"):
            if geom.get("type") == "mesh" and geom.get("group") == "3":
                geom.set("contype", "0")
                geom.set("conaffinity", "0")
        ET.SubElement(
            plate,
            "geom",
            name="prop_plate_centre_support",
            type="cylinder",
            size=".10 .002",
            pos="0 0 -.00673154",
            density="0",
            contype="1",
            conaffinity="1",
            group="3",
            rgba="0 0 0 0",
            friction="1 .01 .001",
            priority="1",
            solref=".004 1",
            solimp=".998 .998 .001",
        )
    world = root.find("worldbody")
    human = world.find("body[@name='base']")
    robot = world.find("body[@name='robot_rig']")
    human_names = {x.get("name") for x in human.iter() if x.get("name")}
    robot_names = {x.get("name") for x in robot.iter() if x.get("name")}
    if keep_robot and os.environ.get("PAIR_ROBOT_PLATE_GUARD", "1") == "1":
        robot_plate_guard(root, robot, original, kind=os.environ.get("PAIR_ROBOT_PLATE_GUARD_KIND", "legacy"))
    if keep_robot and os.environ.get("PAIR_FIX_MENU_PLATES", "1") == "1":
        fix_menu_plates(root)
    if not keep_robot:
        world.remove(robot)
    second = copy.deepcopy(human)

    def remap(el, mapping):
        for x in el.iter():
            if x.tag in ("mesh", "texture", "material", "hfield", "default"):
                continue
            for key, value in list(x.attrib.items()):
                if key in (
                    "name",
                    "joint",
                    "joint1",
                    "joint2",
                    "body",
                    "body1",
                    "body2",
                    "geom",
                    "geom1",
                    "geom2",
                    "site",
                    "site1",
                    "site2",
                    "camera",
                    "target",
                    "tendon",
                    "tendon1",
                    "tendon2",
                ):
                    x.set(key, mapping.get(value, value))

    remap(second, {n: "other__" + n for n in human_names})
    if people == 2:
        world.insert(list(world).index(human) + 1, second)
    for section in ("actuator", "contact", "equality", "sensor", "tendon"):
        parent = root.find(section)
        if parent is None:
            continue
        for elem in list(parent):
            vals = set(elem.attrib.values())
            if vals & robot_names and not keep_robot:
                parent.remove(elem)
                continue
            if people == 2 and vals & human_names:
                dup = copy.deepcopy(elem)
                mapping = {n: "other__" + n for n in human_names}
                if elem.get("name"):
                    mapping[elem.get("name")] = "other__" + elem.get("name")
                remap(dup, mapping)
                parent.append(dup)
    key = root.find("keyframe")
    if key is not None:
        root.remove(key)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    ET.ElementTree(root).write(out / "pair_a.xml")
    a = mujoco.MjModel.from_xml_path(str(out / "pair_a.xml"))
    alt = copy.deepcopy(root)
    names = {e.get("name") for e in root.iter() if e.get("name")}
    mapping = {
        n: ("other__" + n if not n.startswith("other__") else n[len("other__") :])
        for n in names
        if n in human_names or n.startswith("other__") or "other__" + n in names
    }
    remap(alt, mapping if people == 2 else {})
    ET.ElementTree(alt).write(out / "pair_b.xml")
    b = mujoco.MjModel.from_xml_path(str(out / "pair_b.xml"))
    assert (a.nq, a.nv, a.nu, a.nbody, a.ngeom) == (b.nq, b.nv, b.nu, b.nbody, b.ngeom)
    for attr in ("jnt_qposadr", "jnt_dofadr", "actuator_trnid", "body_parentid", "body_mass", "geom_bodyid"):
        assert np.array_equal(getattr(a, attr), getattr(b, attr)), attr
    d = mujoco.MjData(a)
    for j in range(a.njnt):
        name = a.joint(j).name
        orig = name.removeprefix("other__")
        oj = mujoco.mj_name2id(original, mujoco.mjtObj.mjOBJ_JOINT, orig)
        if oj < 0:
            continue
        size = (
            7
            if a.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
            else 4 if a.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL else 1
        )
        adr = a.jnt_qposadr[j]
        oadr = original.jnt_qposadr[oj]
        d.qpos[adr : adr + size] = od.qpos[oadr : oadr + size]
    if keep_robot:
        from cooke.robot.kitchen_dual_arm import set_start_pose

        set_start_pose(a, d.qpos)
    bounds = []
    for g in range(original.ngeom):
        if (
            "preparation_counter" in original.body(int(original.geom_bodyid[g])).name
            and "_top" in original.geom(g).name
        ):
            rot = od.geom_xmat[g].reshape(3, 3)
            centre = od.geom_xpos[g] + rot @ original.geom_aabb[g, :3]
            extent = np.abs(rot) @ original.geom_aabb[g, 3:]
            bounds.append((centre - extent, centre + extent))
    if not bounds:
        raise ValueError("Cannot place second person without table bounds")
    lo = np.min([v[0] for v in bounds], axis=0)
    hi = np.max([v[1] for v in bounds], axis=0)
    hi[0] = edge
    first_x = float(d.qpos[a.joint("gr1_mobile_x").qposadr[0]])
    second_advance = float(os.environ.get("PAIR_SECOND_ADVANCE_M", "0")) if people == 2 else 0.0
    if not 0 <= second_advance <= .10:
        raise ValueError("PAIR_SECOND_ADVANCE_M must be in [0, 0.10] m")
    second_x = float(lo[0] + hi[0] - first_x - second_advance)
    if people == 2:
        d.qpos[a.joint("other__gr1_mobile_x").qposadr[0]] = second_x
    import json

    (out / "stance.json").write_text(
        json.dumps(
            {
                "modified_table_geoms": edits,
                "table_lo": lo.tolist(),
                "table_hi": hi.tolist(),
                "first_base_x": first_x,
                "second_base_x": second_x,
                "second_advance_m": second_advance,
                "first_base_edge_clearance": float(lo[0] - first_x),
                "second_base_edge_clearance": float(second_x - hi[0]),
            },
            indent=2,
        )
    )
    if people == 2:
        d.qpos[a.joint("other__gr1_mobile_y").qposadr[0]] = 0
        d.qpos[a.joint("other__gr1_mobile_yaw").qposadr[0]] = np.pi
    from cooke.utils.mujoco_utils import calc_mujoco_ctrl_from_qpos

    d.ctrl[:] = calc_mujoco_ctrl_from_qpos(a, d.qpos)
    mujoco.mj_forward(a, d)
    for stack in (scene_config or {}).get('initial_stacks', []):
        place_initial_stack(a, d, stack['support_body'], stack['item_bodies'])
    assert keep_robot == any(a.body(i).name == "robot_rig" for i in range(a.nbody))
    return a, b, d
