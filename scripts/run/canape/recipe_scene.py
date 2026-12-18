"""Build the six-canape supply layout from an expanded v2 scene.

Changes are the cheese/ham supply arrangement, repaired finger bounds and the
phantom-contact manifold workaround. Output is separate from the source; all
food remains dynamic after initialization.
Run scene generation and validation inside Slurm.
"""
import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from scripts.run.canape.repair_yam_finger_scene import repair
from scripts.run.canape.collision_geometry import collision_cloud
from scripts.run.canape.contact_manifold import replace_dish_cylinders


def build(source, out, settle_s=3.0):
    source, out = Path(source).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    repaired = out / "finger_repaired.xml"
    repair(source, repaired)
    old = mujoco.MjModel.from_xml_path(str(repaired))
    tree = ET.parse(repaired)
    root = tree.getroot()
    contact_shapes = replace_dish_cylinders(root, old)
    parents = {c: p for p in root.iter() for c in p}
    removed = []
    for body in list(root.iter("body")):
        name = body.get("name", "")
        match = re.fullmatch(r"prop_(ham|cheese)_[hr]_(\d+)", name)
        if match and int(match[2]) > 4:
            parents[body].remove(body)
            removed.append(name)
    for section in ("contact", "equality", "sensor", "tendon", "actuator"):
        for parent in root.findall(section):
            for child in list(parent):
                if any(value.startswith(tuple(removed)) for value in child.attrib.values()):
                    parent.remove(child)
    for keyframe in root.findall("keyframe"):
        root.remove(keyframe)
    tmp = out / "unsettled.xml"
    tree.write(tmp, encoding="unicode")
    model = mujoco.MjModel.from_xml_path(str(tmp))
    data = mujoco.MjData(model)
    for j in range(model.njnt):
        previous = old.joint(model.joint(j).name).id
        count = {0: 7, 1: 4}.get(int(model.jnt_type[j]), 1)
        data.qpos[model.jnt_qposadr[j]:model.jnt_qposadr[j] + count] = (
            old.key_qpos[0, old.jnt_qposadr[previous]:old.jnt_qposadr[previous] + count])
    mujoco.mj_forward(model, data)
    stacks = []
    for side in ("h", "r"):
        for ingredient, dish_index in (("cheese", 5), ("ham", 6)):
            dish = model.body(f"prop_sauce_bowl_{side}_{dish_index}").id
            geoms = [g for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]] == dish
                     and (model.geom_contype[g] or model.geom_conaffinity[g])
                     and model.geom(g).name in {c["geom"] for c in contact_shapes}]
            if not geoms:
                raise ValueError("Expected the inspected flat dish floor")
            floor_tops = []
            for g in geoms:
                mesh_id = int(model.geom_dataid[g])
                start, count = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
                vertices = model.mesh_vert[start:start + count]
                world = vertices @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
                floor_tops.append(float(world[:, 2].max()))
            top = max(floor_tops)
            xy = data.xpos[dish, :2].copy()
            for stack in range(2):
                z = top
                names = []
                for level in range(2):
                    name = f"{ingredient}_{side}_{2 * stack + level + 1}"
                    b = model.body("prop_" + name).id
                    adr = int(model.jnt_qposadr[model.body_jntadr[b]])
                    data.qpos[adr:adr + 7] = [0, 0, 0, 1, 0, 0, 0]
                    mujoco.mj_forward(model, data)
                    cloud = collision_cloud(model, data, b)
                    lo, hi = cloud.min(0), cloud.max(0)
                    target = np.r_[xy + [0, (-1 if stack == 0 else 1) * .027], z + .00005]
                    data.qpos[adr:adr + 3] = target - np.r_[(lo[:2] + hi[:2]) / 2, lo[2]]
                    z += float(hi[2] - lo[2]) + .00005
                    names.append(name)
                stacks.append(dict(dish=model.body(dish).name, names=names))
    fixed = [j for j in range(model.njnt) if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    q = np.concatenate([np.arange(model.jnt_qposadr[j], model.jnt_qposadr[j] +
                                 (4 if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL else 1)) for j in fixed])
    v = np.concatenate([np.arange(model.jnt_dofadr[j], model.jnt_dofadr[j] +
                                 (3 if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL else 1)) for j in fixed])
    hold = data.qpos[q].copy()
    mujoco.mj_forward(model, data)
    initial = {n: data.xpos[model.body("prop_" + n).id].copy() for s in stacks for n in s["names"]}
    for _ in range(round(settle_s / model.opt.timestep)):
        data.qpos[q], data.qvel[v] = hold, 0
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    report = dict(source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  removed=removed, stacks=stacks, settle_s=settle_s, items={},
                  contact_shapes=contact_shapes)
    for stack in stacks:
        for name in stack["names"]:
            b = model.body("prop_" + name).id
            shift = float(np.linalg.norm(data.xpos[b, :2] - initial[name][:2]))
            tilt = float(np.degrees(np.arccos(np.clip(data.xmat[b, 8], -1, 1))))
            report["items"][name] = dict(xyz=data.xpos[b].tolist(), shift_mm=shift * 1000, tilt_deg=tilt)
            if shift > .003 or tilt > 3:
                raise ValueError(f"Supply stack unstable: {name}, {shift=}, {tilt=}")
    bodies = {b.get("name"): b for b in root.iter("body")}
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            adr = model.jnt_qposadr[j]
            body = bodies[model.body(model.jnt_bodyid[j]).name]
            body.set("pos", " ".join(map(str, data.qpos[adr:adr + 3])))
            body.set("quat", " ".join(map(str, data.qpos[adr + 3:adr + 7])))
    key = ET.SubElement(ET.SubElement(root, "keyframe"), "key", name="home")
    key.set("qpos", " ".join(map(str, data.qpos)))
    tree.write(out / "scene.xml", encoding="unicode")
    mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    report["scene_sha256"] = hashlib.sha256((out / "scene.xml").read_bytes()).hexdigest()
    (out / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--settle-s", type=float, default=3.)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.out, args.settle_s), indent=2))
