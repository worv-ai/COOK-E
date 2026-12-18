"""Write a new scene with YAM's disconnected finger collision boxes repaired.

Existing recorded scenes remain immutable. Only the pad/body box bounds change;
the original mesh, drives, masses, friction, recipe and policy are preserved.
"""
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from cooke.kitchen.mesh_slice_bounds import clipped_vertices


def repaired_bounds(model, prefix):
    """Same 24.5 mm distal split as the asset builder, in YAM finger-local Z."""
    visual = model.geom(prefix + "_visual_0").id
    mesh = int(model.geom_dataid[visual])
    vertices = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
    faces = model.mesh_face[model.mesh_faceadr[mesh]:model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[visual])
    vertices = vertices @ rotation.reshape(3, 3).T + model.geom_pos[visual]
    pad, body = (model.geom(prefix + suffix).id for suffix in ("_pad", "_body"))
    for geom in (pad, body):
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX or not np.allclose(model.geom_quat[geom], [1, 0, 0, 0]):
            raise ValueError("Expected canonical YAM finger-local axis-aligned boxes")
    low = float(model.geom_pos[pad, 2] - model.geom_size[pad, 2])
    high = float(model.geom_pos[body, 2] + model.geom_size[body, 2])
    split = low + 0.0245
    bounds = {}
    for geom, lo, hi in ((pad, low - 1e-6, split), (body, split, high + 1e-6)):
        points = clipped_vertices(vertices, faces, 2, lo, hi)
        minimum, maximum = points.min(0), points.max(0)
        bounds[model.geom(geom).name] = dict(pos=(minimum + maximum) / 2, size=(maximum - minimum) / 2)
    return bounds


def repair(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    tree = ET.parse(source)
    root = tree.getroot()
    if root.find(".//include") is not None:
        raise ValueError("Pass an expanded scene XML, not one containing includes")
    model = mujoco.MjModel.from_xml_path(str(source))
    changes = {}
    for body in root.iter("body"):
        prefix = body.get("name", "")
        if not (prefix.startswith("yam_") and prefix.endswith(("_tip_left", "_tip_right"))):
            continue
        for name, bounds in repaired_bounds(model, prefix).items():
            element = body.find(f"geom[@name='{name}']")
            if element is None:
                raise ValueError(f"Missing explicit collider {name}")
            old = {key: element.get(key) for key in bounds}
            for key, value in bounds.items():
                element.set(key, " ".join(f"{float(v):.12g}" for v in value))
            changes[name] = dict(old=old, new={key: value.tolist() for key, value in bounds.items()})
    if not changes:
        raise ValueError("No canonical YAM finger boxes found")
    compiler = root.find("compiler")
    for kind in ("mesh", "texture", "hfield"):
        directory = "" if compiler is None else compiler.get(kind + "dir", compiler.get("assetdir", ""))
        for element in root.findall(f"asset/{kind}[@file]"):
            path = Path(element.get("file"))
            if not path.is_absolute():
                element.set("file", str((source.parent / directory / path).resolve()))
    destination.parent.mkdir(parents=True, exist_ok=True)
    tree.write(destination, encoding="unicode")
    candidate = mujoco.MjModel.from_xml_path(str(destination))
    for field in ("body_mass", "body_inertia", "body_ipos", "actuator_gainprm", "actuator_biasprm",
                  "geom_friction", "geom_contype", "geom_conaffinity", "key_qpos"):
        if not np.array_equal(getattr(model, field), getattr(candidate, field)):
            raise ValueError(f"Unexpected change outside collision geometry: {field}")
    report = dict(source=str(source), destination=str(destination), changes=changes,
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  candidate_sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
    destination.with_suffix(".repair.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(repair(args.source, args.destination)))


if __name__ == "__main__":
    main()
