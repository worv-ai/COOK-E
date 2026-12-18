"""Replace dish cylinder colliders with close convex prisms, retaining MULTICCD.

MuJoCo 3.13.0 produces spurious cylinder/box manifold depths in the recorded
cracker-dish incident (related upstream issue google-deepmind/mujoco#3733).
Disabling MULTICCD globally fixes that impulse but regresses thin-food support;
do not change that global setting. Only dish collision cylinders are converted.
Rendered geometry, collision masks, materials, mass, inertia and drives remain.
"""

import math
import re
import xml.etree.ElementTree as ET


def replace_dish_cylinders(root, model, sides=96):
    """Return converted geom names; preserve every body's original inertia."""
    if sides < 32:
        raise ValueError("Dish prism requires at least 32 sides")
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    changed = []
    for body in root.iter("body"):
        name = body.get("name", "")
        if not re.fullmatch(r"prop_(?:sauce_bowl_[hr]_\d+|cracker_source_[hr]_\d+|plate_[123])(?:_object)?", name):
            continue
        bid = model.body(name).id
        for geom in body.findall("geom"):
            gname = geom.get("name")
            if not gname:
                continue
            gid = model.geom(gname).id
            if geom.get("type") != "cylinder" or not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
                continue
            if body.find("inertial") is None:
                ET.SubElement(body, "inertial", pos=" ".join(map(str, model.body_ipos[bid])),
                              quat=" ".join(map(str, model.body_iquat[bid])),
                              mass=str(model.body_mass[bid]),
                              diaginertia=" ".join(map(str, model.body_inertia[bid])))
            radius, half_height = model.geom_size[gid, :2]
            vertices = [(radius * math.cos(i * 2 * math.pi / sides),
                         radius * math.sin(i * 2 * math.pi / sides), z)
                        for z in (-half_height, half_height) for i in range(sides)]
            mesh = gname + "_contact_prism"
            ET.SubElement(asset, "mesh", name=mesh,
                          vertex=" ".join(str(v) for xyz in vertices for v in xyz))
            geom.set("type", "mesh")
            geom.set("mesh", mesh)
            geom.attrib.pop("size", None)
            changed.append(dict(geom=gname, radius_m=float(radius), sides=sides,
                                max_radial_difference_m=float(radius * (1 - math.cos(math.pi / sides)))))
    if not changed:
        raise ValueError("No expected dynamic dish cylinders found")
    return changed

