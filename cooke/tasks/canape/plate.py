"""Final Canapé serving evidence for a base already in direct contact with its menu plate."""

import mujoco
import numpy as np

from cooke.tasks.canape.skills import DISH_NAME
from cooke.kitchen.props import PREFIX


MATERIAL_WEIGHT_FRACTION = 0.05


def fixture_geoms(model, serving_plates, containers):
    """Work surfaces and supply dishes, excluding the menu plates themselves."""
    supply = {row["body"] for kind in ("bowl", "tray") for row in containers.get(kind, ())}
    for body in range(model.nbody):
        name = (model.body(body).name or "").removeprefix(PREFIX)
        if DISH_NAME.fullmatch(name) or name == "decor_serving_tray":
            supply.add(body)
    roots = model.body_rootid[model.geom_bodyid]
    fixture = (model.body_weldid[model.geom_bodyid] == 0) | np.isin(roots, list(supply))
    for plate in serving_plates.values():
        fixture[plate["geoms"]] = False
    return fixture


def fixture_supported_bases(model, data, base_bodies, fixture):
    """Collect bases whose weight is carried in part by a non-menu fixture."""
    if not base_bodies:
        return set()
    contacts = data.contact[:data.ncon]
    a, b = contacts.geom1, contacts.geom2
    roots = model.body_rootid[model.geom_bodyid]
    base = np.isin(roots, list(base_bodies))
    select = (base[a] & fixture[b]) | (base[b] & fixture[a])
    loads = {}
    force = np.empty(6)
    for j in np.flatnonzero(select):
        c = contacts[j]
        target, other, sign = (a[j], b[j], -1) if base[a[j]] else (b[j], a[j], 1)
        mujoco.mj_contactForce(model, data, j, force)
        upward = sign * (c.frame.reshape(3, 3)[:, 2] @ force[:3])
        key = (roots[target], roots[other])
        loads[key] = loads.get(key, 0.0) + upward
    upwards = {}
    for (body, _), load in loads.items():
        upwards[body] = upwards.get(body, 0.0) + max(0.0, load)
    gravity = abs(model.opt.gravity[2])
    return {body for body, load in upwards.items()
            if load > MATERIAL_WEIGHT_FRACTION * model.body_subtreemass[body] * gravity}


def centre_over_plate(model, data, centre, plate_geoms):
    """Intersect the vertical through the base centre with the live collision shapes."""
    down = np.array([0.0, 0.0, -1.0])
    origin = np.array(centre, dtype=float)
    for geom in plate_geoms:
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        origin[2] = data.geom_xpos[geom, 2] + model.geom_rbound[geom] + 0.001
        kind = model.geom_type[geom]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            hit = mujoco.mj_rayMesh(model, data, geom, origin, down)
        else:
            hit = mujoco.mju_rayGeom(data.geom_xpos[geom], data.geom_xmat[geom], model.geom_size[geom],
                                     origin, down, kind)
        if hit >= 0:
            return True
    return False
