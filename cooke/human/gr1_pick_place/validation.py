"""Find collision geometry beneath a candidate support point."""

import mujoco
import numpy as np


def _descendants(model, root):
    bodies = {root}
    for body in range(root + 1, model.nbody):
        if int(model.body_parentid[body]) in bodies:
            bodies.add(body)
    return bodies


def _ray_collision_geom(model, data, geom, origin, direction, normal):
    kind = int(model.geom_type[geom])
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        return mujoco.mj_rayMesh(model, data, int(geom), origin, direction, normal)
    if kind == mujoco.mjtGeom.mjGEOM_HFIELD:
        return mujoco.mj_rayHfield(model, data, int(geom), origin, direction, normal)
    return mujoco.mju_rayGeom(
        data.geom_xpos[geom], data.geom_xmat[geom], model.geom_size[geom], origin, direction, kind, normal
    )


def _support_surface(model, data, xy, start_z, target_body, forbidden_bodies=()):
    """Ray to collision support independent of render alpha; return height/body/geom."""
    excluded = _descendants(model, target_body) | set(forbidden_bodies)
    collision = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    origin = np.array([xy[0], xy[1], start_z], float)
    direction = np.array([0.0, 0.0, -1.0])
    radius = model.geom_rbound
    nearby = np.all(np.abs(data.geom_xpos[:, :2] - origin[:2]) <= radius[:, None], axis=1) & (
        data.geom_xpos[:, 2] - radius <= start_z
    )
    nearby |= model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
    candidates = np.flatnonzero(collision & nearby & ~np.isin(model.geom_bodyid, tuple(excluded)))
    normal = np.empty(3)
    nearest, result = float("inf"), None
    for geom in candidates:
        distance = _ray_collision_geom(model, data, geom, origin, direction, normal)
        if 0 <= distance < nearest and normal[2] >= 0.5:
            nearest = distance
            result = float(start_z - distance), int(model.geom_bodyid[geom]), int(geom)
    return result
