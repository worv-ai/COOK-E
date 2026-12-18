"""Place fresh home props on their fixed collision supports before settling."""

from __future__ import annotations


import mujoco
import numpy as np



def _collision_low_point(model, data, geom):
    """World-space lowest point of one collision shape, including mesh vertices."""
    kind = int(model.geom_type[geom])
    center = np.asarray(data.geom_xpos[geom], float)
    rotation = np.asarray(data.geom_xmat[geom], float).reshape(3, 3)
    half = np.asarray(model.geom_size[geom], float)
    down_local = -rotation[2]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = int(model.geom_dataid[geom])
        first, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        vertices = model.mesh_vert[first : first + count]
        local = vertices[int(np.argmin(vertices @ rotation[2]))]
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
        local = -np.sign(rotation[2]) * half
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        local = down_local * half[0]
    elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        scaled = half * rotation[2]
        local = -(half * scaled) / np.linalg.norm(scaled)
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        radial = rotation[2, :2]
        length = float(np.linalg.norm(radial))
        local = np.array(
            [
                -half[0] * radial[0] / length if length else 0.0,
                -half[0] * radial[1] / length if length else 0.0,
                -half[1] * np.sign(rotation[2, 2]),
            ]
        )
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        local = down_local * half[0]
        local[2] -= half[1] * np.sign(rotation[2, 2])
    else:
        raise ValueError(f"Unsupported spawn collision geom type {kind} for geom {geom}")
    return center + rotation @ local


