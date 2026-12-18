"""Material footprint/extent from the compiled collision geometry (square box or round cylinder cracker).

``size_xyz_m`` stays the material's bounding [x, y, thickness]. A round material's actual circle replaces the
bounding square only where the square would over-claim space (board containment, stack overlap, rod protrusion,
pinch offsets). Derived from the native geom, never from object names.
"""

from itertools import product

import mujoco
import numpy as np

_RING = np.linspace(0.0, 2 * np.pi, 32, endpoint=False)


def collision_cylinder(model, body):
    """The single colliding cylinder that represents a round material body, else None."""
    start, count = int(model.body_geomadr[body]), int(model.body_geomnum[body])
    colliding = [g for g in range(start, start + count) if model.geom_contype[g] or model.geom_conaffinity[g]]
    if len(colliding) == 1 and model.geom_type[colliding[0]] == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return colliding[0]
    return None


def round_points(model, data, geom):
    """World points of both rim circles of a cylinder geom."""
    r, h = (float(v) for v in model.geom_size[geom, :2])
    local = np.array([[r * np.cos(t), r * np.sin(t), s * h] for s in (-1, 1) for t in _RING])
    return data.geom_xpos[geom] + local @ data.geom_xmat[geom].reshape(3, 3).T


def footprint_points(model, data, body, size, center):
    """World corner/rim points whose XY hull is the material footprint."""
    geom = collision_cylinder(model, body)
    if geom is not None:
        return round_points(model, data, geom)
    rotation = data.xmat[body].reshape(3, 3)
    return (np.array(list(product((-1, 1), repeat=3))) * np.asarray(size) / 2) @ rotation.T + center


def half_extent(model, data, body, size, direction):
    """Half extent of the material along a world direction (exact for box and cylinder)."""
    u = np.asarray(direction, float)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    geom = collision_cylinder(model, body)
    if geom is not None:
        r, h = (float(v) for v in model.geom_size[geom, :2])
        a = abs(float(data.geom_xmat[geom].reshape(3, 3)[:, 2] @ u))
        return r * np.sqrt(max(0.0, 1 - a * a)) + h * a
    rotation = data.xmat[body].reshape(3, 3)
    return float(np.abs(rotation.T @ u) @ (np.asarray(size, float) / 2))


def in_plane_limit(model, body, size, local_xy, margin):
    """Clip a local in-plane offset to the material face minus ``margin`` (circle for a round material)."""
    geom = collision_cylinder(model, body)
    local_xy = np.asarray(local_xy, float)
    if geom is not None:
        radius = max(0.0, float(model.geom_size[geom, 0]) - margin)
        norm = float(np.linalg.norm(local_xy))
        return local_xy if norm <= radius else local_xy * (radius / max(norm, 1e-12))
    limit = np.maximum(0.0, np.asarray(size, float)[:2] / 2 - margin)
    return np.clip(local_xy, -limit, limit)
