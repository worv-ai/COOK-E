"""Live collision geometry for single-prop grasp and placement proposals.

Poses use world metres and wxyz quaternions. Proposals are conservative: an
empty list means that this geometric screen found no supported clear pose.
"""

from dataclasses import dataclass
import math
import os

import mujoco
import numpy as np

from .types import Goal


_SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def spread_footprint_centres(low, high, item_low, item_high, count, gap=.004):
    """Reserve non-overlapping rectangular footprints on a support surface.

    Return body-origin XY targets, or no slots when the requested layer cannot
    fit. These are placement proposals, not evidence of physical support.
    """
    low, high, item_low, item_high = map(np.asarray, (low, high, item_low, item_high))
    size = item_high - item_low
    options = []
    for nx in range(1, count + 1):
        ny = math.ceil(count / nx)
        centres = np.array([[x, y] for x in range(nx) for y in range(ny)], float)[:count]
        centres *= size + gap
        centres -= (centres.min(0) + centres.max(0)) / 2
        extent = centres.max(0) - centres.min(0) + size
        if np.all(extent <= high - low):
            options.append((float(np.max(extent / (high - low))), centres))
    if not options:
        return np.empty((0, 2))
    centres = min(options, key=lambda x: x[0])[1]
    return centres + (low + high) / 2 - (item_low + item_high) / 2


def _descendants(model, root):
    found = {root}
    for body in range(root + 1, model.nbody):
        if int(model.body_parentid[body]) in found:
            found.add(body)
    return found


def _geom_corners(model, data, geom):
    """World corners of a conservative collision box, including mesh offsets."""
    kind = int(model.geom_type[geom])
    half = np.asarray(model.geom_size[geom], float).copy()
    offset = np.zeros(3)
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = int(model.geom_dataid[geom])
        start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        vertices = model.mesh_vert[start : start + count]
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        offset, half = (low + high) / 2, (high - low) / 2
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        half[:] = half[0]
    elif kind in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
        half = np.array([half[0], half[0], half[1] + (half[0] if kind == mujoco.mjtGeom.mjGEOM_CAPSULE else 0)])
    elif kind == mujoco.mjtGeom.mjGEOM_PLANE:
        half = np.array([4.0, 4.0, 0.001])
    rotation = data.geom_xmat[geom].reshape(3, 3)
    return data.geom_xpos[geom] + (offset + _SIGNS * half) @ rotation.T


def _quat_matrix(quat):
    result = np.zeros(9)
    mujoco.mju_quat2Mat(result, np.asarray(quat, float))
    return result.reshape(3, 3)


def _yaw(quat):
    matrix = _quat_matrix(quat)
    return math.atan2(matrix[1, 0], matrix[0, 0])


def _xy_overlap(a, b, clearance=0.0):
    """XY separating-axis test for two 3D point clouds."""
    a, b = np.asarray(a)[:, :2], np.asarray(b)[:, :2]
    for points in (a, b):
        for edge in (points[1] - points[0], points[2] - points[0], points[4] - points[0]):
            axis = np.array([-edge[1], edge[0]])
            norm = np.linalg.norm(axis)
            if norm < 1e-9:
                continue
            axis /= norm
            ap, bp = a @ axis, b @ axis
            if ap.max() + clearance < bp.min() or bp.max() + clearance < ap.min():
                return False
    return True


@dataclass(frozen=True)
class ObjectInfo:
    name: str
    body_id: int
    joint_id: int
    qpos_adr: int
    geom_ids: tuple[int, ...]
    local_bounds: np.ndarray
    local_corners: np.ndarray

    def world_pose(self, model, data):
        """Current body pose (xyz, wxyz), which follows the live MuJoCo data."""
        return np.r_[data.xpos[self.body_id], data.xquat[self.body_id]].copy()

    def corners_at(self, pose):
        pose = np.asarray(pose, float)
        return pose[:3] + self.local_corners @ _quat_matrix(pose[3:]).T


def collect_objects(model, data, config):
    """Collect active free tabletop props named by the scenario configuration."""
    result = {}
    for name, spec in (config.get("objects") or {}).items():
        if spec.get("parked") or spec.get("removed") or spec.get("kind") == "fixture":
            continue
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "prop_" + name)
        if body < 0:
            continue
        bodies = _descendants(model, body)
        joints = [
            j
            for j in range(model.njnt)
            if int(model.jnt_bodyid[j]) == body and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
        ]
        if len(joints) != 1:
            continue
        geoms = tuple(
            g
            for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) in bodies and (model.geom_contype[g] or model.geom_conaffinity[g])
        )
        if not geoms:
            continue
        rotation = data.xmat[body].reshape(3, 3)
        corners = np.concatenate([_geom_corners(model, data, g) for g in geoms])
        local = (corners - data.xpos[body]) @ rotation
        result[name] = ObjectInfo(
            name,
            body,
            joints[0],
            int(model.jnt_qposadr[joints[0]]),
            geoms,
            np.stack([local.min(axis=0), local.max(axis=0)]),
            local,
        )
    return result


def _region(model, data, config, name):
    spec = (config.get("stations") or {}).get(name)
    if spec is not None and spec.get("removed"):
        raise ValueError(f"Inactive placement region: {name}")
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"prop_{name}_region")
    if site < 0:
        raise ValueError(f"Unknown compiled placement region: {name}")
    center = data.site_xpos[site, :2].copy()
    rotation = data.site_xmat[site].reshape(3, 3)[:2, :2]
    half = np.asarray(spec["size"], float) / 2 if spec is not None else model.site_size[site, :2].copy()
    return site, center, rotation, half


def _collision_groups(model):
    groups = np.zeros(6, np.uint8)
    collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    groups[np.unique(model.geom_group[collidable])] = 1
    return groups


def _support_height(
    model,
    data,
    point,
    target_body,
    region_body=None,
    groups=None,
    allow_free_support=False,
    own_bodies=None,
    max_height=None,
):
    """Raycast the actual physical surface beneath a proposed footprint sample."""
    origin = np.asarray(point, float)
    direction = np.array([0.0, 0.0, -1.0])
    if groups is None:
        groups = _collision_groups(model)
    if own_bodies is None:
        own_bodies = _descendants(model, target_body)
    if region_body is not None and not isinstance(region_body, set):
        region_body = _descendants(model, region_body)
    best = None
    candidates = range(model.ngeom)
    if os.environ.get("GR1_VECTOR_SUPPORT") == "1":
        delta = origin - data.geom_xpos
        radius = model.geom_rbound
        physical = ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
        physical &= groups[model.geom_group].astype(bool)
        physical &= ~np.isin(model.geom_bodyid, list(own_bodies))
        near = ((delta[:, 0] ** 2 + delta[:, 1] ** 2 <= (radius + 1e-7) ** 2)
                & (delta[:, 2] >= -radius - 1e-8))
        candidates = np.flatnonzero(physical & (near | (model.geom_type == int(mujoco.mjtGeom.mjGEOM_PLANE))))
    for candidate in candidates:
        if (
            int(model.geom_bodyid[candidate]) in own_bodies
            or not (model.geom_contype[candidate] or model.geom_conaffinity[candidate])
            or not groups[int(model.geom_group[candidate])]
        ):
            continue
        kind = int(model.geom_type[candidate])
        if kind != int(mujoco.mjtGeom.mjGEOM_PLANE):
            delta = origin - data.geom_xpos[candidate]
            radius = float(model.geom_rbound[candidate])
            if float(np.dot(delta[:2], delta[:2])) > (radius + 1e-8) ** 2 or delta[2] < -radius:
                continue
        candidate_normal = np.empty(3)
        if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
            distance = mujoco.mj_rayMesh(model, data, candidate, origin, direction, candidate_normal)
        elif kind == int(mujoco.mjtGeom.mjGEOM_HFIELD):
            distance = mujoco.mj_rayHfield(model, data, candidate, origin, direction, candidate_normal)
        else:
            distance = mujoco.mju_rayGeom(
                data.geom_xpos[candidate],
                data.geom_xmat[candidate],
                model.geom_size[candidate],
                origin,
                direction,
                kind,
                candidate_normal,
            )
        if max_height is not None and distance >= 0 and origin[2] - distance > max_height + 1e-9:
            continue
        if distance >= 0 and (best is None or distance < best[0]):
            best = (float(distance), candidate, candidate_normal.copy())
    if best is None:
        return None
    distance, geom, normal = best
    if normal[2] < 0.65:
        return None
    body = int(model.geom_bodyid[geom])
    if region_body is not None and body not in region_body:
        return None
    if region_body is None and body != 0 and not allow_free_support:
        root = int(model.body_rootid[body])
        if any(
            model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
            for j in range(model.body_jntadr[root], model.body_jntadr[root] + model.body_jntnum[root])
        ):
            return None
    return origin[2] - distance


def _supported(
    model, data, info, pose, region_body=None, check_pose_height=False, site_z=None, allow_free_support=False
):
    corners = info.corners_at(pose)
    bottom = float(corners[:, 2].min())
    low, high = corners[:, :2].min(axis=0), corners[:, :2].max(axis=0)
    samples = [
        *corners[:, :2],
        *[np.array([x, y]) for x in np.linspace(low[0], high[0], 5) for y in np.linspace(low[1], high[1], 5)],
    ]
    heights = []
    groups = _collision_groups(model)
    own_bodies = _descendants(model, info.body_id)
    for xy in samples:
        z = _support_height(
            model,
            data,
            np.r_[xy, bottom + 0.08],
            info.body_id,
            region_body,
            groups,
            allow_free_support,
            own_bodies,
            max_height=bottom + 0.02 if check_pose_height else None,
        )
        if z is None:
            return None
        heights.append(z)
    if max(heights) - min(heights) > 0.012:
        return None
    height = float(np.median(heights))
    if site_z is not None and abs(height - site_z) > 0.12:
        return None
    if check_pose_height and abs(bottom - height) > 0.02:
        return None
    return height


def _clear(model, data, info, pose):
    corners = info.corners_at(pose)
    low, high = corners[:, 2].min(), corners[:, 2].max()
    own = _descendants(model, info.body_id)
    broad_overlap = False
    for geom in range(model.ngeom):
        body = int(model.geom_bodyid[geom])
        if body in own or not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        other = _geom_corners(model, data, geom)
        if high <= other[:, 2].min() + 0.002 or low >= other[:, 2].max() - 0.002:
            continue
        if _xy_overlap(corners, other, clearance=0.003):
            broad_overlap = True
            break
    if not broad_overlap:
        return True
    probe = mujoco.MjData(model)
    mujoco.mj_copyData(probe, model, data)
    probe.qpos[info.qpos_adr : info.qpos_adr + 7] = pose
    mujoco.mj_forward(model, probe)
    own_geoms = set(info.geom_ids)
    for contact in probe.contact:
        g1, g2 = map(int, contact.geom)
        if (g1 in own_geoms) == (g2 in own_geoms):
            continue
        if contact.dist < -0.002:
            return False
    return True


def _stack_height(model, data, info, pose, support_bodies, *, check_pose_height=True):
    """Highest sampled support below a footprint whose COM is supported.

    Height queries propose a landing pose. Pose checks also require the existing
    2cm vertical proximity. Both use the same named supports and support polygon;
    physical preflight still verifies release and stability.
    """
    from scipy.spatial import ConvexHull, QhullError

    allowed = set()
    for name in support_bodies:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body < 0:
            return None
        allowed.update(_descendants(model, body))
    own = _descendants(model, info.body_id)
    allowed -= own
    corners = info.corners_at(pose)
    bottom = float(corners[:, 2].min())
    low, high = corners[:, :2].min(0), corners[:, :2].max(0)
    groups = _collision_groups(model)
    supported = []
    counts = np.maximum(5, 2 * np.ceil((high - low) / .01).astype(int) + 1)
    for x in np.linspace(low[0], high[0], counts[0]):
        for y in np.linspace(low[1], high[1], counts[1]):
            z = _support_height(model, data, np.array([x, y, bottom + .08]),
                                info.body_id, allowed, groups, True, own,
                                max_height=bottom + .02 if check_pose_height else None)
            if z is not None and (not check_pose_height or abs(bottom - z) <= .02):
                supported.append([x, y, z])
    if len(supported) < 3:
        return None
    current = info.world_pose(model, data)
    local_com = _quat_matrix(current[3:]).T @ (data.subtree_com[info.body_id] - current[:3])
    com = np.asarray(pose[:3]) + _quat_matrix(pose[3:]) @ local_com
    try:
        hull = ConvexHull(np.asarray(supported)[:, :2])
    except QhullError:
        return None
    if not np.all(hull.equations[:, :2] @ com[:2] + hull.equations[:, 2] <= 1e-9):
        return None
    return float(np.max(np.asarray(supported)[:, 2]))


def placement_candidates(model, data, config, object_name, goal: Goal, seed=0):
    """Deterministic supported placements; an exact requested pose is never altered."""
    objects = collect_objects(model, data, config)
    if object_name not in objects:
        raise ValueError(f"Unknown active free prop: {object_name}")
    if goal.object_name != object_name:
        raise ValueError("Goal object does not match the requested prop")
    info = objects[object_name]
    if goal.pose is not None:
        pose = np.asarray(goal.pose, float).copy()
        if goal.support_bodies or goal.support_body:
            supported = _stack_height(model, data, info, pose, goal.support_bodies or [goal.support_body]) is not None
        else:
            supported = _supported(model, data, info, pose, check_pose_height=True, allow_free_support=True) is not None
        if not supported or not _clear(model, data, info, pose):
            return []
        return [pose]
    site, center, rotation, half = _region(model, data, config, goal.region)
    site_body = int(model.site_bodyid[site])
    support_body = (
        site_body
        if model.body_jntnum[site_body] and model.jnt_type[model.body_jntadr[site_body]] == mujoco.mjtJoint.mjJNT_FREE
        else None
    )
    current = info.world_pose(model, data)
    current_yaw = _yaw(current[3:])
    offsets = [
        (0.0, 0.0),
        (0.0, 0.45),
        (0.0, -0.45),
        (0.45, 0.0),
        (-0.45, 0.0),
        (0.45, 0.45),
        (0.45, -0.45),
        (-0.45, 0.45),
        (-0.45, -0.45),
    ]
    rng = np.random.default_rng(seed)
    tail = offsets[1:]
    rng.shuffle(tail)
    offsets = offsets[:1] + tail
    candidates = []
    for turn in (0.0, math.pi / 2, -math.pi / 2, math.pi):
        yaw = math.atan2(rotation[1, 0], rotation[0, 0]) + turn
        quat = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        rotated = info.local_corners @ _quat_matrix(quat).T
        for dx, dy in offsets:
            xy = center + rotation @ (half * np.array([dx, dy]))
            pose = np.r_[xy, data.site_xpos[site, 2], quat]
            corners = xy + rotated[:, :2]
            local = (corners - center) @ rotation
            if np.any(np.abs(local) > half - 0.003):
                continue
            pose[2] = data.site_xpos[site, 2] - rotated[:, 2].min()
            height = _supported(
                model, data, info, pose, region_body=support_body, site_z=float(data.site_xpos[site, 2])
            )
            if height is None:
                continue
            pose[2] = height - rotated[:, 2].min() + 0.002
            if not _clear(model, data, info, pose):
                continue
            cost = np.linalg.norm(pose[:2] - current[:2]) + 0.06 * abs(math.remainder(yaw - current_yaw, 2 * math.pi))
            candidates.append((cost, pose))
    candidates.sort(key=lambda item: item[0])
    return [pose for _, pose in candidates[:12]]


