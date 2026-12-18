"""Robot start bases in the GR1/world frame.

With ``--gr1-base mobile`` / ``--panda-base mobile`` each robot stands on planar base joints (x, y, yaw). A scenario or
layout file may give a robot's start base as a world pose instead of joint values::

    robots:
      gr1:   {base: {xy: [0.0, 0.9], yaw: 0.0}}
      panda: {base: {xy: [1.55, 0.9], yaw: 3.1416}}

``xy`` is the base body's position and ``yaw`` its heading (its x axis) in the GR1/world frame, the frame every other
placement uses (GR1's default start), so moving a robot never moves anything else. The scene builder turns the pose
into the base joint values of the home keyframe (:func:`solve_base`); the layout editor moves the robots with it.
"""

import math

import mujoco
import numpy as np

BASE_JOINTS = {
    "gr1": ("gr1_mobile_x", "gr1_mobile_y", "gr1_mobile_yaw"),
    "panda": ("panda_mobile_joint_mobile_forward", "panda_mobile_joint_mobile_side", "panda_mobile_joint_mobile_yaw"),
}
LABELS = {"gr1": "GR1", "panda": "Panda"}
BASE_FLAGS = {"gr1": "--gr1-base mobile", "panda": "--panda-base mobile"}


def base_joints(model, robot: str) -> list[int] | None:
    """The robot's base joint ids (x, y, yaw), or None when the scene has no mobile base for it."""
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in BASE_JOINTS[robot]]
    return ids if all(i >= 0 for i in ids) else None


def base_body(model, robot: str) -> int:
    """The body the last base joint moves (the robot's base; everything else of the robot hangs below it)."""
    return int(max(model.jnt_bodyid[j] for j in base_joints(model, robot)))


def heading(xmat) -> float:
    rotation = np.asarray(xmat, float).reshape(3, 3)
    return math.atan2(rotation[1, 0], rotation[0, 0])


def base_pose(model, data, robot: str) -> tuple[np.ndarray, float]:
    """(xy, yaw) of the robot's base in the world frame, as ``data`` is."""
    body = base_body(model, robot)
    return data.xpos[body, :2].copy(), heading(data.xmat[body])


def solve_base(model, robot: str, xy, yaw: float, qpos) -> dict[str, float]:
    """Base joint values that put the robot's base at world ``xy`` / ``yaw``, the other joints as in ``qpos``.

    Newton steps on the forward kinematics, so it holds whatever the joints' order and axes (the Panda's forward /
    side joints run in its mount's frame)."""
    ids = base_joints(model, robot)
    if ids is None:
        raise ValueError(f"robots.{robot}.base needs a mobile base ({BASE_FLAGS[robot]})")
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    adr = model.jnt_qposadr[ids]
    target = np.array([float(xy[0]), float(xy[1]), float(yaw)])

    def pose():
        mujoco.mj_kinematics(model, data)
        position, turn = base_pose(model, data, robot)
        return np.array([*position, turn])

    current = pose()
    for _ in range(20):
        error = target - current
        error[2] = math.remainder(error[2], 2 * math.pi)
        if np.abs(error).max() < 1e-9:
            break
        jacobian = np.empty((3, 3))
        for k in range(3):
            data.qpos[adr[k]] += 1e-6
            moved = pose()
            data.qpos[adr[k]] -= 1e-6
            step = moved - current
            step[2] = math.remainder(step[2], 2 * math.pi)
            jacobian[:, k] = step / 1e-6
        data.qpos[adr] += np.linalg.lstsq(jacobian, error, rcond=None)[0]
        current = pose()
    return {model.joint(j).name: float(data.qpos[a]) for j, a in zip(ids, adr)}


def subtree(model, body: int) -> list[int]:
    bodies = {body}
    for b in range(body + 1, model.nbody):
        if model.body_parentid[b] in bodies:
            bodies.add(b)
    return sorted(bodies)


def footprint(model, data, robot: str, below: float) -> tuple[np.ndarray, np.ndarray]:
    """(centre, half) in the base's frame of the robot's collision geoms lower than ``below`` (world z): its legs and
    feet, or its mobile base, which could start inside the island; the arms reach over the worktop by design."""
    body = base_body(model, robot)
    bodies = subtree(model, body)
    rotation = data.xmat[body].reshape(3, 3)
    points = []
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], dtype=float)
    for g in range(model.ngeom):
        if model.geom_bodyid[g] not in bodies or not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        centre, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        corners = (centre + signs * half) @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        corners = corners[corners[:, 2] < below]
        if len(corners):
            points.append((corners - data.xpos[body]) @ rotation)
    if not points:
        return np.zeros(2), np.full(2, 0.25)
    points = np.concatenate(points)[:, :2]
    low, high = points.min(axis=0), points.max(axis=0)
    return (low + high) / 2, np.maximum((high - low) / 2, 0.05)
