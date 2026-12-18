"""Copied-state placement planning and bounded release-pose projection.

World poses use xyz plus wxyz, and distances use metres. Planning helpers
propose goals before execution; they do not certify manipulation. The separate
project_rest_pose helper preserves the original scoring goal and only adjusts
the bounded release hold after the original-goal guard has passed.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cooke.human.gr1_pick_place.initialization import (
    _collision_low_point,
)
from cooke.human.gr1_pick_place.robot_model import (
    body_matrix,
    matrix_pose,
    pose_matrix,
)
from cooke.human.gr1_pick_place.validation import _support_surface
from cooke.human.gr1_pick_place import base_planner as _bp
from cooke.robot.panda_handover import body_descendants


class ProjectionUnavailable(ValueError):
    """The uniform projection exceeds the authorized bound or has no support."""


def angle_deg(a, b):
    return math.degrees(2 * math.acos(float(np.clip(abs(np.dot(a, b)), 0.0, 1.0))))


def _predict_rest_pose(model, data, info, goal_pose, *, seconds=2.0, watched_bodies=()):
    """Predict a placement's rest pose on copied data, without moving the live scene.

    This is a geometric planning probe, not an executed manipulation. It does
    not simulate the approach or restore Python fixture/task timers. Callers
    must verify the selected goal with the actual controller and task scorer.
    """
    goal_pose = np.asarray(goal_pose, float)
    if goal_pose.shape != (7,) or not np.isfinite(goal_pose).all() or not np.isclose(np.linalg.norm(goal_pose[3:]), 1):
        raise ValueError("Expected finite xyz + unit wxyz")
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Prediction duration must be positive")
    probe = mujoco.MjData(model)
    mujoco.mj_copyData(probe, model, data)
    joint = int(model.body_jntadr[info.body_id])
    if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE or model.jnt_qposadr[joint] != info.qpos_adr:
        raise ValueError("Rest prediction requires an object's free-joint root body")
    probe.qpos[info.qpos_adr:info.qpos_adr + 7] = goal_pose
    velocity_address = int(model.jnt_dofadr[joint])
    probe.qvel[velocity_address:velocity_address + 6] = 0
    mujoco.mj_forward(model, probe)
    ids = np.asarray(list(watched_bodies), dtype=int)
    initial_positions = data.xpos[ids].copy()
    initial_up = data.xmat[ids].reshape(-1, 3, 3)[:, :, 2].copy()
    movement = tilt = 0.0
    for _ in range(math.ceil(seconds / model.opt.timestep)):
        mujoco.mj_step(model, probe)
        if len(ids):
            movement = max(movement, float(np.linalg.norm(probe.xpos[ids] - initial_positions, axis=1).max()))
            up = probe.xmat[ids].reshape(-1, 3, 3)[:, :, 2]
            tilt = max(tilt, float(np.degrees(np.arccos(np.clip((up * initial_up).sum(axis=1), -1, 1))).max()))
    pose = info.world_pose(model, probe)
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(model, probe, mujoco.mjtObj.mjOBJ_XBODY, info.body_id, velocity, 0)
    return probe, dict(pose=pose.tolist(), rotation_shift_deg=angle_deg(pose[3:], goal_pose[3:]),
                translation_shift_m=float(np.linalg.norm(pose[:3] - goal_pose[:3])),
                linear_speed_m_s=float(np.linalg.norm(velocity[3:])), angular_speed_rad_s=float(np.linalg.norm(velocity[:3])),
                watched_max_move_m=movement, watched_max_tilt_deg=tilt,
                duration_s=float(probe.time - data.time), physics_timestep_s=float(model.opt.timestep))


def placement_candidates(model, data, info, region, supports, *, fractions=(-.2, 0., .2), yaw_step=45):
    """Sample placements relative to the current support footprint, not a run ID.

    Fractions scale the region's world XY bounding box. Each yaw's initial
    height follows the highest overlapping support, with a 2mm release gap.
    These are proposals; the settling screen and actual controller decide use.
    """
    if yaw_step <= 0 or 360 % yaw_step:
        raise ValueError("yaw_step must divide 360")
    box = region.corners_at(region.world_pose(model, data))
    low, high = box[:, :2].min(axis=0), box[:, :2].max(axis=0)
    centre, extent = (low + high) / 2, high - low
    support_boxes = [o.corners_at(o.world_pose(model, data)) for o in supports if o.body_id != info.body_id]
    for fx in fractions:
        for fy in fractions:
            for yaw in range(0, 360, yaw_step):
                quat = np.roll(Rotation.from_euler("z", yaw, degrees=True).as_quat(), 1)
                pose = np.r_[centre + extent * np.array([fx, fy]), 0., quat]
                corners = info.corners_at(pose)
                lo, hi = corners[:, :2].min(axis=0), corners[:, :2].max(axis=0)
                overlapping = [b for b in support_boxes
                               if np.all(hi > b[:, :2].min(axis=0)) and np.all(lo < b[:, :2].max(axis=0))]
                if not overlapping:
                    continue
                pose[2] = max(b[:, 2].max() for b in overlapping) + .002 - corners[:, 2].min()
                yield pose


def select_supported_goal(model, data, info, candidates, *, supports, cover=None,
                          cover_pose=None, seconds=2.0, max_move=.020, max_tilt=15.,
                          max_cover_angle=10., max_speed=.05):
    """Screen geometric goals, optionally checking a subsequent covering object.

    Candidates are world xyz/wxyz proposals supplied by the task's geometric
    placement region. No saved episode coordinates are used. The returned goal
    is selected BEFORE controller execution. This cannot certify reachability,
    hand contacts, task completion or historical safety.
    """
    if (cover is None) != (cover_pose is None):
        raise ValueError("Cover object and nominal cover pose must be supplied together")
    supports = list(supports)
    ids = [o.body_id for o in supports if o.body_id != info.body_id]
    rows = []
    for candidate in candidates:
        settled, prediction = _predict_rest_pose(model, data, info, candidate,
                                                 seconds=seconds, watched_bodies=ids)
        accepted = (prediction["watched_max_move_m"] <= max_move
                    and prediction["watched_max_tilt_deg"] <= max_tilt
                    and prediction["linear_speed_m_s"] <= max_speed
                    and prediction["translation_shift_m"] <= max_move)
        row = dict(proposal=np.asarray(candidate, float).tolist(),
                   placement=prediction, accepted=bool(accepted))
        if accepted and cover is not None:
            pose = np.asarray(cover_pose, float).copy()
            pose[2] = 0.
            below = [o for o in supports if o.body_id != info.body_id] + [info]
            floor = max(o.corners_at(o.world_pose(model, settled))[:, 2].max() for o in below)
            pose[2] = floor + .002 - cover.corners_at(pose)[:, 2].min()
            _, next_prediction = _predict_rest_pose(
                model, settled, cover, pose, seconds=seconds,
                watched_bodies=[o.body_id for o in below])
            row["cover"] = next_prediction
            row["accepted"] = bool(
                next_prediction["rotation_shift_deg"] <= max_cover_angle
                and next_prediction["translation_shift_m"] <= max_move
                and next_prediction["linear_speed_m_s"] <= max_speed
                and next_prediction["watched_max_move_m"] <= max_move
                and next_prediction["watched_max_tilt_deg"] <= max_tilt)
        rows.append(row)
    passing = [r for r in rows if r["accepted"]]
    best = min(passing, key=lambda r: (
        r.get("cover", {}).get("rotation_shift_deg", 0.),
        r["placement"]["watched_max_move_m"],
        r["placement"]["translation_shift_m"])) if passing else None
    return dict(goal_pose=None if best is None else best["placement"]["pose"],
                selected=best, candidates=rows, execution_verified=False)


def project_rest_pose(model, data, info, source_pose, original_goal):
    """Use settled-source pitch/roll, requested yaw, and exact compiled support."""
    source_pose = np.asarray(source_pose, float)
    original_goal = np.asarray(original_goal, float)
    if source_pose.shape != (7,) or original_goal.shape != (7,):
        raise ProjectionUnavailable("invalid_pose_shape")
    source_r = Rotation.from_quat(source_pose[[4, 5, 6, 3]])
    goal_r = Rotation.from_quat(original_goal[[4, 5, 6, 3]])
    source_yaw = source_r.as_euler("xyz")[2]
    goal_yaw = goal_r.as_euler("xyz")[2]
    rest_r = Rotation.from_euler("z", goal_yaw - source_yaw) * source_r
    quaternion = rest_r.as_quat()
    rest_pose = np.r_[original_goal[:3], quaternion[3], quaternion[:3]]
    rotation_shift = angle_deg(rest_pose[3:], original_goal[3:])
    if rotation_shift > 5.0 + 1e-8:
        raise ProjectionUnavailable(f"source_pitch_roll_shift_{rotation_shift:.6f}_deg")

    probe = mujoco.MjData(model)
    mujoco.mj_copyData(probe, model, data)
    free_to_body = np.linalg.inv(pose_matrix(data.qpos[info.qpos_adr : info.qpos_adr + 7])) @ body_matrix(
        data, info.body_id
    )
    desired_free = pose_matrix(rest_pose) @ np.linalg.inv(free_to_body)
    probe.qpos[info.qpos_adr : info.qpos_adr + 7] = matrix_pose(desired_free)
    mujoco.mj_forward(model, probe)

    target_bodies = body_descendants(model, info.body_id)
    geoms = [
        geom
        for geom in range(model.ngeom)
        if int(model.geom_bodyid[geom]) in target_bodies and (model.geom_contype[geom] or model.geom_conaffinity[geom])
    ]
    if not geoms:
        raise ProjectionUnavailable("target_has_no_collision_geometry")
    bottom = min(float(_collision_low_point(model, probe, geom)[2]) for geom in geoms)
    forbidden = set(body_descendants(model, model.body("base").id))
    for joint in range(model.njnt):
        if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        body = int(model.jnt_bodyid[joint])
        if body != info.body_id and not any(t in (model.body(body).name or "") for t in _bp.SUPPORT_FREE_TOKENS):
            forbidden.update(body_descendants(model, body))
    support = _support_surface(
        model,
        probe,
        original_goal[:2],
        max(float(original_goal[2] + 0.3), bottom + 0.12),
        info.body_id,
        forbidden,
    )
    if support is None:
        raise ProjectionUnavailable("no_support_below_goal")
    support_height, support_body, support_geom = support
    support_name = model.body(support_body).name or ""
    if not any(t in support_name for t in set(_bp.SUPPORT_FIXED_TOKENS) | set(_bp.SUPPORT_FREE_TOKENS)):
        raise ProjectionUnavailable(f"unsupported_surface_{support_name}")
    z_shift = float(support_height - bottom)
    rest_pose[2] += z_shift
    translation_shift = float(np.linalg.norm(rest_pose[:3] - original_goal[:3]))
    if translation_shift > 0.005 + 1e-8:
        raise ProjectionUnavailable(f"support_z_shift_{translation_shift:.6f}_m")
    return rest_pose, {
        "source_yaw_deg": math.degrees(source_yaw),
        "goal_yaw_deg": math.degrees(goal_yaw),
        "translation_shift_m": translation_shift,
        "rotation_shift_deg": rotation_shift,
        "z_shift_m": z_shift,
        "bottom_before_projection_world_z_m": bottom,
        "support_height_world_z_m": float(support_height),
        "support_body": support_name,
        "support_geom": model.geom(support_geom).name,
        "original_goal_world_xyz_wxyz": original_goal.tolist(),
        "rest_pose_world_xyz_wxyz": rest_pose.tolist(),
    }
