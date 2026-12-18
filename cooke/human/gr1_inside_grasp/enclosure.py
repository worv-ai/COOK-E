"""Isolated, read-only grasp-part enclosure geometry for assisted trials.

Candidate scoring uses copied MuJoCo FK. Actual-state scoring reads the given
FK and never substitutes an ideal palm/object pose. Both use one frozen,
object-local sampled part; this is an appearance metric, not force closure.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from cooke.human.gr1_pick_place.robot_model import body_matrix
from cooke.robot.panda_handover import body_descendants

HERE = Path(__file__).resolve().parent
THRESHOLD_FILE = HERE / "thresholds.json"
PART_ANNOTATIONS = HERE / "part_annotations.json"
FINGERS = ("thumb", "index", "middle", "ring", "little")


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _group(model, geom, hand="r"):
    name = model.body(int(model.geom_bodyid[geom])).name or ""
    if name == f"{hand}h_palm":
        return "palm"
    for prefix, group in (
        (f"{hand}h_th", "thumb"),
        (f"{hand}h_ff", "index"),
        (f"{hand}h_mf", "middle"),
        (f"{hand}h_rf", "ring"),
        (f"{hand}h_lf", "little"),
    ):
        if name.startswith(prefix):
            return group
    return None



import weakref
_HAND_GEOM_GROUPS = weakref.WeakKeyDictionary()


def _hand_geom_groups(model, hand):
    hands = _HAND_GEOM_GROUPS.setdefault(model, {})
    if hand not in hands:
        hands[hand] = tuple((g, group) for g in range(model.ngeom)
                            if (group := _group(model, g, hand)) is not None)
    return hands[hand]

from contextvars import ContextVar

_TRACE_SURFACES = ContextVar("trace_surfaces", default=None)


def _local_samples(model, geom, limit=48):
    cache = _TRACE_SURFACES.get()
    if cache is None:
        return _uncached_local_samples(model, geom, limit)
    key = (model, int(geom), limit)
    if key not in cache:
        cache[key] = _uncached_local_samples(model, geom, limit)
    return cache[key]


def _uncached_local_samples(model, geom, limit=48):
    """Deterministic collision-surface samples in geom coordinates."""
    kind = int(model.geom_type[geom])
    size = np.asarray(model.geom_size[geom], float)
    if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
        mesh = int(model.geom_dataid[geom])
        first, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        points = np.asarray(model.mesh_vert[first : first + count], float)
        face_start, face_count = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
        if face_count:
            faces = np.asarray(model.mesh_face[face_start : face_start + face_count], int)
            if faces.min() >= 0 and faces.max() < count:
                points = np.vstack((points, points[faces].mean(axis=1)))
    elif kind == int(mujoco.mjtGeom.mjGEOM_BOX):
        corners = np.asarray(
            [[x * size[0], y * size[1], z * size[2]] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float
        )
        faces = np.vstack((np.eye(3) * size, -np.eye(3) * size))
        points = np.vstack((corners, faces))
    elif kind in (int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)):
        directions = np.vstack(
            (
                np.eye(3),
                -np.eye(3),
                np.asarray([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) / math.sqrt(3),
            )
        )
        points = directions * (size[0] if kind == int(mujoco.mjtGeom.mjGEOM_SPHERE) else size)
    elif kind in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
        angles = np.linspace(0, 2 * math.pi, 12, endpoint=False)
        circle = np.c_[np.cos(angles), np.sin(angles)] * size[0]
        points = np.asarray([[x, y, z] for z in (-size[1], 0, size[1]) for x, y in circle], float)
        if kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            points = np.vstack((points, [[0, 0, -size[1] - size[0]], [0, 0, size[1] + size[0]]]))
    else:
        return np.empty((0, 3), float)
    if len(points) > limit:
        points = points[np.linspace(0, len(points) - 1, limit, dtype=int)]
    return points


def _world_samples(model, data, geom):
    local = _local_samples(model, geom)
    if not len(local):
        return local
    return np.asarray(data.geom_xpos[geom]) + local @ data.geom_xmat[geom].reshape(3, 3).T


def _frame_points(world, frame):
    return (np.asarray(world) - frame[:3, 3]) @ frame[:3, :3]


def _target_geoms(model, object_name):
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "prop_" + object_name)
    if root < 0:
        return -1, []
    bodies = set(body_descendants(model, root))
    geoms = np.flatnonzero(
        np.isin(model.geom_bodyid, list(bodies)) &
        ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
    ).tolist()
    return root, geoms


def _geometry_digest(model, geoms):
    """Hash compiled collision geometry, including referenced mesh vertices."""
    digest = hashlib.sha256()
    for geom in geoms:
        digest.update((model.geom(geom).name or "").encode())
        digest.update(np.asarray([model.geom_type[geom], model.geom_dataid[geom]], np.int64).tobytes())
        for values in (model.geom_size[geom], model.geom_pos[geom], model.geom_quat[geom]):
            digest.update(np.asarray(values, np.float64).tobytes())
        if int(model.geom_type[geom]) == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh = int(model.geom_dataid[geom])
            start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            digest.update(np.asarray(model.mesh_vert[start : start + count], np.float64).tobytes())
            start, count = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
            digest.update(np.asarray(model.mesh_face[start : start + count], np.int32).tobytes())
    return digest.hexdigest()


_MIRROR_PROBES = {}


def _mirrored_left_surface(model, data):
    """v10-U1: the left hand's surface samples in its palm frame = the right hand's samples at the same finger values,
    x-mirrored. The GR1 hands are exact mirrors (fingertip error 0 at equal joint values), but the left meshes order their
    vertices differently, so sampling them directly gave a different 48-point subset and different inside fractions
    (red_bottle_1: 0.72 vs 0.61 for a 0-mm-symmetric bottle). Mirroring keeps the metric identical for both hands."""
    probe = _MIRROR_PROBES.get(id(model))
    if probe is None or probe[0] is not model:
        probe = _MIRROR_PROBES[id(model)] = (model, mujoco.MjData(model))
    probe = probe[1]
    probe.qpos[:] = data.qpos
    for j in range(model.njnt):
        name = model.joint(j).name or ""
        if name.startswith("lh_"):
            probe.qpos[int(model.jnt_qposadr[model.joint("rh_" + name[3:]).id])] = data.qpos[int(model.jnt_qposadr[j])]
    mujoco.mj_kinematics(model, probe)
    groups = _hand_surface(model, probe, body_matrix(probe, model.body("rh_palm").id), "r")
    return {name: points * np.array([-1.0, 1.0, 1.0]) for name, points in groups.items()}


def _hand_surface(model, data, palm_frame, hand="r"):
    if hand == "l":
        return _mirrored_left_surface(model, data)
    groups = {name: [] for name in ("palm", *FINGERS)}
    for geom, group in _hand_geom_groups(model, hand):
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        points = _world_samples(model, data, geom)
        if len(points):
            groups[group].append(_frame_points(points, palm_frame))
    return {name: np.vstack(parts) if parts else np.empty((0, 3), float) for name, parts in groups.items()}


def _invalid(reason, *, patch=None):
    return {
        "valid": False,
        "pass": False,
        "reason": reason,
        "reason_codes": [reason],
        "score": float("inf"),
        "smooth_loss": float("inf"),
        "patch_sha256": None if patch is None else patch.get("sha256"),
    }


def _palm_box_penetration(model, data, safety_world, hand="r"):
    """Exact box SDF for the compiled palm collision shell of the given hand (v10-U1: either hand)."""
    depths = []
    for geom, group in _hand_geom_groups(model, hand):
        if group != "palm" or not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        if int(model.geom_type[geom]) != int(mujoco.mjtGeom.mjGEOM_BOX):
            return None
        local = (safety_world - data.geom_xpos[geom]) @ data.geom_xmat[geom].reshape(3, 3)
        outside = np.abs(local) - model.geom_size[geom]
        sdf = np.linalg.norm(np.maximum(outside, 0), axis=1) + np.minimum(np.max(outside, axis=1), 0)
        depths.append(max(0.0, -float(np.min(sdf))))
    return max(depths) if depths else None


def _thresholds():
    if not THRESHOLD_FILE.exists():
        return None
    payload = json.loads(THRESHOLD_FILE.read_text())
    content = {key: value for key, value in payload.items() if key != "sha256"}
    if payload.get("status") != "frozen" or payload.get("sha256") != _digest(content):
        raise ValueError("invalid_frozen_enclosure_thresholds")
    return payload


def _score_current(model, data, patch):
    if patch.get("status") != "ok" or patch.get("hand") not in ("r", "l"):
        return _invalid("invalid_frozen_patch", patch=patch)
    hand = patch["hand"]
    if _digest({key: value for key, value in patch.items() if key != "sha256"}) != patch.get("sha256"):
        return _invalid("patch_hash_mismatch", patch=patch)
    root, geoms = _target_geoms(model, patch["object_name"])
    if root < 0 or not geoms:
        return _invalid("target_missing_from_model", patch=patch)
    if (
        _digest([(int(g), model.geom(g).name, int(model.geom_type[g])) for g in geoms])
        != patch["model_geometry_signature"]
    ):
        return _invalid("target_geometry_mismatch", patch=patch)
    palm = body_matrix(data, model.body(f"{hand}h_palm").id)
    obj = body_matrix(data, root)
    points_obj = np.asarray(patch["points_object_m"], float)
    safety_obj = np.asarray(patch["safety_points_object_m"], float)
    if points_obj.ndim != 2 or points_obj.shape[1] != 3 or len(points_obj) < 8:
        return _invalid("empty_or_malformed_part", patch=patch)
    points_world = points_obj @ obj[:3, :3].T + obj[:3, 3]
    safety_world = safety_obj @ obj[:3, :3].T + obj[:3, 3]
    points = _frame_points(points_world, palm)
    groups = _hand_surface(model, data, palm, hand)
    if not len(groups["palm"]) or not len(groups["thumb"]) or not any(len(groups[x]) for x in FINGERS[1:]):
        return _invalid("missing_palm_or_opposing_digit", patch=patch)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "grasp_site")
    if site < 0:
        return _invalid("missing_grasp_site", patch=patch)
    if hand == "r":
        site_local = _frame_points(np.asarray(data.site_xpos[site])[None, :], palm)[0]
    else:
        site_local = np.asarray(model.site_pos[site], float) * np.array([-1.0, 1.0, 1.0])
    palm_points = groups["palm"]
    palm_face = palm_points[int(np.argmin(np.linalg.norm(palm_points - site_local, axis=1)))]
    volar = site_local - palm_face
    volar_norm = float(np.linalg.norm(volar))
    if volar_norm < 0.003:
        return _invalid("ambiguous_volar_direction", patch=patch)
    volar /= volar_norm
    patch_center = np.mean(points, axis=0)
    thumb_tree = cKDTree(groups["thumb"])
    thumb_dist, thumb_indices = thumb_tree.query(points)
    thumb_patch_idx = int(np.argmin(thumb_dist))
    thumb_witness = groups["thumb"][int(thumb_indices[thumb_patch_idx])]
    best = None
    for group in FINGERS[1:]:
        if not len(groups[group]):
            continue
        distances, indices = cKDTree(groups[group]).query(points)
        patch_idx = int(np.argmin(distances))
        candidate = (float(distances[patch_idx]), group, groups[group][int(indices[patch_idx])])
        if best is None or candidate[0] < best[0]:
            best = candidate
    digit_gap, digit_name, digit_witness = best
    opposition = digit_witness - thumb_witness
    span = float(np.linalg.norm(opposition))
    if span < 0.005:
        return _invalid("collapsed_opposition_span", patch=patch)
    opposition /= span
    along = (points - thumb_witness) @ opposition
    margin = np.minimum(along, span - along)
    volar_depth = (points - palm_face) @ volar
    segment_distance = np.linalg.norm(
        (points - thumb_witness) - np.clip(along / span, 0, 1)[:, None] * (digit_witness - thumb_witness), axis=1
    )
    volar_ok = volar_depth >= 0.002
    aperture_ok = (margin >= 0.002) & (segment_distance <= 0.035)
    inside = volar_ok & aperture_ok
    thumb_vector = thumb_witness - patch_center
    digit_vector = digit_witness - patch_center
    cosine = float(
        np.dot(thumb_vector, digit_vector) / max(np.linalg.norm(thumb_vector) * np.linalg.norm(digit_vector), 1e-12)
    )
    penetration = _palm_box_penetration(model, data, safety_world, hand)
    if penetration is None:
        return _invalid("unsupported_palm_collision_shell", patch=patch)
    values = {
        "volar_fraction": float(np.mean(volar_ok)),
        "aperture_fraction": float(np.mean(aperture_ok)),
        "inside_fraction": float(np.mean(inside)),
        "thumb_patch_gap_m": float(thumb_dist[thumb_patch_idx]),
        "best_digit_patch_gap_m": digit_gap,
        "opposition_margin_m": float(np.median(margin)),
        "opposition_cosine": cosine,
        "palm_penetration_m": float(penetration),
    }
    nominal = {
        "min_volar_fraction": 0.5,
        "min_inside_fraction": 0.35,
        "max_thumb_gap_m": 0.012,
        "max_digit_gap_m": 0.008,
        "min_opposition_margin_m": 0.002,
        "max_opposition_cosine": -0.3,
        "max_palm_penetration_m": 0.003,
    }
    objective = (
        2 * max(0, nominal["min_volar_fraction"] - values["volar_fraction"])
        + 3 * max(0, nominal["min_inside_fraction"] - values["inside_fraction"])
        + 40 * max(0, values["thumb_patch_gap_m"] - nominal["max_thumb_gap_m"])
        + 30 * max(0, values["best_digit_patch_gap_m"] - nominal["max_digit_gap_m"])
        + 20 * max(0, nominal["min_opposition_margin_m"] - values["opposition_margin_m"])
        + max(0, values["opposition_cosine"] - nominal["max_opposition_cosine"])
        + 100 * max(0, values["palm_penetration_m"] - nominal["max_palm_penetration_m"])
    )
    thresholds = _thresholds()
    failures = []
    if thresholds is not None:
        limits = thresholds["limits"]
        for field, rule in limits.items():
            if field not in values:
                raise ValueError(f"invalid_enclosure_threshold_field:{field}")
            if "min" in rule and values[field] < rule["min"]:
                failures.append("min_" + field)
            if "max" in rule and values[field] > rule["max"]:
                failures.append("max_" + field)
    return {
        "valid": True,
        "pass": None if thresholds is None else not failures,
        "reason": "thresholds_unfrozen" if thresholds is None else (failures[0] if failures else "inside_grasp_pass"),
        "reason_codes": ["thresholds_unfrozen"] if thresholds is None else failures,
        "score": float(objective),
        "smooth_loss": float(objective),
        "patch_sha256": patch["sha256"],
        "threshold_sha256": None if thresholds is None else thresholds["sha256"],
        "opposition_basis": "sampled_surface_witness_vectors_not_contact_normals",
        "palm_penetration_basis": "sampled_target_surface_exact_authored_palm_box_sdf",
        "volar_unit_palm": volar.tolist(),
        "opposition_axis_palm": opposition.tolist(),
        "best_digit_group": digit_name,
        "patch_center_palm_m": patch_center.tolist(),
        "palm_face_anchor_palm_m": palm_face.tolist(),
        "thumb_witness_palm_m": thumb_witness.tolist(),
        "digit_witness_palm_m": digit_witness.tolist(),
        "opposition_span_m": span,
        **values,
    }


def score_state(model, data, patch):
    """Score the actual supplied FK state without ideal-pose substitution."""
    return _score_current(model, data, patch)


