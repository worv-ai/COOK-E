"""Task-owned physical pose facts, with world metres and wxyz quaternions.

The broad-face contract is independent of contact normals and horizontal yaw.
Snapshots describe observations, never recommended placements or recovery plans.
"""

from __future__ import annotations

import hashlib

import numpy as np

VERSION = "smores-broad-face-v1"


def material_defects(snapshot):
    """Product-invalid material observations, excluding unproven route overlaps."""
    return [row for row in snapshot.get("defects", ())
            if row.get("kind") in ("unsupported_face", "off_board", "food_overlap")]


def face_policy(runtime):
    return (((getattr(runtime, "package", {}) or {}).get("runtime") or {}).get("assembly") or {}).get(
        "broad_face", {})


def broad_face(rotation, dimensions):
    """Either equivalent broad face is allowed; dimensions identify the thin axis."""
    axis = int(np.argmin(np.asarray(dimensions, float)))
    normal = np.asarray(rotation, float).reshape(3, 3)[:, axis]
    return dict(local_thin_axis=axis, normal_world=normal.tolist(),
                tilt_from_horizontal_deg=float(np.degrees(np.arccos(np.clip(abs(normal[2]), 0, 1)))))


def material_face_status(runtime, name, support):
    """Require a flat receiving broad face, not merely an upward contact load."""
    cfg = face_policy(runtime)
    if not cfg.get("enabled", False) or name not in runtime.materials:
        return dict(enabled=False, satisfied=True)
    tilt = float(cfg["max_tilt_deg"])
    relative = float(cfg["max_relative_tilt_deg"])
    if not (0 <= tilt < 90 and 0 <= relative < 90):
        raise ValueError("broad-face tolerances must be finite angles in [0,90)")
    rotation = runtime.data.xmat[runtime.body(name)].reshape(3, 3)
    own = broad_face(rotation, runtime.materials[name]["size_xyz_m"])
    if support in runtime.materials:
        receiving = broad_face(runtime.data.xmat[runtime.body(support)].reshape(3, 3),
                               runtime.materials[support]["size_xyz_m"])
    else:
        marsh = next((it["marshmallow"] for it in runtime.items.values() if it["marshmallow"] == support), None)
        if marsh:
            receiving = broad_face(runtime.data.xmat[runtime.body(marsh)].reshape(3, 3),
                                   runtime.resolved["marshmallow"]["size_m"])
        else:
            geoms = runtime.support.support_geoms(runtime, support)
            if not geoms:
                return dict(enabled=True, satisfied=False, reason="receiving_face_unknown", object_id=name,
                            support_id=support, face=own, policy_version=VERSION)
            geom = min(geoms)
            receiving = broad_face(runtime.data.geom_xmat[geom].reshape(3, 3), runtime.model.geom_size[geom])
    dot = abs(float(np.dot(own["normal_world"], receiving["normal_world"])))
    angle = float(np.degrees(np.arccos(np.clip(dot, 0, 1))))
    ok = (own["tilt_from_horizontal_deg"] <= tilt and receiving["tilt_from_horizontal_deg"] <= tilt
          and angle <= relative)
    return dict(enabled=True, satisfied=bool(ok), reason="flat_broad_face" if ok else "unsupported_face",
                policy_version=VERSION, object_id=name, support_id=support, face=own, receiving_face=receiving,
                relative_tilt_deg=angle, max_tilt_deg=tilt, max_relative_tilt_deg=relative)


def object_tracking(position, rotation, target_position, target_rotation):
    """Execution error to an authored world target; never a native product yaw rule."""
    actual, target = np.asarray(rotation).reshape(3, 3), np.asarray(target_rotation).reshape(3, 3)
    cosine = np.clip((np.trace(target.T @ actual) - 1) / 2, -1, 1)
    axis_cosine = np.clip(abs(float(actual[:, 0] @ target[:, 0])), 0, 1)
    return dict(position_world_m=np.asarray(position).tolist(), rotation_world=actual.tolist(),
                target_position_world_m=np.asarray(target_position).tolist(), target_rotation_world=target.tolist(),
                position_error_m=float(np.linalg.norm(np.asarray(position) - target_position)),
                rotation_error_deg=float(np.degrees(np.arccos(cosine))),
                undirected_axis_error_deg=float(np.degrees(np.arccos(axis_cosine))),
                scope="Human authored motion tracking; native goal permits free XY/yaw")


def obb_signed_separation(first, second):
    """SAT separation of two occupied OBBs; positive proves separation.

    Negative is the smallest overlap on separating axes, not Euclidean distance.
    No AABB-only or projection-only collision claim is made.
    """
    ra, rb = (np.asarray(row["rotation_world"], float).reshape(3, 3) for row in (first, second))
    delta = np.asarray(second["center_world_m"]) - first["center_world_m"]
    ha, hb = (np.asarray(row["half_size_m"], float) for row in (first, second))
    axes = [*ra.T, *rb.T, *(np.cross(a, b) for a in ra.T for b in rb.T)]
    gaps = []
    for axis in axes:
        norm = float(np.linalg.norm(axis))
        if norm < 1e-9:
            continue
        axis = axis / norm
        gaps.append(abs(float(delta @ axis)) - float(np.abs(axis @ ra) @ ha + np.abs(axis @ rb) @ hb))
    return max(gaps)


def build_pose_snapshot(runtime, attached=None, route_context=None):
    """Read current native geometry for A grounding and B recovery admission.

    route_context may contain occupied ``sweep_samples`` OBBs, ``action``,
    ``target``, ``payload_ids``, and ``intended_support_ids``. Samples can prove
    interference, but cannot certify the continuous path clear. Missing route
    geometry explicitly leaves route_status unknown.
    """
    from types import SimpleNamespace
    from cooke.evaluation.placement import placement_status

    held = set(runtime.attached() if attached is None else attached)
    now = float(runtime.data.time)
    leases = tuple(sorted((str(lid), str(lease.owner), tuple(lease.keys))
                          for lid, lease in runtime.claims.leases.items()))
    digest = hashlib.sha256(runtime.data.qpos.tobytes() + runtime.data.qvel.tobytes()
                            + runtime.data.eq_active.tobytes()
                            + repr((now, sorted(held), leases)).encode()).hexdigest()[:24]
    names = dict((name, src["kind"]) for name, src in runtime.materials.items())
    for it in runtime.items.values():
        names[it["skewer"]], names[it["marshmallow"]] = "skewer", "marshmallow"
    objects, defects = {}, []
    in_stack = {n for entry in runtime.sandwiches.values() for n in entry.values() if n in names}
    for name, kind in names.items():
        body = runtime.body(name)
        rotation, center = runtime.data.xmat[body].reshape(3, 3), runtime.pos(name)
        geoms = set(range(int(runtime.model.body_geomadr[body]),
                          int(runtime.model.body_geomadr[body] + runtime.model.body_geomnum[body])))
        support = placement_status(runtime.model, runtime.data, SimpleNamespace(body_id=body),
                                   released=name not in held,
                                   required_support_geoms=set(range(runtime.model.ngeom)) - geoms,
                                   history=runtime.history)
        if name in runtime.materials:
            dimensions = np.asarray(runtime.materials[name]["size_xyz_m"], float)
        elif kind == "marshmallow":
            dimensions = np.asarray(runtime.resolved["marshmallow"]["size_m"], float)
        else:
            dimensions = np.array([runtime.resolved["skewer"]["length_m"], 0., 0.])
        occupied = []
        for geom in sorted(geoms):
            if not (runtime.model.geom_contype[geom] or runtime.model.geom_conaffinity[geom]):
                continue
            typ = int(runtime.model.geom_type[geom])
            size = np.asarray(runtime.model.geom_size[geom]).copy()
            if typ == 6:
                half, basis = size, "exact_box"
            elif typ in (3, 5):
                half, basis = np.array([size[0], size[0], size[1] + (size[0] if typ == 3 else 0)]), "curved_shape_obb"
            elif typ == 2:
                half, basis = np.repeat(size[0], 3), "sphere_obb"
            else:
                half, basis = np.repeat(float(runtime.model.geom_rbound[geom]), 3), "bounding_sphere_obb"
            occupied.append(dict(geom_id=geom, center_world_m=runtime.data.geom_xpos[geom].tolist(),
                                 rotation_world=runtime.data.geom_xmat[geom].reshape(3, 3).tolist(),
                                 half_size_m=half.tolist(), geometry_basis=basis))
        owners = [str(a["id"]) for a in runtime.actors if name in a["human"].attached]
        if name in getattr(runtime, "external_held", ()):
            owners.append("robot")
        row = dict(kind=kind, world_pose=dict(position=center.tolist(), quaternion_wxyz=runtime.data.xquat[body].tolist()),
                   position=center.tolist(), dimensions=dimensions.tolist(), rotation_world=rotation.tolist(),
                   released=name not in held, held_by=owners, holder=owners[0] if len(owners) == 1 else None,
                   visible=None, visibility_basis="native geometry; no camera visibility proof",
                   settled=bool(runtime.history.stable(runtime.data, body)), support=support,
                   claims=sorted(runtime.claims.owners(name) | runtime.claims.owners("material/" + name)),
                   occupied_solids=occupied)
        if kind != "skewer":
            row["face_normal"] = broad_face(rotation, dimensions)
            if hasattr(runtime, "food_polygon"):
                row["board_footprint"] = runtime.food_polygon(name).tolist()
                row["on_board"] = bool(runtime.on_board(name))
            face = row["face_normal"]
            cfg = face_policy(runtime)
            if (kind in ("cracker", "chocolate") and cfg.get("enabled") and name not in held
                    and row.get("on_board") and support["support"]["supported"]
                    and face["tilt_from_horizontal_deg"] > float(cfg["max_tilt_deg"])):
                defects.append(dict(kind="unsupported_face", object_ids=[name], evidence=face,
                                    goal_effect="invalid_receiving_layer", severity="product_invalid"))
            if name in in_stack and row.get("on_board") is False:
                defects.append(dict(kind="off_board", object_ids=[name], evidence=row["board_footprint"],
                                    goal_effect="food_outside_board", severity="product_invalid"))
        objects[name] = row
    food_bodies = {runtime.body(name): name for name, kind in names.items() if kind != "skewer"}
    penetrations = {}
    for contact in runtime.data.contact[:runtime.data.ncon]:
        first, second = (int(runtime.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2))
        if first != second and first in food_bodies and second in food_bodies and contact.dist < -.003:
            pair = tuple(sorted((food_bodies[first], food_bodies[second])))
            penetrations[pair] = min(penetrations.get(pair, 0.), float(contact.dist))
    for pair, gap in penetrations.items():
        defects.append(dict(kind="food_overlap", object_ids=list(pair),
                            evidence=dict(native_contact_gap_m=gap, basis="actual native food penetration"),
                            goal_effect="no_food_penetration_failed", severity="product_invalid"))
    route_status = "unknown"
    route = route_context or {}
    for sample_index, sample in enumerate(route.get("sweep_samples") or ()):
        for name, row in objects.items():
            if name in set(route.get("payload_ids", ())) | set(route.get("intended_support_ids", ())):
                continue
            for solid in row["occupied_solids"]:
                gap = obb_signed_separation(sample, solid)
                if gap < 0:
                    exact = solid["geometry_basis"] == "exact_box" and sample.get("geometry_basis") == "exact_box"
                    defects.append(dict(kind="route_interference" if exact else "possible_route_interference",
                                        object_ids=[name], evidence=dict(action=route.get("action"), target=route.get("target"),
                                        sample_index=sample_index, sat_separation_m=gap,
                                        geometry_basis=solid["geometry_basis"]), goal_effect="none",
                                        severity="action_blocked" if exact else "requires_native_collision_check"))
                    if exact:
                        route_status = "blocked"
    landmarks = {}
    for key, target in (("shared_board", runtime.resolved.get("plating")), ("heater", runtime.resolved.get("grill"))):
        if target and target.get("center_xy_m") is not None:
            landmarks[key] = dict(position=[*target["center_xy_m"], float(runtime.surface)])
    actors = {}
    for actor in runtime.actors:
        human = actor.get("human")
        try:
            base = human.model.body("base").id
            actors[str(actor["id"])] = dict(position=human.data.xpos[base].tolist(),
                                            basis="current measured actor root in world metres")
        except (AttributeError, KeyError):
            pass
    if actors:
        landmarks["actors"] = actors
    return dict(version=VERSION, captured_sim_time_s=now, captured_sim_time=now,
                scene_token=digest, snapshot_id=digest, generation=digest, objects=objects, defects=defects,
                landmarks=landmarks, route_status=route_status,
                route_basis="sampled occupied OBBs; continuous clearance unproven" if route else "no concrete route supplied")
