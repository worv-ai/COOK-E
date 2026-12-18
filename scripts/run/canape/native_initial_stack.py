"""Prepare predecessor layers for a one-shot atomic before the actor moves.

This fixture helper queries native MuJoCo collision geometry. It never runs a
human release aid, anchors an object, or modifies the acting robot's policy.
Only the initial state is set; the subsequent grasp and placement are physical.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from scripts.run.canape.collision_geometry import collision_cloud, collision_geoms


def native_initial_stack(model, data, support, items, target_xy):
    """Place initial predecessor poses using native contact queries, without integration."""
    xy = np.asarray(target_xy, float)
    if xy.shape != (2,) or not np.all(np.isfinite(xy)):
        raise ValueError("target_xy must be two finite world coordinates")
    supports = set(map(int, collision_geoms(model, model.body(support).id)))
    cloud = collision_cloud(model, data, model.body(support).id)
    top, floor = float(cloud[:, 2].max()), float(cloud[:, 2].min())
    audit = []
    for name in items:
        body = model.body(name).id
        joint = int(model.body_jntadr[body])
        if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("Initial stack item must be a free body")
        adr, dof = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
        points = collision_cloud(model, data, body)
        center = (points.min(0) + points.max(0)) / 2
        height = float(np.ptp(points[:, 2]))
        data.qpos[adr : adr + 2] += xy - center[:2]
        data.qpos[adr + 2] += top + 0.0005 - points[:, 2].min()
        data.qvel[dof : dof + 6] = 0
        target_geoms = set(map(int, collision_geoms(model, body)))

        def contacts():
            found = []
            for contact in data.contact[: data.ncon]:
                a, b = int(contact.geom1), int(contact.geom2)
                if a in target_geoms and b in supports:
                    up = -float(contact.frame[2])
                elif b in target_geoms and a in supports:
                    up = float(contact.frame[2])
                else:
                    continue
                found.append(dict(geoms=[a, b], gap_m=float(contact.dist), upward_normal=up))
            return found

        for step in range(math.ceil((top - floor + height + 0.01) / 0.0005) + 1):
            mujoco.mj_forward(model, data)
            hits = contacts()
            if any(hit["upward_normal"] >= 0.5 for hit in hits):
                break
            if hits:
                raise ValueError("Only side contacts beneath requested initial stack XY")
            data.qpos[adr + 2] -= 0.0005
        else:
            raise ValueError("No native collision support beneath initial stack")
        first_contacts = hits
        for _ in range(8):
            hits = contacts()
            penetration = max((max(0.0, -hit["gap_m"]) for hit in hits), default=0.0)
            if penetration <= 1e-9:
                break
            data.qpos[adr + 2] += penetration + 0.0005
            mujoco.mj_forward(model, data)
        else:
            raise ValueError("Cannot remove initial native support penetration")
        points = collision_cloud(model, data, body)
        audit.append(
            dict(
                item=name,
                samples=step + 1,
                bottom_m=float(points[:, 2].min()),
                centre=((points.min(0) + points.max(0)) / 2).tolist(),
                physics_steps=0,
                query_contacts=first_contacts,
                final_contacts=contacts(),
            )
        )
        supports |= target_geoms
        top = float(points[:, 2].max())
    return audit
