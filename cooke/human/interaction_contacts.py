"""Resolve explicit skill contact targets without appliance-specific names."""

import mujoco


def interaction_geoms(model, targets):
    """Named body/joint subtrees or exact geoms; missing names are errors.

    Use geoms for a rigid touch button with no articulated joint. A joint target
    includes its moving descendants, never the appliance's parent housing.
    An explicit body target also covers unnamed collision shapes in that body.
    """
    allowed = set()
    for name in targets.get("geoms", ()):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid < 0:
            raise ValueError(f"Unknown interaction geom: {name}")
        allowed.add(gid)
    roots = []
    for name in targets.get("bodies", ()):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid <= 0:
            raise ValueError(f"Unknown or world interaction body: {name}")
        roots.append(bid)
    for name in targets.get("joints", ()):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"Unknown interaction joint: {name}")
        roots.append(int(model.jnt_bodyid[jid]))
    for root in roots:
        for gid, body in enumerate(model.geom_bodyid):
            while body and body != root:
                body = int(model.body_parentid[body])
            if body == root:
                allowed.add(gid)
    return allowed
