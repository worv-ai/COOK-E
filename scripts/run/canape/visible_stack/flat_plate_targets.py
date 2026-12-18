"""Human-only free-space proposals from actual visible base footprints.

No logical slot coordinates and no pose changes. Reserve space for remaining
bases geometrically; final full-pose planner still checks native contacts.
"""

import numpy as np
from scipy.spatial import ConvexHull
from .visual_interface_gap import triangles
from scripts.run.canape.collision_geometry import collision_cloud


def recipe_envelope(model, data, item, base_shape):
    """Reserve future toppings, without placing them or changing success rules.

    A cucumber fits beside another cucumber while its offset shrimp can block
    the later lemon. Use the actual meshes in the inspected recipe poses, with
    their collision-footprint centres as references, just like the release
    planner. This is only a human motion proposal, never an SE predicate.
    """
    if not item.startswith("cucumber_"):
        return base_shape
    from .flat_recipe_pose import SHRIMP_OFFSET, SHRIMP_ROLL_DEG
    from .flat_recipe_pose import LEMON_OFFSET, LEMON_YAW_DEG

    shapes = [base_shape]
    for kind, offset, degrees, axis in (
        ("feta", (0.0, 0.0, 0.0), 0.0, "z"),
        ("shrimp", SHRIMP_OFFSET, SHRIMP_ROLL_DEG, "x"),
        ("lemon", LEMON_OFFSET, LEMON_YAW_DEG, "z"),
    ):
        names = [
            model.body(i).name
            for i in range(model.nbody)
            if (model.body(i).name or "").startswith("prop_" + kind + "_")
        ]
        if not names and kind == "lemon":
            continue
        if not names:
            raise ValueError("missing future recipe mesh: " + kind)
        body = model.body(sorted(names)[0]).id
        name = model.body(body).name.removeprefix("prop_")
        rotation = data.xmat[body].reshape(3, 3)
        visual = (triangles(model, data, name).reshape(-1, 3) - data.xpos[body]) @ rotation
        native = (collision_cloud(model, data, body) - data.xpos[body]) @ rotation
        a = np.deg2rad(degrees)
        c, s = np.cos(a), np.sin(a)
        pose = (
            np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
            if axis == "x"
            else np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        )
        visual, native = visual @ pose.T, native @ pose.T
        centre = (native.min(0) + native.max(0)) / 2
        shapes.append((np.concatenate([visual, native]) - centre + np.asarray(offset))[:, :2])
    return polygon(np.concatenate(shapes))


def polygon(points):
    p = np.unique(np.round(np.asarray(points, float), 9), axis=0)
    return p[ConvexHull(p).vertices]


def normals(p):
    edges = np.roll(p, -1, axis=0) - p
    n = np.stack([-edges[:, 1], edges[:, 0]], axis=1)
    return n / np.linalg.norm(n, axis=1)[:, None]


def separation(p, q):
    axes = np.concatenate([normals(p), normals(q)])
    pp, qq = p @ axes.T, q @ axes.T
    return float(np.maximum(qq.min(0) - pp.max(0), pp.min(0) - qq.max(0)).max())


def loose_plate_food(state, plate, *, exclude=()):
    """Observed loose food blocks a new footprint without consuming a recipe ID.

    Held food belongs to the shared motion guard. Existing recipe layers are
    represented by their base footprint; source-dish contents are not loose
    plate food even if their dish was moved over a serving plate.
    """
    canape = state.get("canape") or {}
    rows = [row for row in canape.get("slots", {}).values() if row.get("plate") == plate]
    bound = {name for row in rows for name in [row.get("base"), *row.get("members", [])] if name}
    candidates = {
        name
        for key in ("plate_food", "plate_clutter", "plate_crowding", "plate_restorable")
        for name in canape.get(key, {}).get(plate, [])
    }
    holders, where = state.get("holders") or {}, state.get("where") or {}
    candidates.update(name for name, location in where.items() if location == "plate:" + plate)
    return sorted(
        name
        for name in candidates - bound - set(exclude)
        if not holders.get(name) and not str(where.get(name, "")).startswith("bowl:")
    )


def proposals(
    model,
    data,
    *,
    actor,
    plate,
    item,
    occupied,
    preferred,
    flat_radius=0.080,
    reserve_three=True,
    target_count=3,
    obstacles=(),
):
    if not actor.startswith("person"):
        raise ValueError("human motion proposals only")
    if not 0.06 <= flat_radius <= 0.09:
        raise ValueError("explicit inspected plate radius required")
    if len(set(occupied)) != len(occupied) or item in occupied:
        raise ValueError("unique occupied bases excluding carried item required")
    if item in obstacles:
        raise ValueError("carried item cannot obstruct its own footprint")
    if target_count not in (1, 2, 3):
        raise ValueError("supported menu count is one to three")
    if len(occupied) >= target_count:
        raise ValueError("menu plate already has its required bases")
    b = model.body("prop_" + plate).id
    origin = data.xpos[b]
    rot = data.xmat[b].reshape(3, 3)
    ib = model.body("prop_" + item).id
    irot = data.xmat[ib].reshape(3, 3)
    local = (triangles(model, data, item).reshape(-1, 3) - data.xpos[ib]) @ irot
    shape = polygon(local[:, :2])
    shape -= (shape.min(0) + shape.max(0)) / 2
    reserved = recipe_envelope(model, data, item, shape)
    existing = []
    for n in dict.fromkeys([*occupied, *obstacles]):
        body = model.body("prop_" + n).id
        actual = polygon(((triangles(model, data, n).reshape(-1, 3) - origin) @ rot)[:, :2])
        if n in occupied and n.startswith("cucumber_"):
            native = collision_cloud(model, data, body)
            centre = ((native.min(0) + native.max(0)) / 2 - origin) @ rot
            relative = rot.T @ data.xmat[body].reshape(3, 3)
            actual = polygon(np.concatenate([actual, reserved @ relative[:2, :2].T + centre[:2]]))
        existing.append(actual)
    points = np.array([(x, y) for x in np.arange(-0.055, 0.0551, 0.005) for y in np.arange(-0.055, 0.0551, 0.005)])
    good = np.linalg.norm(points[:, None, :] + shape[None, :, :], axis=2).max(1) <= flat_radius - 0.0005
    points = points[good]
    for other in existing:
        axes = np.concatenate([normals(reserved), normals(other)])
        pp = reserved @ axes.T
        qq = other @ axes.T
        delta = points @ axes.T
        gap = np.maximum(qq.min(0) - pp.max(0) - delta, pp.min(0) + delta - qq.max(0)).max(1)
        points = points[gap >= 0.001]
    if not len(points):
        raise ValueError("no free flat footprint on observed plate")
    if reserve_three and len(occupied) < target_count - 1:
        axes = normals(reserved)
        pp = reserved @ axes.T
        width = pp.max(0) - pp.min(0)
        delta = (points[:, None, :] - points[None, :, :]) @ axes.T
        compatible = (np.abs(delta) - width).max(2) >= 0.001
        if target_count - len(occupied) == 2:
            reserve = compatible.any(1)
        else:
            reserve = np.array([bool(compatible[np.ix_(row, row)].any()) for row in compatible])
        points = points[reserve]
    if not len(points):
        raise ValueError("placement would leave no space for remaining menu bases")
    world = origin[:2] + points @ rot[:2, :2].T
    preferred = np.asarray(preferred, float)
    if preferred.shape != (2,) or not np.isfinite(preferred).all():
        raise ValueError("finite preferred XY required")
    order = np.argsort(np.linalg.norm(world - preferred, axis=1), kind="stable")
    return [p.copy() for p in world[order]]
