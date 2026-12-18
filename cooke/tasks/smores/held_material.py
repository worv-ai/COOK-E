"""A held Human ingredient (cracker/chocolate) always has an admissible put-down.

An H+R run (Opus Robot, latency-free-comm-off), 25.7-60 s: the Human took up the Robot's cracker lying on the shared
board while the Robot brought a chocolate to it. PlaceBottomCracker and then ParkHeldMaterial were refused because
the Robot's gripper pad sat at the held cracker (every lift/route of the payload swept into it), the retry guard then
withheld ParkHeldMaterial until that gripper moved 3 cm, and the timing witness refused PlaceBottomCracker; the Human
held the cracker for 30 s with no admissible action while its own marshmallow toasted toward its fall dose.

Two put-downs that carry nothing sideways are added to ParkHeldMaterial, both derived from native contacts, rays and
the held piece's measured footprint only (no IDs, no coordinates):

* release in place: the held piece still rests on an admissible support (it never left where it was picked, e.g. a
  refused lift): open the hand, withdraw it upward, wait for native support. The piece does not move, so no payload
  route can be refused; it is "back where it was picked from".
* set down below: the held piece is above a free, level, admissible support (all footprint rays hit the same kind of
  support within ``max_descent_m``): a short straight descent, then the same release/withdraw. Offered only when the
  descent column holds no Robot geometry.

An admissible support is a collidable geom that is not food/rod, not Robot (``yam_*`` tree) and not heater
(``<prefix>grill_*`` tree). Food stays protected (nothing is put down on food), as do the heater and the Robot.

Ordering: release in place comes first (zero carry, original spot); then the existing parking tiers; set down below
is last. A destination whose ParkHeldMaterial attempt failed recently for this held piece moves behind the others,
so after a Robot-blocked park the next offer is a different put-down (and the retry guard sees a new destination).
Values: runtime.yaml ``human_held_material_putdown`` (same values as HELD_MATERIAL_PUTDOWN_DEFAULTS below).

The held-ingredient put-down chain, stuck-only pieces: in this
runtime these put-downs are offered only once the person is stuck with the piece (a failed put-down or lift of it,
max_park_failures consecutive failed parks, or the own-stall exit: smores.repair.RepairRules.bind_repair). The
hand/Robot contact lease (begin/renew/end_hand_robot_pass) is not used: it changes how a
normal let-go next to the Robot plays.
"""

import numpy as np

HELD_MATERIAL_PUTDOWN_DEFAULTS = dict(
    enabled=True,
    rest_gap_m=0.002,
    max_descent_m=0.10,
    level_tolerance_m=0.003,
    footprint_fraction=0.7,
    release_moved_max_m=0.02,
    withdraw_m=0.08,
    robot_side_clearance_m=0.10,
    ease_away_m=0.03,
    robot_hand_gap_min_m=0.005,
    failed_destination_memory_s=30.0,
    max_park_failures=2,
    escape_m=0.05,
    escape_rise_m=0.03,
)


def putdown_config(rt):
    cfg = ((getattr(rt, "package", None) or {}).get("runtime") or {}).get("human_held_material_putdown") or {}
    return dict(HELD_MATERIAL_PUTDOWN_DEFAULTS, **cfg)


def destination_key(binding):
    """Identity of a put-down destination, for failure memory and the retry guard."""
    binding = binding or {}
    if binding.get("escape_set_down"):
        return "escape"
    if binding.get("release_in_place"):
        return "in_place"
    if binding.get("set_down_below"):
        return "below:" + str(binding.get("putdown_support_geom"))
    if binding.get("park_support") is not None:
        return "park:" + str(binding["park_support"]) + "/" + str(binding.get("park_cell", 0))
    return None


def _body_geoms(rt, name):
    model, body = rt.model, rt.body(name)
    start, count = int(model.body_geomadr[body]), int(model.body_geomnum[body])
    return set(range(start, start + count))


def _food_bodies(rt):
    out = set()
    for name in getattr(rt, "materials", {}):
        out.add(rt.body(name))
    for it in getattr(rt, "items", {}).values():
        for role in ("skewer", "marshmallow"):
            if it.get(role):
                out.add(rt.body(it[role]))
    return out


def _protected(rt):
    """Per-geom masks: heater and Robot trees (the shared worktop geom classes)."""
    from .obstruction_adapter import worktop_geom_classes
    classes = worktop_geom_classes(rt.model, getattr(rt, "prefix", ""))
    return np.asarray(classes["heater"], bool), np.asarray(classes["robot"], bool)


def admissible_support(rt, geom, *, food=None, masks=None):
    """(ok, reason) for putting a piece down on this geom: not food/rod, not Robot, not heater, collidable."""
    model = rt.model
    geom = int(geom)
    if geom < 0:
        return False, "no support"
    if model.geom_contype[geom] == 0 and model.geom_conaffinity[geom] == 0:
        return False, "non-collidable geometry"
    food = _food_bodies(rt) if food is None else food
    if int(model.geom_bodyid[geom]) in food:
        return False, "food or rod"
    heater, robot = _protected(rt) if masks is None else masks
    if robot[geom]:
        return False, "Robot"
    if heater[geom]:
        return False, "heater"
    return True, ""


def _hand_geoms(human):
    return {int(g) for geoms in (getattr(human, "hand_geoms", None) or {}).values() for g in geoms}


def held_material_rest(rt, name, human, cfg=None, why=None):
    """Support geom this held piece still natively rests on, or None.

    Every non-hand contact at or below the piece's centre must be with an admissible support (no food, Robot or
    heater beneath it) and at least one such contact must lift the piece (upward normal). Contacts above the centre
    (e.g. a Robot finger beside it) do not count as support and do not prevent letting go in place.
    """
    cfg = putdown_config(rt) if cfg is None else cfg
    data = getattr(rt, "data", None)
    if getattr(data, "ncon", None) is None or not hasattr(rt, "model"):
        return None
    model = rt.model
    mine = _body_geoms(rt, name)
    hands = _hand_geoms(human)
    centre = float(rt.pos(name)[2])
    food, masks = _food_bodies(rt), _protected(rt)
    support = None
    for contact in data.contact[:data.ncon]:
        g1, g2 = int(contact.geom1), int(contact.geom2)
        if (g1 in mine) == (g2 in mine) or float(contact.dist) > float(cfg["rest_gap_m"]):
            continue
        other = g2 if g1 in mine else g1
        if other in hands or float(contact.pos[2]) > centre + .002:
            continue
        ok, reason = admissible_support(rt, other, food=food, masks=masks)
        lift = np.asarray(contact.frame[:3], float) * (1. if g2 in mine else -1.)
        if not ok:
            if lift[2] < .5:
                continue
            if why is not None:
                why.append(f"rests on {reason} geometry @geom:{other}")
            return None
        if lift[2] >= .5:
            support = other
    if support is None and why is not None:
        why.append("no native resting contact below the held piece")
    return support


def _footprint_points(rt, name, fraction):
    size = np.asarray(rt.materials[name]["size_xyz_m"], float)
    rot = np.asarray(rt.data.xmat[rt.body(name)], float).reshape(3, 3)
    centre = np.asarray(rt.pos(name), float)
    half = size / 2
    bottom = centre.copy()
    bottom[2] = centre[2] - float(np.abs(rot[2]) @ half)
    pts = [bottom]
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        offset = rot[:, 0] * sx * half[0] * fraction + rot[:, 1] * sy * half[1] * fraction
        pts.append(bottom + np.r_[offset[:2], 0.])
    return np.asarray(pts), float(bottom[2])


def held_material_below(rt, name, human, cfg=None, why=None):
    """A free, admissible support straight below the held piece within max_descent_m, or None.

    Five downward rays (centre and four inner footprint points) start inside the held piece; this Human's own hand
    is passed through (fingers under the piece, H+R fixtures). The centre ray and at least three rays
    must hit admissible support (not food, rod, Robot or heater) at heights within level_tolerance_m; a protected
    hit at the centre refuses. The descent column must hold no Robot geometry. Returns dict(geom, top_z, descent_m,
    target, geom_name).
    """
    import mujoco

    cfg = putdown_config(rt) if cfg is None else cfg
    model, data = rt.model, rt.data
    points, bottom = _footprint_points(rt, name, float(cfg["footprint_fraction"]))
    body = rt.body(name)
    hands = _hand_geoms(human)
    food, masks = _food_bodies(rt), _protected(rt)
    hits, tops = [], []
    gid = np.zeros(1, np.int32)
    down = np.array([0., 0., -1.])

    def note(text):
        if why is not None:
            why.append(text)
    for index, point in enumerate(points):
        start = np.asarray(point, float) + [0., 0., .001]
        travelled, geom = 0., -1
        for _ in range(8):
            distance = mujoco.mj_ray(model, data, start, down, None, 1, body, gid)
            geom = int(gid[0])
            if distance < 0 or geom < 0:
                geom = -1
                break
            travelled += distance
            if geom not in hands:
                proxy = collidable_proxy(model, data, geom, float(start[2] - distance))
                if proxy is not None:
                    geom = proxy
                    break

            start = start + down * (distance + .0005)
            travelled += .0005
        ok = (geom >= 0 and geom not in hands and travelled <= float(cfg["max_descent_m"]) + .001
              and (model.geom_contype[geom] != 0 or model.geom_conaffinity[geom] != 0))
        if ok:
            ok, reason = admissible_support(rt, geom, food=food, masks=masks)
            if not ok and index == 0:
                note(f"below the piece is {reason} geometry @geom:{geom}")
                return None
        elif index == 0:
            note("no support within the descent cap below the piece")
            return None
        if ok:
            hits.append(geom)
            tops.append(float(np.asarray(point, float)[2] + .001 - travelled))
    if len(hits) < 3 or max(tops) - min(tops) > float(cfg["level_tolerance_m"]):
        note("no level free support below the piece")
        return None
    top = max(tops)
    if hasattr(rt, "robot_geometry_at") and hasattr(rt, "food_polygon"):
        if rt.robot_geometry_at(rt.food_polygon(name), top, bottom + .01):
            note("Robot geometry in the descent column")
            return None
    centre = np.asarray(rt.pos(name), float)
    target = np.r_[centre[:2], centre[2] - (bottom - top) + .001]
    geom = max(set(hits), key=hits.count)
    return dict(geom=geom, top_z=top, descent_m=float(bottom - top), target=target.tolist(),
                geom_name=model.geom(geom).name or None)


def away_from_robot(rt, hand_geoms, cutoff_m=.15):
    """Unit horizontal direction from the nearest collidable Robot geometry to this hand, and that gap (m).

    (None, None) when no Robot geometry is within cutoff_m. Used to let go and withdraw the open hand away from a
    Robot hand right beside the piece (an H+R fixture: a straight open/up let the thumb into the Robot gripper)."""
    import mujoco

    model, data = rt.model, rt.data
    _, robot = _protected(rt)
    collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    best, fromto = None, np.zeros(6)
    for g in np.flatnonzero(robot & collidable):
        for q in hand_geoms:
            ft = np.zeros(6)
            d = float(mujoco.mj_geomDistance(model, data, int(q), int(g), cutoff_m, ft))
            if d < cutoff_m and (best is None or d < best):
                best, fromto = d, ft
    if best is None:
        return None, None
    hand_point, robot_point = fromto[:3], fromto[3:]
    away = np.r_[hand_point[:2] - robot_point[:2], 0.]
    n = float(np.linalg.norm(away))
    return (away / n if n > 1e-6 else None), best


def recent_failures(rt, name, now, cfg=None):
    cfg = putdown_config(rt) if cfg is None else cfg
    memory = float(cfg["failed_destination_memory_s"])
    rows = (getattr(rt, "failed_putdowns", None) or {}).get(name) or {}
    return {key for key, t in rows.items() if now - float(t) <= memory}


def record_failure(rt, binding, now):
    name = (binding or {}).get("material")
    key = destination_key(binding)
    if name is None or key is None:
        return
    rt.__dict__.setdefault("failed_putdowns", {}).setdefault(name, {})[key] = float(now)


def forget(rt, name):
    getattr(rt, "failed_putdowns", {}).pop(name, None)


def order_by_failures(rows, failed):
    """Stable: destinations that failed recently go last (still offered, never removed)."""
    return [r for r in rows if destination_key(r) not in failed] + [r for r in rows if destination_key(r) in failed]


def putdown_satisfied(rt, name, binding, attached):
    """Release-in-place / set-down-below effect: released, at rest on an admissible support, near where let go."""
    support = binding.get("putdown_support_geom")
    status = rt.placed(name, rt.model.geom(int(support)).name, attached) if support is not None else dict(
        satisfied=False, reason="no support geom")
    anchor = np.asarray(binding.get("putdown_anchor") or binding["initial_position"], float)
    moved = float(np.linalg.norm(rt.pos(name)[:2] - anchor[:2]))
    limit = float(putdown_config(rt)["release_moved_max_m"])
    native = bool(status.get("satisfied"))
    if not native and name not in attached:
        from types import SimpleNamespace
        speed = float(rt.speed(name)) if hasattr(rt, "speed") else 0.
        native = held_material_rest(rt, name, SimpleNamespace(hand_geoms={})) is not None and speed < .01
    ok = native and name not in attached and moved <= limit
    return ok, dict(released=name not in attached, support=status, moved_m=moved, moved_max_m=limit,
                    mode="release_in_place" if binding.get("release_in_place") else "set_down_below")



def park_failures(rt, name):
    return int((getattr(rt, "park_failure_counts", None) or {}).get(name, 0))


def count_park_failure(rt, name):
    counts = rt.__dict__.setdefault("park_failure_counts", {})
    counts[name] = counts.get(name, 0) + 1


def reset_park_failures(rt, name):
    getattr(rt, "park_failure_counts", {}).pop(name, None)


def escape_direction(rt, name, cfg=None):
    """Unit direction (x, y, up) away from protected geometry touching or near the held piece, else straight up.

    Horizontal part: from the nearest heater/Robot geometry point to the piece, blended with the direction toward
    the Human (the actor base) so the piece moves up, off the heater and toward the Human."""
    import mujoco

    cfg = putdown_config(rt) if cfg is None else cfg
    model, data = rt.model, rt.data
    heater, robot = _protected(rt)
    collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    mine = sorted(_body_geoms(rt, name))
    best, fromto = None, None
    for g in np.flatnonzero((heater | robot) & collidable):
        for q in mine:
            ft = np.zeros(6)
            d = float(mujoco.mj_geomDistance(model, data, int(q), int(g), .05, ft))
            if d < .05 and (best is None or d < best):
                best, fromto = d, ft
    away = np.zeros(3)
    if fromto is not None:
        away = np.r_[fromto[:2] - fromto[3:5], 0.]
        if np.linalg.norm(away) < 1e-6:
            away = np.r_[rt.pos(name)[:2] - fromto[3:5], 0.]
    try:
        base = data.xpos[model.body("base").id]
        toward = np.r_[base[:2] - rt.pos(name)[:2], 0.]
    except (KeyError, AttributeError):
        toward = np.zeros(3)
    for v in (away, toward):
        n = float(np.linalg.norm(v))
        if n > 1e-6:
            v /= n
    horizontal = away + .5 * toward
    n = float(np.linalg.norm(horizontal))
    horizontal = horizontal / n if n > 1e-6 else np.zeros(3)
    return horizontal, best


def escape_pairs(rt, name, gap_m=.01):
    """Exact (held piece geom, static fixture/heater geom) pairs within gap_m, for the hidden escape lease."""
    import mujoco

    model, data = rt.model, rt.data
    heater, robot = _protected(rt)
    collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    food = _food_bodies(rt)
    mine = sorted(_body_geoms(rt, name))
    pairs = set()
    for g in np.flatnonzero(collidable & ~robot):
        if int(model.geom_bodyid[g]) in food:
            continue
        for q in mine:
            if float(mujoco.mj_geomDistance(model, data, int(q), int(g), gap_m, None)) < gap_m:
                pairs.add(tuple(sorted((int(q), int(g)))))
    return pairs


def begin_escape_pass(rt, human, name, cfg=None):
    """Hidden Human-only escape lease: the held piece vs static fixtures/heater it touches (<= 2 s, ticked by the
    executor), so the bounded up-and-away escape move is not blocked by the contact it starts in."""
    import mujoco
    from cooke.human.human_recovery_pair_lease import HumanRecoveryPairLease

    policy = getattr(mujoco.get_mjcb_contactfilter(), "__self__", None)
    if policy is None or getattr(human, "recovery_pair_lease", None) is not None:
        return None
    pairs = escape_pairs(rt, name)
    if not pairs:
        return None

    def emit(kind, **event):
        rt.events.append(dict(kind=kind, t=float(rt.data.time), goal_credit=False, **event))
    serial = getattr(human, "_smores_putdown_lease_serial", 0) + 1
    human._smores_putdown_lease_serial = serial
    try:
        lease = HumanRecoveryPairLease(policy, ("held_material_putdown", "escape", name, serial), pairs, actor="human",
                                       phase="held_material_escape", duration_s=2., emit=emit)
        human.recovery_pair_lease = lease.begin(float(rt.data.time), "hidden escape of a held piece off a fixture")
    except ValueError:
        return None
    return lease


def escape_landing(rt, name, human, cfg=None):
    """After the escape: the straight set-down target, else (last resort) the first admissible support straight below
    the piece centre within 15 cm (a short drop after opening). None when nothing admissible is below."""
    import mujoco

    cfg = putdown_config(rt) if cfg is None else cfg
    below = held_material_below(rt, name, human, cfg)
    if below is not None:
        return below["target"], "set_down"
    model, data = rt.model, rt.data
    hands = _hand_geoms(human)
    food, masks = _food_bodies(rt), _protected(rt)
    start = np.asarray(rt.pos(name), float)
    gid = np.zeros(1, np.int32)
    travelled = 0.
    for _ in range(10):
        d = mujoco.mj_ray(model, data, start, np.array([0., 0., -1.]), None, 1, rt.body(name), gid)
        g = int(gid[0])
        if d < 0 or g < 0:
            return None, "nothing below"
        travelled += d
        proxy = None if g in hands else collidable_proxy(model, data, g, float(start[2] - d))
        if proxy is None:
            start = start + np.array([0., 0., -(d + .0005)])
            travelled += .0005
            continue
        g = proxy
        ok, _ = admissible_support(rt, g, food=food, masks=masks)
        if not ok or travelled > .15:
            return None, "no admissible support below"
        return np.asarray(rt.pos(name), float).tolist(), "open_above_support"
    return None, "nothing below"


def collidable_proxy(model, data, geom, z):
    """mj_ray skips transparent geoms, so a fixture's invisible collision top is never hit and its visual-only top is
    (a fixture probe: the counter's visual top 187 hit, its collision top never). Map a visual-only hit to a collidable
    geom of the same body whose top is within 1 cm of the hit height, else None."""
    if model.geom_contype[geom] != 0 or model.geom_conaffinity[geom] != 0:
        return int(geom)
    body = int(model.geom_bodyid[geom])
    best = None
    for g in range(int(model.body_geomadr[body]), int(model.body_geomadr[body]) + int(model.body_geomnum[body])):
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            continue
        r = data.geom_xmat[g].reshape(3, 3)
        top = float((data.geom_xpos[g] + r @ model.geom_aabb[g, :3])[2] + np.abs(r[2]) @ model.geom_aabb[g, 3:])
        if abs(top - z) <= .01 and (best is None or abs(top - z) < best[0]):
            best = (abs(top - z), g)
    return None if best is None else int(best[1])
