from __future__ import annotations

import math
import os
import mujoco
import numpy as np
from . import rules as cr
from cooke.human import human_skills as sk
from cooke.human.human_skills import SkillError, holder, rotation_about, to_point

from cooke.tasks.cleanup import motion_settings
from cooke.tasks.cleanup.motion_settings import (
    BIN_AHEAD_MAX, BIN_RIM_IN, BOTTLE_BASE_GAP, BOTTLE_SPOT_SEARCH_M, BOTTLE_SPOT_STEP_M, BROOM_GRAB,
    CARRY_CLEAR, CARRY_DETOUR, CARRY_LIFT, CARRY_LOW, CARRY_MAX, CARRY_MIN, CARRY_SIDE, CARRY_SPLIT,
    CARRY_VIA_AHEAD, NEAR_HIM, OWN_SPOT_OVER_R, PAN_GRAB, SAFE_TABLE, SET_DOWN_AHEAD, SET_DOWN_CLEAR,
    SET_DOWN_REACH, SUPPORT_EDGE, TABLE_Z, TAKE_SET_DOWN_R, TOOL_GRABS, TURN_CLEAR_H, UPRIGHT_AT,
    UPRIGHT_OK_DEG, UTENSIL_HANDLE_IN,
)


def spec_of(scene) -> dict:
    return scene.engine.spec


def dest_of(scene, item: str) -> str:
    """The destination the spec names: a place, or a group of places (each side's caddy, cup, tray)."""
    return spec_of(scene)["objects"][item]["dest"]


def place_for(scene, dest: str) -> str:
    """The place of ``dest`` this person uses: of a group's places the nearest to his base (the person's own set on
    his side, the partner's across the table)."""
    from . import rules as cr

    places = cr.members(spec_of(scene), dest)
    base = scene.data.xpos[scene.model.body("base").id][:2]
    return min(places, key=lambda p: float(np.linalg.norm(scene.centre(p)[:2] - base)))


def is_put_away(scene, name: str, where: dict) -> bool:
    from . import rules as cr

    return where.get(name) in cr.members(spec_of(scene), spec_of(scene)["objects"][name]["dest"])


def cls_of(scene, item: str) -> str:
    return spec_of(scene)["objects"][item]["class"]


def local_point(scene, item: str, local) -> np.ndarray:
    """A point given in the prop's own frame (its body, centred on the asset's bounding box)."""
    from cooke.kitchen.effects.cleanup import _inner

    b = _inner(scene.model, item)
    d = scene.data
    return d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.asarray(local, float)


def base_point(scene, ahead: float, left: float) -> np.ndarray:
    """A world point ``ahead`` m in front of the person's base and ``left`` m to its left (at the base's height)."""
    b = scene.model.body("base").id
    return scene.data.xpos[b] + scene.data.xmat[b].reshape(3, 3) @ np.array([ahead, left, 0.0])


def near_him(scene, xy) -> np.ndarray:
    """A world xy pulled in toward the person's base until it lies at most NEAR_HIM ahead of it and beside it (as it
    is when already that near)."""
    b = scene.model.body("base").id
    base, R = scene.data.xpos[b][:2], scene.data.xmat[b].reshape(3, 3)[:2, :2]
    rel = R.T @ (np.asarray(xy, float)[:2] - base)
    rel = np.array([min(rel[0], NEAR_HIM[0]), np.clip(rel[1], -NEAR_HIM[1], NEAR_HIM[1])])
    return base + R @ rel


def pinch_world(h, side: str) -> np.ndarray:
    return h.frame.world_point(h.body.pinch(side))


def carried_target(h, scene, item: str, xy, bottom_z: float) -> np.ndarray:
    """The pinch target that brings the held ``item``'s centre over ``xy`` with its bottom at ``bottom_z``."""
    side = h.holding(item)
    pinch = pinch_world(h, side)
    lo, hi = scene.box(item)
    c = (lo + hi) / 2
    return np.r_[np.asarray(xy, float)[:2] + (pinch[:2] - c[:2]), bottom_z + (pinch[2] - lo[2])]


def carried_point_target(h, scene, item: str, local, world) -> np.ndarray:
    """The pinch target that brings a point of the held ``item`` (``local``, in its own frame) to ``world``."""
    pinch = pinch_world(h, h.holding(item))
    return pinch + (np.asarray(world, float) - local_point(scene, item, local))


def support_top(scene, place: str, xy) -> float:
    """The top of the place's own geometry under a world xy (a tray's floor inside its rim, a rack's tines), or the
    place's top if none of its geoms lies under that point."""
    from cooke.kitchen.props import geom_points

    best = -math.inf
    for g in scene.geoms(place):
        p = geom_points(scene.model, scene.data, [g])
        lo, hi = p.min(0), p.max(0)
        if lo[0] <= xy[0] <= hi[0] and lo[1] <= xy[1] <= hi[1]:
            best = max(best, float(hi[2]))
    return best if math.isfinite(best) else scene.top(place)


def stack_top_at(scene, place: str, xy, radius: float, exclude=()) -> float:
    """What an object put at ``xy`` comes to rest on: the top of anything already lying there on the place (within
    ``radius``), else the place's own support under ``xy``."""
    top = support_top(scene, place, xy)
    for name in scene.items:
        if name in exclude or name == place or not scene.in_play(name):
            continue
        lo, hi = scene.box(name)
        c = (lo + hi) / 2
        if np.linalg.norm(c[:2] - np.asarray(xy)[:2]) < radius and top - 0.02 <= lo[2] < top + 0.15:
            top = max(top, float(hi[2]))
    return top


def surface_below(scene, item: str, xy) -> float:
    """What an object let go at a world xy lands on: the highest support under it among the scene's objects and places
    (a tray's floor inside its rim, not the rim; ``item`` itself excluded), or the worktop's / the board's top."""
    top = surface_under(scene, xy)
    names = set(scene.items) | set(spec_of(scene)["places"])
    bottom = scene.box(item)[0][2]
    for name in names:
        if name == item or not scene.in_play(name):
            continue
        lo, hi = scene.box(name)
        if lo[0] <= xy[0] <= hi[0] and lo[1] <= xy[1] <= hi[1] and lo[2] < bottom:
            top = max(top, min(support_top(scene, name, xy), float(hi[2])))
    return top


def surface_under(scene, point) -> float:
    """The worktop's or the cutting board's top under a world point."""
    board = scene.engine.board
    if board is not None:
        lo, hi = scene.box(board)
        if lo[0] <= point[0] <= hi[0] and lo[1] <= point[1] <= hi[1]:
            return float(hi[2])
    return TABLE_Z


def side_toward(scene, point_fn):
    """The hand on the side of a world point (where the work happens), as natural_human.choose_side picks it."""
    from cooke.human.natural_human import choose_side

    def side(h):
        if h.natural is None:
            return "r"
        return choose_side(h.natural.lateral(h.frame.point(np.asarray(point_fn(), float))), None, h.natural.last_side)

    return side


def displaced(scene, item: str) -> bool:
    """Moved from where it was at the start (a tool from its home) by more than cleanup.agent.DISPLACED_M."""
    from .agent import DISPLACED_M

    engine = scene.engine
    origin = (getattr(engine, "home", None) or {}).get(item)
    if origin is None:
        origin = next((it["start"] for it in getattr(engine, "items", ()) if it["name"] == item and "start" in it), None)
    if origin is None:
        return False
    return float(np.linalg.norm(scene.centre(item)[:2] - np.asarray(origin, float)[:2])) > DISPLACED_M


def footprint(scene, item: str, k: int = 48) -> np.ndarray:
    """(k+1, 2) xy offsets of the item's outline from its box centre, as it is turned now (its geoms' points, evenly
    thinned, and the centre)."""
    from cooke.kitchen.props import geom_points

    p = geom_points(scene.model, scene.data, scene.geoms(item))[:, :2] - scene.centre(item)[:2]
    if len(p) > k:
        p = p[np.linspace(0, len(p) - 1, k).astype(int)]
    return np.vstack([p, np.zeros((1, 2))])


def obstacles(scene, h, item: str, ignore=()):
    """(lows, highs, tops): the xy boxes and tops of everything standing on the worktop but ``item``, what anyone
    holds (it moves with a hand: the two people's work areas are kept apart instead, cleanup.agent.space_check) and
    ``ignore``."""
    spec = spec_of(scene)
    names = set(scene.items) | set(cr.bodied_places(spec)) | set(spec.get("tools") or {}) | {scene.engine.board}
    held = ((scene.engine.state or {}).get("holders") or {}).keys()
    names -= {item, None, *h.attached, *held, *ignore}
    lows, highs, tops = [], [], []
    for name in names:
        if not scene.in_play(name):
            continue
        blo, bhi = scene.box(name)
        if np.isfinite(blo).all() and bhi[2] > TABLE_Z:
            lows.append(blo[:2])
            highs.append(bhi[:2])
            tops.append(float(bhi[2]))
    return np.array(lows).reshape(-1, 2), np.array(highs).reshape(-1, 2), np.array(tops)


def path_top(scene, h, item: str, a_xy, b_xy, ignore=(), blocks=None, outline=None) -> float:
    """The highest top of anything standing on the worktop that the held ``item`` passes over on a straight carry from
    ``a_xy`` to ``b_xy`` (its outline, as it is turned now, within CARRY_SIDE; what the hands hold is left out), at
    least the worktop. (In debug runs, taken as a disc as wide as the 14 cm spoon is long, the way to the crock
    'passed' the 22 cm bin beside it; lifted over it, the spoon was 13.2 cm out of reach.)"""
    a, b = np.asarray(a_xy, float)[:2], np.asarray(b_xy, float)[:2]
    n = max(2, int(np.linalg.norm(b - a) / 0.01) + 1)
    centres = a + np.linspace(0.0, 1.0, n)[:, None] * (b - a)
    outline = footprint(scene, item) if outline is None else outline
    pts = (centres[:, None, :] + outline[None, :, :]).reshape(-1, 2)
    lows, highs, tops = obstacles(scene, h, item, ignore) if blocks is None else blocks
    if not len(tops):
        return TABLE_Z
    lo, hi = lows[None], highs[None]
    gap = np.linalg.norm(np.maximum(np.maximum(lo - pts[:, None, :], pts[:, None, :] - hi), 0.0), axis=2).min(0)
    near = gap <= CARRY_SIDE
    return max(TABLE_Z, float(tops[near].max())) if near.any() else TABLE_Z


def _tallest_on_way(scene, h, item, a_xy, b_xy, ignore=()) -> list:
    """Debugging (CLEANUP_CARRY_LOG): the three tallest things within CARRY_SIDE of a straight carry, with their tops."""
    spec = spec_of(scene)
    names = set(scene.items) | set(cr.bodied_places(spec)) | set(spec.get("tools") or {}) | {scene.engine.board}
    out = []
    for name in names - {item, None, *h.attached, *ignore}:
        if scene.in_play(name):
            top = path_top(scene, h, item, a_xy, b_xy, blocks=_one(scene, name))
            if top > TABLE_Z:
                out.append((name, round(top, 3)))
    return sorted(out, key=lambda x: -x[1])[:3]


def _one(scene, name):
    lo, hi = scene.box(name)
    return lo[:2].reshape(1, 2), hi[:2].reshape(1, 2), np.array([float(hi[2])])


def carry_route(scene, h, item: str, a_xy, b_xy, ignore=()) -> tuple[float, np.ndarray | None]:
    """(height, waypoint or None): the held ``item``'s bottom height for a carry from ``a_xy`` to ``b_xy`` (CARRY_CLEAR
    over everything on the way) and, when the straight way needs it higher than CARRY_LOW, the waypoint in front of
    the person (CARRY_VIA_AHEAD, within the table) through which it goes lowest, a detour costing CARRY_DETOUR m of
    height per m. (r7: straight from the side plate to the rack, the way passed the basket's bottles, 21 cm tall; the
    plate lifted over them was 10.3 cm out of reach.)"""
    a, b = np.asarray(a_xy, float)[:2], np.asarray(b_xy, float)[:2]
    blocks, outline = obstacles(scene, h, item, ignore), footprint(scene, item)
    direct = path_top(scene, h, item, a, b, blocks=blocks, outline=outline) + CARRY_CLEAR
    if direct <= TABLE_Z + CARRY_LOW:
        return direct, None
    base = scene.data.xpos[scene.model.body("base").id][:2]
    R = scene.data.xmat[scene.model.body("base").id].reshape(3, 3)[:2, :2]
    best, cost = (direct, None), direct
    for ahead in np.arange(CARRY_VIA_AHEAD[0], CARRY_VIA_AHEAD[1] + 1e-9, 0.05):
        for side in np.arange(-0.60, 0.601, 0.05):
            w = base + R @ np.array([ahead, side])
            if (w < SAFE_TABLE[0]).any() or (w > SAFE_TABLE[1]).any():
                continue
            z = CARRY_CLEAR + max(path_top(scene, h, item, a, w, blocks=blocks, outline=outline),
                                  path_top(scene, h, item, w, b, blocks=blocks, outline=outline))  # fmt: skip
            detour = float(np.linalg.norm(w - a) + np.linalg.norm(b - w) - np.linalg.norm(b - a))
            if z + CARRY_DETOUR * detour < cost:
                best, cost = (z, w), z + CARRY_DETOUR * detour
    return best


def carry_steps(scene, item: str, xy_fn, name: str, ignore=None) -> dict:
    """Up until the held ``item`` clears everything on its way to ``xy_fn()`` by CARRY_CLEAR, through a waypoint if
    that keeps it lower (carry_route), then across at that height (each skipped when not needed). (Solo r5: carried
    straight and low, the side plate swept the bottles in the basket on its way to the rack, the sauced slice the
    spreader out of the utensil holder on its way to the bin.) ``ignore``: a callable naming what the next steps
    themselves clear (the destination and what stands in it)."""
    route = {}

    def plan(h):
        if "z" not in route:
            skip = ignore() if ignore is not None else ()
            here = scene.centre(item)
            need, route["via"] = carry_route(scene, h, item, here[:2], xy_fn(), skip)

            high = float(np.clip(need, TABLE_Z + CARRY_MIN, TABLE_Z + CARRY_MAX))
            end = np.asarray(xy_fn(), float)[:2]
            if route["via"] is None and np.linalg.norm(end - here[:2]) > CARRY_SPLIT:
                route["via"] = (here[:2] + end) / 2
            route["z"] = min(high, float(scene.box(item)[0][2]) + CARRY_LIFT)
            route["z_via"] = route["z_end"] = high
            if os.environ.get("CLEANUP_CARRY_LOG"):
                print("CARRY", item, "from", np.round(here, 3).tolist(), "to", np.round(xy_fn(), 3).tolist(),
                      "z", [round(route[k], 3) for k in ("z", "z_end")], "via", None if route["via"] is None
                      else np.round(route["via"], 3).tolist(), "tallest",
                      _tallest_on_way(scene, h, item, here[:2], xy_fn(), skip), flush=True)  # fmt: skip
        return route

    def lift(h):
        if scene.box(item)[0][2] >= plan(h)["z"] - 0.005:
            return None
        return to_point(lambda hh: carried_target(hh, scene, item, scene.centre(item)[:2], route["z"]), holder(item))(h)

    def via(h):
        if plan(h)["via"] is None:
            return None
        return to_point(lambda hh: carried_target(hh, scene, item, route["via"], route["z_via"]), holder(item))(h)

    def across(h):
        return to_point(lambda hh: carried_target(hh, scene, item, xy_fn(), plan(hh)["z_end"]), holder(item))(h)

    return dict(kind="steps", name=f"{name}: over what is on the way", steps=[lift, via, across])


def place_point(scene, place: str):
    """Where something goes into ``place`` (world xy, a callable): its middle; a bin's drop point (bin_point)."""
    if place in cr.bins(spec_of(scene)):
        return lambda: bin_point(scene, place)
    return lambda: scene.centre(place)[:2]


def bin_point(scene, place: str = "dustbin") -> np.ndarray:
    """Where he drops things into a bin (world xy): its middle, or, for a bin whose middle lies more than BIN_AHEAD_MAX
    ahead of his base, the point that far ahead straight toward him from its middle, at least BIN_RIM_IN inside its
    near rim. (shared3: the one bin both use stands in the table's middle between the robot's arms, which empty
    the robot's dustpan into its far part; its middle is 0.78 m ahead of him.)"""
    c = np.asarray(scene.centre(place), float)[:2]
    b = scene.model.body("base").id
    base, fwd = scene.data.xpos[b][:2], scene.data.xmat[b].reshape(3, 3)[:2, 0]
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-9)
    ahead = float(np.dot(c - base, fwd))
    if ahead <= BIN_AHEAD_MAX:
        return c
    lo, hi = scene.box(place)
    corners = np.array([[x, y] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
    near = float(np.min((corners - base) @ fwd))
    goal = min(ahead, max(BIN_AHEAD_MAX, near + BIN_RIM_IN))
    return c - (ahead - goal) * fwd


def turn_spot(scene, item: str):
    """Where a lying bottle carried on upright (the open place) is turned over: a callable of the human giving the
    world xy nearest the fixed turning point (UPRIGHT_AT; that point itself when it is clear) within SET_DOWN_REACH of
    it, SET_DOWN_AHEAD in front of him and on SAFE_TABLE, where nothing taller than TURN_CLEAR_H stands within the
    bottle's half length plus SET_DOWN_CLEAR (its lower end swings that far round the hand, 12 cm over the worktop:
    upright_steps); None when there is none (the fixed point, as before). The fixed point lay over the white plate of
    the real-table draft, where the ketchup already stood, and the mustard's lower end knocked it off, 18 cm and then
    64 cm down (a real-table reproduction)."""
    spot = {}

    def at(h):
        if "xy" in spot:
            return spot["xy"]
        beside = UPRIGHT_AT[1] if h.holding(item) == "l" else -UPRIGHT_AT[1]
        near = base_point(scene, UPRIGHT_AT[0], beside)[:2]
        lo, hi = scene.box(item)
        swing = float(max(hi - lo)) / 2 + SET_DOWN_CLEAR
        spec = spec_of(scene)
        names = set(scene.items) | set(cr.bodied_places(spec)) | set(spec.get("tools") or {})
        tall = []
        for name in names - {item}:
            if not scene.in_play(name):
                continue
            blo, bhi = scene.box(name)
            if np.isfinite(blo).all() and bhi[2] - TABLE_Z > TURN_CLEAR_H:
                tall.append((blo[:2], bhi[:2]))
        b = scene.model.body("base").id
        base, fwd = scene.data.xpos[b][:2], scene.data.xmat[b].reshape(3, 3)[:2, 0]
        grid = np.arange(-SET_DOWN_REACH, SET_DOWN_REACH + 1e-9, 0.02)
        cands = sorted((near + np.array([dx, dy]) for dx in grid for dy in grid),
                       key=lambda p: float(np.linalg.norm(p - near)))  # fmt: skip
        spot["xy"] = None
        for p in cands:
            if (np.linalg.norm(p - near) > SET_DOWN_REACH or not SET_DOWN_AHEAD[0] <= float(np.dot(p - base, fwd))
                    <= SET_DOWN_AHEAD[1] or not ((p >= SAFE_TABLE[0]).all() and (p <= SAFE_TABLE[1]).all())):  # fmt: skip
                continue
            if all(float(np.linalg.norm(np.maximum(np.maximum(blo - p, p - bhi), 0.0))) > swing for blo, bhi in tall):
                spot["xy"] = p
                break
        return spot["xy"]

    return at


def free_spot(
    scene, item: str, near, reach: float = SET_DOWN_REACH, supports=(), ahead=None, radius=None, avoid=None
) -> tuple[np.ndarray, float]:
    """(xy, z): the free spot nearest ``near`` (world xy, on a 2 cm grid within ``reach``) where ``item`` can stand and
    the height it stands at: on the worktop within SAFE_TABLE, or on the flat floor of a place in ``supports`` (a
    tray) at least SUPPORT_EDGE inside its rim; its footprint SET_DOWN_CLEAR off every other object, place, tool and
    the board (a crumb: 1 cm); with ``ahead`` (min, max), that far in front of the person's base. (Solo r5: set down
    straight under the hand, the stood-up ketchup landed on the dish tray's rim, fell over, and the regrasp missed it
    by 12.9 cm.)"""
    lo, hi = scene.box(item)
    r = float(max(hi[:2] - lo[:2])) / 2 if radius is None else float(radius)
    spec = spec_of(scene)
    names = set(scene.items) | set(cr.bodied_places(spec)) | set(spec.get("tools") or {}) | {scene.engine.board}
    floors = []
    for name in supports:
        blo, bhi = scene.box(name)
        floors.append((name, blo[:2] + r + SUPPORT_EDGE, bhi[:2] - r - SUPPORT_EDGE, blo[:2] - r, bhi[:2] + r))
    keep_out = {}
    for name in names - {item, None, *supports}:
        if not scene.in_play(name):
            continue
        blo, bhi = scene.box(name)
        if not np.isfinite(blo).all() or bhi[2] - blo[2] < 0.003:
            continue
        clear = 0.01 if float(max(bhi[:2] - blo[:2])) < 0.02 else SET_DOWN_CLEAR
        keep_out[name] = (blo[:2] - r - clear, bhi[:2] + r + clear)
    near = np.asarray(near, float)[:2]
    grid = np.arange(-reach, reach + 1e-9, 0.02)
    cands = sorted(
        (near + np.array([dx, dy]) for dx in grid for dy in grid), key=lambda p: float(np.linalg.norm(p - near))
    )
    b = scene.model.body("base").id
    base, fwd = scene.data.xpos[b][:2], scene.data.xmat[b].reshape(3, 3)[:2, 0]
    why = {"taken": set(), "too near or far": 0, "a rim": 0, "off the table": 0}
    for p in cands:
        if avoid is not None and np.linalg.norm(p - avoid) < max(0.10, 2 * r):
            continue
        if np.linalg.norm(p - near) > reach:
            continue
        hit = [n for n, (b0, b1) in keep_out.items() if (b0 <= p).all() and (p <= b1).all()]
        if hit:
            why["taken"].update(hit)
            continue
        if ahead is not None and not ahead[0] <= float(np.dot(p - base, fwd)) <= ahead[1]:
            why["too near or far"] += 1
            continue
        on = [name for name, f0, f1, _, _ in floors if (f0 <= p).all() and (p <= f1).all()]
        if on:
            return p, support_top(scene, on[0], p)
        if any((b0 <= p).all() and (p <= b1).all() for _, _, _, b0, b1 in floors):
            why["a rim"] += 1
            continue
        if (p >= SAFE_TABLE[0]).all() and (p <= SAFE_TABLE[1]).all():
            return p, TABLE_Z
        why["off the table"] += 1
    why["taken"] = sorted(why["taken"])
    raise SkillError(f"no free worktop within {reach * 100:.0f} cm of {np.round(near, 2).tolist()} to set the {item} "
                     f"down (base at {np.round(base, 2).tolist()}; {why})")  # fmt: skip


def lean_over_radius(height: float, tilt_deg: float) -> float:
    """m from an own spot within which a standing sauce bottle is passed over, not beside, by a bottle ``height`` m
    tall held over the spot leaning ``tilt_deg`` from the vertical (60 at most): OWN_SPOT_OVER_R and how far past its
    base the held bottle's upper end sweeps (plan_put_away's leaning_over)."""
    return OWN_SPOT_OVER_R + float(height) * math.sin(math.radians(min(float(tilt_deg), 60.0)))


def stand_room(scene, place: str, others):
    """``room(xy, radius) -> m``: the room around a bottle's base (a disc of ``radius``) stood at world ``xy`` on
    ``place``'s floor, from the base's edge to the nearest outline (world xy) of what rises over that floor: the place's
    own walls and rim, piece by piece, and each of ``others`` (names) lying there, a standing bottle by its base's
    circle; negative where one overlaps the base. The outlines are measured once, when it is made."""
    from cooke.kitchen.props import geom_points

    from .agent import _hull_gap, hull

    floor = support_top(scene, place, scene.centre(place)[:2])
    outlines, circles = [], []
    for g in scene.geoms(place):
        pts = geom_points(scene.model, scene.data, [g])
        if pts.size and float(pts[:, 2].max()) > floor + 0.003:
            outlines.append(hull(pts[:, :2]))
    for name in others:
        pts = geom_points(scene.model, scene.data, scene.geoms(name))
        if not pts.size or float(pts[:, 2].max()) <= floor + 0.003:
            continue
        standing = sk.tilt_deg(scene, name) < UPRIGHT_OK_DEG
        if (spec_of(scene)["objects"].get(name) or {}).get("class") == "sauce_bottle" and standing:
            local = (pts - pts.mean(axis=0)) @ scene.data.xmat[scene.body(name)].reshape(3, 3)
            circles.append((scene.centre(name)[:2], 0.5 * float(np.ptp(local, axis=0).min())))
        else:
            outlines.append(hull(pts[:, :2]))

    def room(xy, radius: float) -> float:
        p = np.asarray(xy, float)[:2]
        gaps = [_hull_gap(p[None], o) for o in outlines]
        gaps += [float(np.linalg.norm(p - c)) - r for c, r in circles]
        return min(gaps, default=1.0) - float(radius)

    return room


def bottle_radius(scene, item: str) -> float:
    """m: a bottle's base radius, half its least extent in its own frame (its cylinders' points are their boxes'
    corners, so its world box is wider than it)."""
    from cooke.kitchen.props import geom_points

    pts = geom_points(scene.model, scene.data, scene.geoms(item))
    local = (pts - pts.mean(axis=0)) @ scene.data.xmat[scene.body(item)].reshape(3, 3)
    return 0.5 * float(np.ptp(local, axis=0).min())


def base_xy(scene, item: str) -> np.ndarray:
    """World xy of a bottle's base: the middle of its lower end along its own axis (toward its nozzle), where it stands
    when let go however it leans in the hand."""
    from cooke.kitchen.props import geom_points

    R = scene.data.xmat[scene.body(item)].reshape(3, 3)
    pts = geom_points(scene.model, scene.data, scene.geoms(item))
    mean = pts.mean(axis=0)
    local = (pts - mean) @ R
    lo, hi = local.min(axis=0), local.max(axis=0)
    return (mean + R @ np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]))[:2]


def base_room(scene, item: str, dest: str):
    """``fn(xy) -> m``: stand_room for the bottle ``item`` on ``dest``, with its base's radius, measured now among what
    lies there (the place's own spots: own_spot, aimed_into)."""
    names = (set(scene.items) | set(spec_of(scene).get("tools") or {})) - {item, dest}
    room = stand_room(scene, dest, sorted(n for n in names if scene.in_play(n) and scene.inside_xy(n, dest)))
    radius = bottle_radius(scene, item)
    return lambda xy: room(xy, radius)


def own_spot(scene, item: str, dest: str, spots, R) -> np.ndarray:
    """Where a bottle stands on a place with its own ``spots`` (world xy; ``R``: the place's frame). The own spots are
    taken farthest from him first, as before (a later bottle never passes over an earlier one): the farthest one with
    BOTTLE_BASE_GAP of room for its base (stand_room), else the point with that room nearest it within
    BOTTLE_SPOT_SEARCH_M (BOTTLE_SPOT_STEP_M apart in the place's frame), else the point there with the most room if
    it overlaps nothing; then the next own spot so; else, as before, the own spot farthest from what lies there. (The
    spots lie between the dishes' stack and the turner, with 0.5-1 cm to spare each side when the 12 cm square plates
    lie square at the tray's far end, dish_steps. Laid as carried, 13-32 deg off square and 1-2 cm short of it, their
    corners reached under the spots: let down on a plate's rim, the bottle fell over when let go, the ketchup off the
    tray and the table in one perturbation run, the mustard beside the ketchup in another and, onto the turner
    or the plates, in every other episode. The nearer spot taken first because the turner, laid 10 deg off its edge,
    left the farther one 0.4 mm short, the mustard carried over the ketchup to it knocked it off the tray: replay
    r502seq2.)"""
    room = base_room(scene, item, dest)
    near = base_point(scene, 0.0, 0.0)[:2]
    grid = np.arange(-BOTTLE_SPOT_SEARCH_M, BOTTLE_SPOT_SEARCH_M + 1e-9, BOTTLE_SPOT_STEP_M)
    for s in sorted(spots, key=lambda p: -float(np.linalg.norm(p - near))):
        if room(s) >= BOTTLE_BASE_GAP:
            return s
        cands = [(float(np.hypot(dx, dy)), s + R @ np.array([dx, dy])) for dx in grid for dy in grid]
        rooms = [room(p) for _, p in cands]
        found = [(d, k) for k, ((d, _), r) in enumerate(zip(cands, rooms)) if r >= BOTTLE_BASE_GAP]
        if found:
            return cands[min(found)[1]][1]
        k = int(np.argmax(rooms))
        if rooms[k] >= 0.0:
            return cands[k][1]
    centres = [scene.centre(n)[:2] for n in scene.items if n != item and scene.inside_xy(n, dest)]
    return max(spots, key=lambda p: min((np.linalg.norm(p - o) for o in centres), default=1.0))


def set_down_spot(scene, item: str) -> tuple[np.ndarray, float | None]:
    """Where an object in his hand is put down to be dealt with later (a stopped skill's object, CleanupSkills.recover;
    a utensil to be taken again, lay_flat_steps): (xy, bottom z), the free spot nearest the hand pulled in to his easy
    reach (near_him), else nearest the hand itself, else (z None) straight below it, kept over the table. A utensil
    or kitchen tool hanging from the pinch falls flat when let go: its free circle is as wide as its length asks,
    TAKE_SET_DOWN_R at most (take_steps' limit on the cluttered worktop)."""
    lo, hi = scene.box(item)
    here = scene.centre(item)[:2]
    radius = float(max(hi[:2] - lo[:2])) / 2
    if (spec_of(scene)["objects"].get(item) or {}).get("class") in ("utensil", "kitchen_tool"):
        radius = max(radius, min(TAKE_SET_DOWN_R, float(max(hi - lo)) / 2))
    try:
        return free_spot(scene, item, near_him(scene, here), radius=radius)
    except SkillError:
        pass
    try:
        return free_spot(scene, item, here)
    except SkillError:
        return np.clip(here, SAFE_TABLE[0], SAFE_TABLE[1]), None


def still_standing(scene, item: str) -> None:
    if scene.data.xmat[scene.body(item)].reshape(3, 3)[2, 2] < 0.9:
        if not hasattr(scene, "fell_over"):
            scene.fell_over = set()
        scene.fell_over.add(item)
        raise SkillError(f"the {item} fell over when it was set down")


def to_local(scene, item: str, p_world) -> np.ndarray:
    """A world point in the prop's own frame (local_point's inverse)."""
    from cooke.kitchen.effects.cleanup import _inner

    b = _inner(scene.model, item)
    return scene.data.xmat[b].reshape(3, 3).T @ (np.asarray(p_world, float) - scene.data.xpos[b])


def utensil_ends(scene, item: str) -> dict:
    """A utensil lying on the table: ``grab`` (world, on its handle UTENSIL_HANDLE_IN in from the end), ``head`` (world
    unit vector from the handle toward the head, horizontal), ``tip`` (the head's end, in the utensil's own frame) and
    ``length``. Its long axis from its outline; the handle is the narrower end."""
    from cooke.kitchen.props import geom_points

    pts = geom_points(scene.model, scene.data, scene.geoms(item))
    xy = pts[:, :2]
    c = xy.mean(axis=0)
    u = np.linalg.svd(xy - c, full_matrices=False)[2][0]
    across = np.array([-u[1], u[0]])
    along, side = (xy - c) @ u, (xy - c) @ across
    ends = []
    for sign in (1.0, -1.0):
        edge = float(along.max() if sign > 0 else along.min())
        near = sign * along > sign * edge - 0.03
        ends.append((float(np.ptp(side[near])), sign, edge))
    _, sign, edge = min(ends)
    far = float(along.min() if sign > 0 else along.max())
    grab_xy = c + u * (edge - sign * UTENSIL_HANDLE_IN)
    near = np.linalg.norm(xy - grab_xy, axis=1) < 0.012
    top = float(pts[near, 2].max()) if near.any() else float(pts[:, 2].max())
    tip_world = np.r_[c + u * far, float(pts[:, 2].min())]
    return dict(grab=np.r_[grab_xy, top - 0.002], head=np.r_[-sign * u, 0.0], tip=to_local(scene, item, tip_world),
                length=float(np.ptp(along)))  # fmt: skip


def slot_floor(scene, rack: str, y: float) -> float:
    """The top of the rack's base rails under a slot at world ``y`` (its geoms spanning ``y`` in its lower half)."""
    from cooke.kitchen.props import geom_points

    lo_r, hi_r = scene.box(rack)
    mid = float(lo_r[2] + hi_r[2]) / 2
    tops = []
    for g in scene.geoms(rack):
        p = geom_points(scene.model, scene.data, [g])
        lo, hi = p.min(0), p.max(0)
        if lo[1] <= y <= hi[1] and hi[2] < mid:
            tops.append(float(hi[2]))
    return max(tops) if tops else float(lo_r[2]) + 0.012


def tray_owner_base(scene) -> np.ndarray:
    """World position of the person a tray's arrangement is laid out for (dishes on its far half, the turner along
    its near edge, the bottles between): the person on the low-x side of the table, whoever is placing. Every cleanup
    layout has him there and the robot or the second person across. Each person's view names himself ``base`` and
    the other ``other__base``, so with the arrangement taken from the actor's own base the partner stacked the plates
    on the person's near half, onto the turner: one plate stood on its edge against the rim and one hung over it
    (a two-person reference run)."""
    m, d = scene.model, scene.data
    named = [n for n in ("base", "other__base") if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) >= 0]
    bases = [d.xpos[m.body(n).id] for n in named]
    return min(bases, key=lambda b: float(b[0]))


def squares_dishes(scene, dest: str) -> bool:
    """Whether the dishes stacked on ``dest`` are squared with it (square_turn): a place with its own bottle spots
    (task_v11.yaml's tray), where the bottles stand between the dishes' stack and the turner."""
    return bool((spec_of(scene)["places"].get(dest) or {}).get("spots"))


def own_half(scene, name: str) -> float:
    """m: half the larger side of ``name``'s outline in its own frame (a square dish: half its side, as it lies)."""
    from cooke.kitchen.props import geom_points

    p = geom_points(scene.model, scene.data, scene.geoms(name))
    R = scene.data.xmat[_inner_body(scene, name)].reshape(3, 3)
    local = (p - p.mean(axis=0)) @ R
    return 0.5 * float(max(np.ptp(local[:, 0]), np.ptp(local[:, 1])))


def tray_frame(scene, dest: str):
    """(middle, near, along, half_near): a tray's middle (world xy), its own axis toward the actor's side of the table
    (``near``) and the one along its near edge, and its half extent toward the actor. His side, not his base: having
    stepped left to take the turner, his base was off the tray's +y side, so the turner's place came out 20 cm off the
    tray, over the sauce bin; turned there, it came down 34 cm on a slant and lay at 123 deg."""
    b = _inner_body(scene, dest)
    R = scene.data.xmat[b].reshape(3, 3)[:2, :2]
    lo, hi = scene.box(dest)
    c = (lo[:2] + hi[:2]) / 2
    base = tray_owner_base(scene)
    toward = np.array([1.0 if float(base[0]) > table_middle_x(scene) else -1.0, 0.0])
    axes = [R[:, 0], -R[:, 0], R[:, 1], -R[:, 1]]
    near = max(axes, key=lambda a: float(a @ toward))
    along = np.array([-near[1], near[0]])
    half = (hi[:2] - lo[:2]) / 2
    return c, near, along, float(abs(near[0]) * half[0] + abs(near[1]) * half[1])


def _inner_body(scene, item: str) -> int:
    from cooke.kitchen.effects.cleanup import _inner

    return _inner(scene.model, item)


def long_axis(scene, item: str) -> tuple[np.ndarray, float]:
    """(an item's long axis, world xy unit; its width across it) from its outline as it lies or hangs now."""
    from cooke.kitchen.props import geom_points

    p = geom_points(scene.model, scene.data, scene.geoms(item))[:, :2]
    u = np.linalg.svd(p - p.mean(axis=0), full_matrices=False)[2][0]
    across = np.array([-u[1], u[0]])
    return u, float(np.ptp(p @ across))


def tool_bottom(scene, dest: str, item: str, xy) -> float:
    """The height a kitchen tool is let go at, at ``xy``: over the highest thing under its whole outline there (the
    tray's floor, else a plate's or a bowl's top). Held, it passes through the dishes; let go inside a plate under its
    far end, it threw the plates 4 cm and the tray 5.3 cm."""
    from cooke.kitchen.props import geom_points

    mine = geom_points(scene.model, scene.data, scene.geoms(item))[:, :2]
    shift = np.asarray(xy, float)[:2] - (mine.min(axis=0) + mine.max(axis=0)) / 2
    lo, hi = mine.min(axis=0) + shift, mine.max(axis=0) + shift
    top = stack_top_at(scene, dest, xy, 0.04, exclude={item})
    for name in scene.items:
        if name in (item, dest) or not scene.in_play(name):
            continue
        olo, ohi = scene.box(name)
        if olo[0] < hi[0] and ohi[0] > lo[0] and olo[1] < hi[1] and ohi[1] > lo[1] and olo[2] < top + 0.15:
            top = max(top, float(ohi[2]))
    return top


def dishes_on(scene, item: str) -> list[str]:
    """The plates and bowls resting on ``item`` (wait_for_top)."""
    lo, hi = scene.box(item)
    c = (lo[:2] + hi[:2]) / 2
    out = []
    for name, o in spec_of(scene)["objects"].items():
        if name == item or o["class"] not in ("plate", "bowl") or not scene.in_play(name):
            continue
        olo, ohi = scene.box(name)
        if np.linalg.norm((olo[:2] + ohi[:2]) / 2 - c) < 0.05 and lo[2] < olo[2] < hi[2] + 0.01:
            out.append(name)
    return out


def broom_geo(scene, broom: str) -> dict:
    """The broom's geometry (cleanup_effects.BROOMS) by its layout asset: RoboDojo's broom of v10, the iron-shaped
    scrub brush of v11 (``scene``: the skills' scene or the State Engine)."""
    from cooke.kitchen.effects.cleanup import broom_geometry

    engine = getattr(scene, "engine", scene)
    return broom_geometry((getattr(engine, "records", {}).get(broom) or {}).get("asset", ""))


def pan_geo(scene, pan: str) -> dict:
    """The dustpan's geometry (cleanup_effects.PANS) by its layout asset: RoboDojo's of v10, the compact one of v11."""
    from cooke.kitchen.effects.cleanup import pan_geometry

    engine = getattr(scene, "engine", scene)
    return pan_geometry((getattr(engine, "records", {}).get(pan) or {}).get("asset", ""))


def grab_local(scene, tool: str):
    """A tool's grab point in its own frame (TOOL_GRABS; a broom's or a dustpan's from its geometry when it names one:
    the scrub brush's grip bar, the compact pan's handle), None for a tool without one."""
    if tool not in TOOL_GRABS:
        return None
    if TOOL_GRABS[tool] is BROOM_GRAB and broom_geo(scene, tool).get("grab") is not None:
        return tuple(broom_geo(scene, tool)["grab"])
    if TOOL_GRABS[tool] is PAN_GRAB and pan_geo(scene, tool).get("grab") is not None:
        return tuple(pan_geo(scene, tool)["grab"])
    return TOOL_GRABS[tool]


def kit_of(scene) -> dict:
    """The actor's own cleaning set, the same models on each side: the sweep set (task.yaml
    ``sweep_sets``: ``broom``, ``pan``) of the dustpan his two-person role names (the scene's ``pair_role``,
    cleanup.rules.pair_role: the partner's is the robot side's), else whose dustpan lies nearest its base, the nearest
    wiping ``towel``, and ``flip`` (with the worktop's middle ``mid_x``) when it faces the other way, as the partner
    across the table does (canon). Without a role the partner gets the robot side's set only with
    CLEANUP_PARTNER_TOOLS=1; else the person's (out of his reach, so he leaves sweeping and wiping to the person, as in
    two-person runs)."""
    spec = spec_of(scene)
    b = scene.model.body("base").id
    base = scene.data.xpos[b][:2]
    role = getattr(scene, "pair_role", None)
    if scene.data.xmat[b].reshape(3, 3)[0, 0] < 0.0 and not motion_settings.PARTNER_TOOLS and not role:
        return dict(broom="hand_brush", pan="dustpan", towel="dish_towel", flip=False, mid_x=None)

    def away(name):
        return float(np.linalg.norm(scene.centre(name)[:2] - base))

    sets = spec.get("sweep_sets") or [dict(broom="hand_brush", pan="dustpan")]
    if role:
        kit = dict(next(s for s in sets if s["pan"] == role["pan"]))
    else:
        kit = dict(min(sets, key=lambda s: away(s["pan"])))
    towels = [t for t, cfg in spec["tools"].items() if (cfg or {}).get("use") == "wipe"] or ["dish_towel"]
    kit["towel"] = min(towels, key=away)
    kit["flip"] = bool(scene.data.xmat[b].reshape(3, 3)[0, 0] < 0.0)
    kit["mid_x"] = table_middle_x(scene) if kit["flip"] else None
    return kit


def table_middle_x(scene) -> float:
    """The worktop's middle along x, as two_human/pair_scene.build measures it (the counter's top geoms' boxes):
    the partner stands mirrored about it, facing back (second base x = lo + hi - first)."""
    m, d = scene.model, scene.data
    lo, hi = math.inf, -math.inf
    for g in range(m.ngeom):
        if "preparation_counter" in m.body(int(m.geom_bodyid[g])).name and "_top" in m.geom(g).name:
            R = d.geom_xmat[g].reshape(3, 3)
            c, e = d.geom_xpos[g] + R @ m.geom_aabb[g, :3], np.abs(R) @ m.geom_aabb[g, 3:]
            lo, hi = min(lo, float(c[0] - e[0])), max(hi, float(c[0] + e[0]))
    return (lo + hi) / 2


def level_in_hand(scene, h, tool: str) -> None:
    """The held flat ``tool`` set level in ``h``'s hand now (its thin axis vertical, its heading kept): attach-style."""
    side = h.held_side(tool)
    if side is None or tool not in h.attached:
        return
    rec = scene.engine.records[tool]
    k = int(np.argmin(np.asarray(rec["hi"]) - np.asarray(rec["lo"])))
    _, rel_p, rel_R = h.attached[tool]
    p, R = h._hand_pose(side)
    Rb = tool_frames(scene, h, tool)["Rb"] if tool in getattr(h, "body_id", {}) else np.eye(3)
    R_root = R @ rel_R @ Rb.T
    n = R_root[:, k] if R_root[2, k] >= 0 else -R_root[:, k]
    axis = np.cross(n, [0.0, 0.0, 1.0])
    sin = float(np.linalg.norm(axis))
    if sin < 1e-6:
        return
    turn = rotation_about(axis / sin, math.atan2(sin, float(n[2])))
    h.attached[tool] = (side, rel_p, R.T @ turn @ R_root @ Rb)


def tool_frames(scene, h, tool: str) -> dict:
    """The tool's rigid frames, once per person and tool: the attached body's pose and the grab point (grab_local) in
    the state engine's root body frame, and the root body's home pose (engine.home, home_R)."""
    frames = h.__dict__.setdefault("tool_frames", {})
    if tool in frames:
        return frames[tool]
    from cooke.kitchen.effects.cleanup import _inner

    eng, d = scene.engine, scene.data
    rec = eng.records[tool]
    root, b, inner = rec["body"], h.body_id[tool], _inner(scene.model, tool)
    R_root = d.xmat[root].reshape(3, 3)

    def in_root(k):
        return R_root.T @ (d.xpos[k] - d.xpos[root]), R_root.T @ d.xmat[k].reshape(3, 3)

    R0 = np.asarray(eng.home_R[tool], float)
    p0 = np.asarray(eng.home[tool], float) - R0 @ ((np.asarray(rec["lo"]) + np.asarray(rec["hi"])) / 2)
    pb, Rb = in_root(b)
    pi_, Ri = in_root(inner)
    grab = pi_ + Ri @ np.asarray(grab_local(scene, tool), float)
    frames[tool] = dict(root=root, pb=pb, Rb=Rb, grab=grab, p0=p0, R0=R0)
    return frames[tool]
