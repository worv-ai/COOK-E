from __future__ import annotations

import math
import os
import mujoco
import numpy as np
from cooke.human.human_retarget import _frame
from cooke.human.natural_human import side_palm
from . import rules as cr
from cooke.human import human_skills as sk
from cooke.human.human_skills import SkillError, grip, holder, rotation_about, tilt_steps, to_point, up

from cooke.tasks.cleanup.motion_settings import (
    AIM_BIAS_M, BASE_SLACK_M, BASKET_AIM_TRIES, BASKET_IN_M, BASKET_SPREAD, BOTTLE_CLEAR, BOTTLE_ROOM,
    CARRY_LIFT, CUTLERY_CLEAR, CUTLERY_LIFT, DISH_EDGE, DISH_HOME_M, DISH_WALL, HOME_YAW_MAX_DEG, LIFT,
    LYING_BOTTLE, LYING_GRAB_FRAC, OVER, OVER_REACH_CLEAR_M, OVER_REACH_LEAN_DEG, OWN_SPOT_OVER_R,
    PICK_STEP_AT_M, PLATE_SPOT_TOL, RELEASE_GAP, RIM_GAP, RIM_IN, RIM_OUT, RIM_UP, SET_DOWN_AHEAD,
    SET_DOWN_AT_AHEAD, SET_DOWN_OVER, SPOT_PART_DOWN_M, SPOT_STEP_M, STANDIN_AHEAD_M, TABLE_Z,
    TOOL_GAP, TRAY_RIM, UPRIGHT_AT, UPRIGHT_OK_DEG, UPRIGHT_OVER, UPRIGHT_TRIES, UTENSIL_CUP_STEP_IN_M,
    UTENSIL_CUP_STEP_M, UTENSIL_CUP_WALL, UTENSIL_FLAT_H, UTENSIL_HANDLE_IN, UTENSIL_MISS_M,
    UTENSIL_OVER, UTENSIL_REACH_M, UTENSIL_REAIM_M, UTENSIL_TRANSIT, WAY_NEAR,
)
from cooke.tasks.cleanup import support_geometry
from cooke.tasks.cleanup.support_geometry import (
    _inner_body, _one, base_point, base_room, carried_point_target, carried_target, carry_steps,
    cls_of, dest_of, dishes_on, displaced, is_put_away, lean_over_radius, local_point, long_axis,
    own_half, own_spot, path_top, pinch_world, place_for, place_point, set_down_spot, side_toward,
    slot_floor, spec_of, squares_dishes, stack_top_at, still_standing, support_top, surface_below,
    tool_bottom, tray_frame, tray_owner_base, turn_spot, utensil_ends,
)


def reach_step(scene, item: str, grab, side=None) -> dict:
    """A call phase: a step toward ``grab`` (a world point's callable) before the reach when the item was moved from
    where it started and the grab point is beyond PICK_STEP_AT_M from his base (nothing otherwise). The item is kept in
    the human's ``reach_stepped`` while it was so taken (a placement after it steps to its place: spot_step)."""

    def step(h):
        stepped = h.__dict__.setdefault("reach_stepped", set())
        stepped.discard(item)
        if h.natural is None or not displaced(scene, item):
            return
        base = scene.data.xpos[scene.model.body("base").id]
        if float(np.linalg.norm(np.asarray(grab(), float)[:2] - base[:2])) <= PICK_STEP_AT_M:
            return
        stepped.add(item)
        h.queue.insert(0, dict(kind="stance", point=lambda _h: np.asarray(grab(), float),
                               side=side or side_toward(scene, grab), max_step=SPOT_STEP_M))  # fmt: skip

    return dict(kind="call", fn=step)


def spot_step(item: str, point, side) -> dict:
    """A call phase: after a pick reach_step stepped for, a step toward the place's ``point`` (a world point's
    callable) before the carry (nothing otherwise: the references' placements are planned from where they stand).
    From the stance the step left, the turner's tray spot was out of reach ('onto the tray: over what is on the way:
    right hand pose unreachable (the body ends 5.7 cm from the target)', ref_solo_v3_pickstep_cancelled seed 401)."""

    def step(h):
        if item not in getattr(h, "reach_stepped", ()) or h.natural is None:
            return
        h.queue.insert(0, dict(kind="stance", point=lambda _h: np.asarray(point(), float), side=side,
                               max_step=SPOT_STEP_M))  # fmt: skip

    return dict(kind="call", fn=step)


def pick_at(human, item: str, grab, name: str, side=None, top: bool = False) -> list[dict]:
    """A top pinch at a world grab point (human_skills.pick_steps' steps: over it, down, close, check it is held) with
    the grab point registered, so that the grasp check measures the hand against it, not against the object's origin
    (r1: a bowl's rim 4.9 cm, the broom's handle 8.6 cm away: 'grasp rejected'), and with ``side`` (a callable of
    the human) naming the hand. ``top``: always the palm-down pinch, whatever natural_human's classification (r4/r5:
    the broom, tilted 8 deg, measured 12 cm tall and near the shoulder, was re-classified for the bottle's side grasp
    as the hand closed; the arm turned to it and the pinch slid 6-9 cm off the broom)."""
    human.grab_points[item] = grab
    chosen = {}

    def pick_side(h):
        if "s" not in chosen:
            if side is not None:
                chosen["s"] = side(h)
            else:
                chosen["s"] = h.natural.side_for(item, h.objects_h()) if h.natural is not None else "r"
            if h.natural is not None:
                h.natural.classify(chosen["s"], item)
        return chosen["s"]

    def keep_top(h):
        s = pick_side(h)
        if h.natural is not None:
            h.natural.item[s], h.natural.kind[s], h.natural.upright[s] = item, "top", False

    def held(h):
        if item not in h.attached:
            raise SkillError(f"the hand closed but did not hold {item}")

    over = to_point(lambda h: grab() + [0.0, 0.0, 0.08], pick_side, gripper=1.0)
    if not top:
        return [dict(kind="steps", name=name, steps=[over, to_point(lambda h: grab(), pick_side), grip(pick_side, 0.0)]),
                dict(kind="call", fn=held)]  # fmt: skip
    return [
        dict(kind="steps", name=name, steps=[over]),
        dict(kind="call", fn=keep_top),
        dict(kind="steps", name=name, steps=[to_point(lambda h: grab(), pick_side), grip(pick_side, 0.0)]),
        dict(kind="call", fn=held),
    ]  # fmt: skip


def centre_top(scene, item: str):
    return lambda: np.r_[scene.centre(item)[:2], scene.top(item) - 0.004]


def rim_pick(scene, human, item: str, name: str, side=None, at=None) -> list[dict]:
    """A bowl or a plate taken by its rim as people take one (the palm-down pinch on a flat dish looked
    wrong): the thumb on top of the rim, the index finger under it, the forearm turned thumb-up with the palm toward
    the body's middle and the fingers pointing at the dish's centre; the hand comes in level from outside the rim.
    natural_human's ``bowl_grasps`` hook with its thumb/index family (the precedent: ToastBread's rack_pinch), set
    before the reach so that the whole approach is made in the grip's shape; tilts compose on top of it.

    ``at``: the rim point's direction from the centre (a callable of the human, world, horizontal); default the one
    toward the working shoulder."""
    chosen = {}

    def pick_side(h):
        if "s" not in chosen:
            chosen["s"] = side(h) if side is not None else h.natural.side_for(item, h.objects_h())
        return chosen["s"]

    def outward(h):
        if at is not None:
            v = np.asarray(at(h), float).copy()
        else:
            s = pick_side(h)
            d_h = h.natural.reach_dir(s, h.frame.point(scene.centre(item)))
            v = -(h.frame.R.T @ d_h)
        v[2] = 0.0
        return v / max(float(np.linalg.norm(v)), 1e-9)

    def grab_now():
        return chosen["grab"]

    def c_grip(h):
        s = pick_side(h)
        lo, hi = scene.box(item)
        radius = 0.5 * float(min((hi - lo)[:2]))
        out = outward(h)
        c = scene.centre(item)
        chosen["out"] = out
        chosen["grab"] = np.r_[c[:2] + out[:2] * (radius - RIM_IN), scene.top(item) - 0.004]
        nat = h.natural
        nat.classify(s, item)
        nat.prepare_bowl_hand(s)
        pinch = nat.index_pinches[s]
        closure = pinch.closure_for(RIM_GAP)
        opposition = pinch.at(closure)[1]
        fingers = h.frame.R @ -out
        R = _frame(np.array([0.0, 0.0, -1.0]), side_palm(s, fingers, 90.0)) @ _frame(
            opposition, np.array([-1.0, 0.0, 0.0])
        ).T
        nat.bowl_grasps[s] = (R, closure)
        h.body.closure[s] = max(0.0, closure - 0.08)
        h.grab_points[item] = grab_now

    def outside(h):
        return chosen["grab"] + np.r_[chosen["out"][:2] * RIM_OUT, RIM_UP]

    def held(h):
        if item not in h.attached:
            raise SkillError(f"the hand closed on the {item}'s rim but did not hold it")

    return [
        dict(kind="call", fn=c_grip),
        dict(kind="steps", name=name, steps=[to_point(outside, pick_side, gripper=1.0),
                                              to_point(lambda h: chosen["grab"], pick_side), grip(pick_side, 0.0)]),
        dict(kind="call", fn=held),
    ]  # fmt: skip


def onto_open_place(scene, item: str) -> bool:
    """Whether ``item`` goes onto an open place (mode "on": the real draft's white plate) rather than into one."""
    return (spec_of(scene)["places"].get(place_for(scene, dest_of(scene, item))) or {}).get("mode") == "on"


def bottle_grab(scene, item: str):
    """A bottle's direct grab point: an upright one's cap from above, a lying one's upper side toward its nozzle
    (LYING_GRAB_FRAC), or its middle when it goes onto an open place."""

    def grab():
        c, top = scene.centre(item), scene.top(item)
        R = scene.data.xmat[scene.body(item)].reshape(3, 3)
        if R[2, 2] > 0.7:
            return np.r_[c[:2], top - 0.015]
        lo, hi = scene.box(item)
        frac = 0.0 if onto_open_place(scene, item) else LYING_GRAB_FRAC
        p = c + R[:, 2] * (frac * float(max(hi - lo)) / 2)
        return np.r_[p[:2], top - 0.004]

    return grab


def pick(scene, human, item: str, name: str, side=None) -> list[dict]:
    """The grasp for an object of the task: the stand-in's own for bottles (its hand ``side`` if given; when it loops
    on a far bottle, the direct pinch: r2, the hot sauce and the mayonnaise at x 0.70-0.72 'no progress after 16
    moves'; a bottle more than STANDIN_AHEAD_M ahead is taken by the direct pinch at once), a top pinch at a grab
    point otherwise (a bowl's and a plate's near rim, an object's top centre). A moved one far from his base is
    stepped toward first (reach_step)."""
    kind = cls_of(scene, item) if item in spec_of(scene)["objects"] else "tool"
    grab = bottle_grab(scene, item) if kind == "sauce_bottle" else centre_top(scene, item)
    return [reach_step(scene, item, grab, side), *_pick(scene, human, item, name, side, kind)]


def _pick(scene, human, item: str, name: str, side, kind: str) -> list[dict]:
    if kind == "sauce_bottle":
        direct = pick_at(human, item, bottle_grab(scene, item), name, side)
        b = scene.model.body("base").id
        ahead = float((scene.data.xmat[b].reshape(3, 3).T @ (scene.centre(item) - scene.data.xpos[b]))[0])
        if ahead > STANDIN_AHEAD_M:
            return direct
        human.grab_points.pop(item, None)
        fallback = [dict(kind="call", fn=lambda h: h.grab_points.__setitem__(item, bottle_grab(scene, item))),
                    *direct]  # fmt: skip
        phases = [dict(kind="standin", item=item, until="attached", name=name, fallback=fallback)]
        if side is not None:
            phases.insert(0, dict(kind="call", fn=lambda h: setattr(h, "force_side", side(h))))
        return phases
    if kind == "bowl":
        return rim_pick(scene, human, item, name, side)
    if kind == "plate":
        return rim_pick(scene, human, item, name, side)
    return pick_at(human, item, centre_top(scene, item), name, side)


def clear_lift(h, scene, item: str) -> np.ndarray:
    """Straight up until the held item's bottom is BOTTLE_CLEAR over the worktop (at least 10 cm up)."""
    pinch = pinch_world(h, h.holding(item))
    bottom = float(scene.box(item)[0][2])
    return pinch + np.array([0.0, 0.0, max(LIFT, TABLE_Z + BOTTLE_CLEAR - bottom)])


def lift_steps(item: str, dz: float = LIFT, name: str = "lift") -> dict:
    return dict(kind="steps", name=name, steps=[up(holder(item), dz)])


def place_steps(scene, item: str, xy_fn, bottom_fn, name: str, over_m: float = OVER) -> list[dict]:
    """Clear of what lies on the way, over the destination, down to just above it, open, withdraw (each target
    computed when the step is taken)."""

    def over(h):
        return carried_target(h, scene, item, xy_fn(), bottom_fn() + over_m)

    def down(h):
        return carried_target(h, scene, item, xy_fn(), bottom_fn() + RELEASE_GAP)

    return [
        carry_steps(scene, item, xy_fn, name),
        dict(kind="steps", name=f"{name}: over it", steps=[to_point(over, holder(item))]),
        dict(kind="steps", name=f"{name}: down", steps=[to_point(down, holder(item))]),
        dict(kind="steps", name=f"{name}: let go",
             steps=[grip(holder(item), 1.0), up(lambda h: h.last_released_side, 0.10)]),
    ]  # fmt: skip


def precise(h) -> None:
    """Centimetre-precise arm targets for the rest of the skill (human_skills' precise_motion: IK position weight 10)."""
    h.precise_motion = True


def upright_steps(scene, item: str, at=None) -> list[dict]:
    """Stand a held bottle up (nozzle up) if it lies: one tilt about the horizontal axis that raises its nozzle, the
    hand meanwhile brought in front of its shoulder (r1: turned where it was picked, at the table's middle, the arm
    ran out of reach), high enough for the bottle's lower end, as far below the hand as the hand holds it from that
    end, to pass 10 cm over the table (r7: the 21 cm hot sauce, held near its nozzle and turned 20 cm over the table,
    hit the dish tray and threw it). (A yaw turning the nozzle across the body before a thumb-up roll, r8, was out of
    reach part way: 3.7 cm.) ``at``: a callable of the human giving the world xy to turn it over instead (where it is
    set down, or a spot clear of what stands around: turn_spot), or None for the point in front of the shoulder."""

    def turn(h):
        b = scene.body(item)
        axis = scene.data.xmat[b].reshape(3, 3)[:, 2]
        angle = math.degrees(math.acos(float(np.clip(axis[2], -1, 1))))
        if angle < 20.0:
            return
        rot = np.cross(axis, [0.0, 0.0, 1.0])
        rot = rot / max(np.linalg.norm(rot), 1e-9)
        lo, hi = scene.box(item)
        length = float(max(hi - lo))
        bottom = scene.centre(item) - axis * length / 2
        below = max(0.0, float(np.dot(pinch_world(h, h.holding(item)) - bottom, axis)))
        ahead, beside, height = UPRIGHT_AT
        ready = base_point(scene, ahead, beside if h.holding(item) == "l" else -beside)
        xy = at(h) if at is not None else None
        if xy is not None:
            ready[:2] = xy
        ready[2] = TABLE_Z + max(height, below + 0.12)
        h.queue.insert(0, dict(kind="steps", name="stand the bottle up",
                               steps=tilt_steps(item, rot, angle, where=lambda hh: ready)))  # fmt: skip

    return [dict(kind="call", fn=turn)]


def straighten(scene, item: str) -> dict:
    """A call: the held bottle turned again where it is, about the horizontal axis that raises its nozzle, by what its
    axis still leans from the vertical when that is more than UPRIGHT_OK_DEG; UPRIGHT_TRIES times at most."""

    def check(h, k=0):
        angle = sk.tilt_deg(scene, item)
        if k >= UPRIGHT_TRIES or h.held_side(item) is None or angle <= UPRIGHT_OK_DEG:
            return
        axis = scene.data.xmat[scene.body(item)].reshape(3, 3)[:, 2]
        rot = np.cross(axis, [0.0, 0.0, 1.0])
        rot = rot / max(float(np.linalg.norm(rot)), 1e-9)
        h.queue.insert(0, dict(kind="call", fn=lambda hh, k=k + 1: check(hh, k)))
        h.queue.insert(0, dict(kind="steps", name=f"straighten the {item} ({angle:.0f} deg)",
                               steps=tilt_steps(item, rot, angle)))  # fmt: skip

    return dict(kind="call", fn=check)


def aimed_into(scene, item: str, dest: str, *make_phases, spot=None, tol: float = 0.0, room=None, aim=None) -> dict:
    """A call after the way down into ``dest``: while the held ``item``'s centre is not BASKET_IN_M inside the place's
    rim (and, with ``spot``, a callable giving its spot's world xy, within ``tol`` of it: on a round plate a bottle set
    down on the rim's slope falls over), it goes over its spot and down again
    (``make_phases``: callables making those phases afresh, as the library consumes a phase's steps), BASKET_AIM_TRIES
    times at most; still off, the skill stops with the bottle in hand (the runner's recovery sets it down on the free
    worktop; nobody lets a bottle go beside the basket).

    ``room`` (a place's own spot, base_room: a callable making ``fn(xy) -> m`` from the world as it is then): instead of
    ``tol``, the bottle's base (base_xy) must overlap nothing lying there by more than BASE_SLACK_M (nor less room than
    at the spot itself, when the spot has none), and ``aim`` (a dict) keeps by how much the base fell short of the
    spot, which the next way down aims past it by (AIM_BIAS_M at most), as a person reaches a little farther when he
    sees it short. A phase maker may make a call (straighten) as well as steps. (In a two-person run the mustard came
    down 2.1 cm short of its spot between the turner and the plates, 0.9 cm from each, within 1.5 cm of the tray's
    rim; brought over the spot again and down without being straightened, it was let go leaning, its base 1.2 cm onto
    the turner's edge, and fell over the tray's far side and off the table.)"""

    def check(h, k=0):
        if h.held_side(item) is None:
            return
        c = scene.centre(item)[:2]
        target = np.asarray(spot(), float)[:2] if spot is not None else None
        if room is not None:
            at, fn = support_geometry.base_xy(scene, item), room()
            free = fn(at)
            placed = free >= min(0.0, fn(target)) - BASE_SLACK_M if target is not None else free >= -BASE_SLACK_M
        else:
            at, free = c, None
        off_spot = float(np.linalg.norm(at - target)) if target is not None else 0.0
        if room is None:
            placed = off_spot <= tol
        if scene.inside_xy(item, dest, -BASKET_IN_M) and placed:
            return
        if k >= BASKET_AIM_TRIES:
            off = np.round(c - scene.centre(dest)[:2], 3).tolist()
            onto = "" if free is None else f", its base {-100 * free:.1f} cm onto what lies there"
            raise SkillError(f"the {item} is not over the {dest} ({off} m from its middle, {100 * off_spot:.1f} cm "
                             f"from its spot{onto}): not let go there")  # fmt: skip
        if aim is not None and target is not None:
            bias = np.asarray(aim.get("bias", np.zeros(2)), float) + (target - at)
            aim["bias"] = bias * min(1.0, AIM_BIAS_M / max(float(np.linalg.norm(bias)), 1e-9))
        h.queue.insert(0, dict(kind="call", fn=lambda hh, k=k + 1: check(hh, k)))
        for make in reversed(make_phases):
            phase = make()
            h.queue.insert(0, dict(phase, name=f"{phase['name']} again") if "name" in phase else phase)

    return dict(kind="call", fn=check)


def wait_for_way(scene, human, item: str, dest: str) -> None:
    """SkillError while an object still to be put away stands taller than the carried ``item`` is lifted, on the
    first WAY_NEAR of the way from it to ``dest`` (where the carry is still low): that one goes first, as a person
    clears the way. Places (bin, holder, rack) stay where they are and are cleared by rising across. (In a pair run
    the partner tipping the cheddar bowl knocked the ketchup, still standing by it, over.)"""
    spec, where = spec_of(scene), (scene.engine.state or {}).get("where") or {}
    a = scene.centre(item)[:2]
    b = a + WAY_NEAR * (scene.centre(dest)[:2] - a)
    over = float(scene.box(item)[1][2]) + CARRY_LIFT
    for name, o in spec["objects"].items():
        if name == item or o["class"] == "leftover" or is_put_away(scene, name, where) or not scene.in_play(name):
            continue
        lo, hi = scene.box(name)
        if hi[2] > over and path_top(scene, human, item, a, b, blocks=_one(scene, name)) > TABLE_Z:
            raise SkillError(f"the {name} stands in the way: it goes first")


def plan_put_away(scene, human, item: str, held: bool = False):
    """``held``: a sauce bottle already in his hand (floor_plan: picked up lying from the floor), its own pick left
    out."""
    group = dest_of(scene, item)
    dest = place_for(scene, group)
    if not held:
        wait_for_way(scene, human, item, dest)
    kind = cls_of(scene, item)
    toward_dest = side_toward(scene, lambda: scene.centre(dest))
    if kind == "sauce_bottle":
        lying = scene.data.xmat[scene.body(item)].reshape(3, 3)[2, 2] < 0.7
        phases = ([] if held else pick(scene, human, item, f"take the {item}", side=toward_dest)) + [
            dict(
                kind="steps", name="lift it clear", steps=[to_point(lambda h: clear_lift(h, scene, item), holder(item))]
            )
        ]
        fell = item in getattr(scene, "fell_over", ())
        if lying and (LYING_BOTTLE == "lying" or (fell and dest in cr.bins(spec_of(scene)))):
            phases += place_steps(scene, item, lying_spot(scene, item, dest), lambda: scene.top(dest),
                                  f"into the {dest}", over_m=0.04)  # fmt: skip
            return phases, dict(item=item, dest=group, place=dest)
        open_place = (spec_of(scene)["places"].get(dest) or {}).get("mode") == "on"
        if lying and LYING_BOTTLE == "regrasp" and not open_place:
            here = {}
            trays = [p for p, c in spec_of(scene)["places"].items() if c.get("mode") == "on"]

            def choose(h):
                beside = UPRIGHT_AT[1] if h.holding(item) == "l" else -UPRIGHT_AT[1]
                lo, hi = scene.box(item)
                width = float(sorted(hi - lo)[1])
                here["xy"], here["z"] = support_geometry.free_spot(scene, item, base_point(scene, SET_DOWN_AT_AHEAD, beside)[:2],
                                                  supports=trays, ahead=SET_DOWN_AHEAD, radius=width / 2)  # fmt: skip

            phases += [dict(kind="call", fn=choose)] + upright_steps(scene, item, at=lambda h: here["xy"])
            carry, over, down, let_go = place_steps(scene, item, lambda: here["xy"], lambda: here["z"],
                                                    "set it down standing", over_m=SET_DOWN_OVER)  # fmt: skip
            phases += [straighten(scene, item), carry, over, straighten(scene, item), down, straighten(scene, item),
                       let_go]  # fmt: skip
            phases += [dict(kind="hold", name="let it settle", until=lambda h: False, timeout=0.5),
                       dict(kind="call", fn=lambda h: still_standing(scene, item))]  # fmt: skip
            phases += pick(scene, human, item, f"take the {item} again", side=toward_dest) + [lift_steps(item)]
        else:
            at = turn_spot(scene, item) if lying else None
            phases += upright_steps(scene, item, at=at) + [straighten(scene, item)]

        chosen = {}

        def spot():
            if "xy" in chosen:
                return chosen["xy"]
            c = scene.centre(dest)[:2]
            lo, hi = scene.box(dest)
            half = (hi[:2] - lo[:2]) / 2 - 0.03
            cfg = spec_of(scene)["places"].get(dest) or {}
            spread = float(cfg.get("spread", BASKET_SPREAD))
            cands = [c + np.array([sx * half[0] * spread, sy * half[1] * spread])
                     for sx in (-1, 1) for sy in (-1, 1)]  # fmt: skip
            if cfg.get("spots"):
                R = scene.data.xmat[_inner_body(scene, dest)].reshape(3, 3)[:2, :2]
                chosen["xy"] = own_spot(scene, item, dest, [c + R @ np.asarray(o, float) for o in cfg["spots"]], R)
                return chosen["xy"]
            others = [scene.centre(n)[:2] for n in scene.items if n != item and scene.inside_xy(n, dest)]
            near = base_point(scene, 0.0, 0.0)[:2]
            free = [p for p in cands if min((np.linalg.norm(p - o) for o in others), default=1.0) >= BOTTLE_ROOM]
            if free:
                chosen["xy"] = max(free, key=lambda p: float(np.linalg.norm(p - near)))
            else:
                chosen["xy"] = max(cands, key=lambda p: min((np.linalg.norm(p - o) for o in others), default=1.0))
            return chosen["xy"]

        def leaning_over(reach_lean: float = 0.0) -> float | None:
            """The top of a sauce bottle standing (UPRIGHT_OK_DEG) within lean_over_radius of the spot: what the held
            bottle's leaning upper end can reach (the 17 cm mustard at 26 deg: 7.5 cm, to the ketchup standing on the
            tray's other spot 7 cm away, which it knocked off while held over its own spot 4 cm up, final3_perturb 507
            186.5 s; straightened over the spot it still leaned 14 deg); None with none, or upright. Only bottles: the
            turner lying along the tray's edge and the plates stacked on its far half within that of the ketchup's
            spot, 22 deg over it, lifted the first bottle of every pair run for nothing (fix7_pair 38.6 s: +2 s there
            and the board sweep 33 -> 64 s after it, 227 -> 259 s). ``reach_lean``: deg, the lean a reach still to
            come gives the bottle, counted as if it leaned so already (OVER_REACH_LEAN_DEG for the reach over the
            spot)."""
            tilt = max(sk.tilt_deg(scene, item), reach_lean)
            if not own_spots or tilt <= UPRIGHT_OK_DEG:
                return None
            lo, hi = scene.box(item)
            radius, xy, top = lean_over_radius(float(hi[2] - lo[2]), tilt), np.asarray(spot(), float)[:2], None
            for name, o in spec_of(scene)["objects"].items():
                if name == item or o.get("class") != "sauce_bottle" or name not in scene.items or not scene.in_play(name):
                    continue
                lo, hi = scene.box(name)
                if np.linalg.norm((lo[:2] + hi[:2]) / 2 - xy) < radius and sk.tilt_deg(scene, name) < UPRIGHT_OK_DEG:
                    top = max(top or -np.inf, float(hi[2]))
            return top

        def over_basket():
            over = leaning_over(OVER_REACH_LEAN_DEG)
            return max(
                scene.top(dest) + (UPRIGHT_OVER if lying else 0.04),
                stack_top_at(scene, dest, spot(), OWN_SPOT_OVER_R if own_spots else 0.09, exclude={item}) + 0.02,
                -np.inf if over is None else over + OVER_REACH_CLEAR_M,
            )

        aim = {}

        def aimed():
            return spot() + aim.get("bias", 0.0)

        def over_it():
            return dict(kind="steps", name=f"into the {dest}: over it",
                        steps=[to_point(lambda h: carried_target(h, scene, item, aimed(), over_basket()),
                                        holder(item))])  # fmt: skip

        def down_in():
            return dict(kind="steps", name=f"into the {dest}: down",
                        steps=[to_point(lambda h: carried_target(h, scene, item, aimed(),
                                                                 support_top(scene, dest, spot()) + RELEASE_GAP),
                                        holder(item))])  # fmt: skip

        own_spots = bool((spec_of(scene)["places"].get(dest) or {}).get("spots"))
        step_in = [dict(kind="stance", point=lambda h: np.r_[spot(), TABLE_Z], side=holder(item),
                        max_step=SPOT_STEP_M)] if own_spots else []  # fmt: skip

        def step_back(h):
            home = np.asarray(h.natural.home, float)
            ahead = h.frame.world_point(np.r_[home[:2] + 0.30 * np.array([math.cos(home[2]), math.sin(home[2])]), 0.0])
            side = h.last_released_side
            h.queue.insert(0, dict(kind="stance", point=lambda _h: ahead, side=lambda _h: side, max_step=SPOT_STEP_M))

        back = [dict(kind="call", fn=step_back)] if own_spots and getattr(human, "natural", None) is not None else []
        def lift_clear(h):
            if h.held_side(item) is None or leaning_over() is None:
                return
            z = over_basket()
            if z > float(scene.box(item)[0][2]) + 0.01:
                h.queue.insert(0, dict(kind="steps", name=f"into the {dest}: up, clear of what stands by the spot",
                                       steps=[to_point(lambda hh: carried_target(hh, scene, item, aimed(), z),
                                                       holder(item))]))  # fmt: skip

        def part_down():
            def z(h):
                over = leaning_over()
                return max(support_top(scene, dest, spot()) + RELEASE_GAP + SPOT_PART_DOWN_M,
                           -np.inf if over is None else over + 0.02)  # fmt: skip

            return dict(kind="steps", name=f"into the {dest}: partway down",
                        steps=[to_point(lambda h: carried_target(h, scene, item, aimed(), z(h)), holder(item))])  # fmt: skip

        staged = [down_in()]
        if own_spots:
            staged = [part_down(), straighten(scene, item), down_in(), straighten(scene, item)]
        lifted = [dict(kind="call", fn=lift_clear)] if own_spots else []
        clear = dict(room=lambda: base_room(scene, item, dest), aim=aim) if own_spots else {}
        again = [over_it, down_in]
        if own_spots:
            again = [over_it, lambda: straighten(scene, item), down_in, lambda: straighten(scene, item)]
        phases += [dict(kind="call", fn=precise), *step_in, over_it(), *lifted, straighten(scene, item), *staged,
                   aimed_into(scene, item, dest, *again, spot=spot if open_place or own_spots else None,
                              tol=PLATE_SPOT_TOL, **clear),
                   dict(kind="steps", name=f"into the {dest}: let go",
                        steps=[grip(holder(item), 1.0), up(lambda h: h.last_released_side, 0.10)]), *back]  # fmt: skip
    elif kind == "kitchen_tool":
        ends = {}

        def handle():
            if "grab" not in ends:
                ends.update(utensil_ends(scene, item))
            return ends["grab"]

        phases = [reach_step(scene, item, handle, toward_dest),
                  *pick_at(human, item, handle, f"take the {item} by its handle", toward_dest, top=True)]
        phases += [lift_steps(item)]
        xy = tool_spot(scene, dest, item)
        carry, over, down, _ = place_steps(scene, item, xy, lambda: tool_bottom(scene, dest, item, xy()), "onto the tray")

        def lay():
            turn = lay_along(scene, item, dest)

            def turned(h):
                if h.tries:
                    turn["back"](h, 0.5 if h.tries == 1 else 0.0)
                return to_point(lambda hh: pinch_world(hh, hh.holding(item)), holder(item))(h)

            return [turn["call"], dict(kind="steps", name=f"the {item} turned along the tray", steps=[turned])]

        def unturn(h):
            h.extra_rot[h.last_released_side] = None

        def settle(h):
            return carried_target(h, scene, item, xy(), tool_bottom(scene, dest, item, xy()) + RELEASE_GAP)

        phases += [spot_step(item, lambda: np.r_[xy(), TABLE_Z], holder(item)),
                   carry, over, lift_steps(item, 0.06, "up to turn it"), *lay(), *lay(),
                   dict(kind="call", fn=lambda h: (xy.refresh(), precise(h))), down,
                   dict(kind="steps", name="onto the tray: settle", steps=[to_point(settle, holder(item))]),
                   dict(kind="steps", name="onto the tray: let go", steps=[grip(holder(item), 1.0)]),
                   dict(kind="call", fn=unturn),
                   dict(kind="steps", name="onto the tray: hand up", steps=[up(lambda h: h.last_released_side, 0.06)])]
    elif kind == "bread" and dest == "bread_shelf":
        phases = pick(scene, human, item, f"take the {item}", side=toward_dest) + [lift_steps(item)]
        phases += bread_slot_steps(scene, item, dest)
    elif kind == "utensil" and (spec_of(scene)["places"].get(dest) or {}).get("pose") == "upright":
        phases = cutlery_steps(scene, human, item, dest, side=toward_dest)
    else:
        phases = pick(scene, human, item, f"take the {item}") + [lift_steps(item)]
        phases += place_steps(scene, item, place_point(scene, dest), lambda: scene.top(dest), f"into the {dest}")
    return phases, dict(item=item, dest=group, place=dest)


def _trace_cutlery(scene, item, cup, ends) -> None:
    if not os.environ.get("CLEANUP_TRACE"):
        return
    from cooke.kitchen.props import geom_points

    pts = geom_points(scene.model, scene.data, scene.geoms(item))
    low = pts[np.argmin(pts[:, 2])]
    print(f"TRACE cutlery {item}: lowest {np.round(low, 3)}, planned tip {np.round(local_point(scene, item, ends['tip']), 3)}"
          f", cup centre {np.round(scene.centre(cup), 3)} top {scene.top(cup):.3f}", flush=True)


def lay_flat_steps(scene, human, item: str, cup: str, side=None) -> list[dict]:
    """A utensil that does not lie flat (dropped into the cup it leans on the rim past the cup's upright_deg, or it fell
    against the cup outside) is taken by the end that sticks up, lifted clear of the cup's rim, laid flat on the free
    worktop within his easy reach (set_down_spot) and then put away as a lying utensil is (cutlery_steps, planned
    afresh once it lies). Taken as it leaned and dropped again from the hang, the spoon leaned again, then fell
    outside the cup, then off the table (at 13 s, 25 s, 32 s of one run; the first drop of
    a rehearsal run at 288 s left it leaning so): utensil_ends reads a lying outline, and over the far
    cup the hang is what the stretched wrist allows."""
    from cooke.kitchen.props import geom_points

    def upper_end():
        pts = geom_points(scene.model, scene.data, scene.geoms(item))
        top = pts[np.argmax(pts[:, 2])]
        return np.r_[top[:2], top[2] - 0.002]

    def clear_of_rim(h):
        dz = max(CUTLERY_LIFT, scene.top(cup) + UTENSIL_OVER - float(scene.box(item)[0][2]))
        return up(holder(item), dz)(h)

    spot = {}

    def choose(h):
        spot["xy"], spot["z"] = set_down_spot(scene, item)
        if spot["z"] is None:
            spot["z"] = surface_below(scene, item, spot["xy"])

    def flat(h):
        lo, hi = scene.box(item)
        return bool(hi[2] - lo[2] <= UTENSIL_FLAT_H)

    def then_put_away(h):
        if not flat(h):
            raise SkillError(f"the {item} does not lie flat where it was laid down")
        h.queue[0:0] = cutlery_steps(scene, human, item, cup, side)

    phases = pick_at(human, item, upper_end, f"take the {item} by its end", side, top=True)
    phases += [dict(kind="steps", name="lift it clear of the cup", steps=[clear_of_rim]), dict(kind="call", fn=precise),
               dict(kind="call", fn=choose)]  # fmt: skip
    phases += place_steps(
        scene, item, lambda: spot["xy"], lambda: spot["z"], f"lay the {item} down", over_m=RELEASE_GAP
    )
    phases += [dict(kind="hold", name="let it lie", until=flat, timeout=1.5),
               dict(kind="hold", name="let it lie", until=lambda h: False, timeout=0.3)]  # fmt: skip
    return phases + [dict(kind="call", fn=then_put_away)]


def cutlery_steps(scene, human, item: str, cup: str, side=None) -> list[dict]:
    """A fork, spoon or spreader into the utensil cup upright, head down and handle up, as cutlery goes into a caddy: pinched by the handle, lifted a little, turned head down while it is carried over the cup (one tilt
    about the horizontal across it, from its head's actual direction straight down: the forearm's turn when it lies
    across the reach, the wrist's when along it), its tip brought UTENSIL_OVER over the rim, clear of what is in the
    cup, and let drop in, head first. Turned where it lay, or before the carry, the far spoon was 4-6 cm out of reach;
    turned on the way, the hand ends near his shoulder, where the turned hand reaches (debug runs). Held, it
    passes through movable things (cleanup_common.passing_items); it is let go only where it touches nothing
    (``clear_release``). (Dropped in upright into the old holder in debug runs, it lay on the holder's wooden
    spoons, whose collision filled the cup: the cup is now an empty one.) One that does not lie flat is first laid
    flat within his reach (lay_flat_steps)."""
    lo, hi = scene.box(item)
    if np.isfinite(lo).all() and hi[2] - lo[2] > UTENSIL_FLAT_H:
        return lay_flat_steps(scene, human, item, cup, side)
    ends = {}

    def grab():
        if "grab" not in ends:
            ends.update(utensil_ends(scene, item))
        return ends["grab"]

    phases = pick_at(human, item, grab, f"take the {item} by its handle", side, top=True)
    spot = {}

    def cup_spot():
        if "xy" not in spot:
            from cooke.kitchen.props import geom_points

            c = scene.centre(cup)[:2]
            lo, hi = scene.box(cup)
            room = max(0.0, 0.5 * float(min((hi - lo)[:2])) - UTENSIL_CUP_WALL)
            others = []
            for name, o in spec_of(scene)["objects"].items():
                if o["class"] == "utensil" and name != item:
                    p = geom_points(scene.model, scene.data, scene.geoms(name))
                    low = p[np.argmin(p[:, 2])]
                    if np.linalg.norm(low[:2] - c) < room + 0.02 and low[2] < scene.top(cup):
                        others.append(low[:2])
            cands = [c] + [c + room * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 8,
                                                                                                    endpoint=False)]
            spot["xy"] = max(cands, key=lambda p: min((float(np.linalg.norm(p - o)) for o in others), default=1.0))
        return spot["xy"]

    def hang_pinch():
        return np.r_[cup_spot(), scene.top(cup) + UTENSIL_OVER + UTENSIL_TRANSIT + ends["length"] - UTENSIL_HANDLE_IN]

    def over(h):
        return carried_point_target(h, scene, item, ends["tip"], np.r_[cup_spot(), scene.top(cup) + UTENSIL_OVER])

    stepped = {}

    def cup_stance(h):
        """Where he stands to hang it over a cup beyond his reach (UTENSIL_REACH_M from the shoulder where his own steps
        take him, ``stepped["back"]``): natural_human.plan_stance's stance for the hang, the pelvis up to
        UTENSIL_CUP_STEP_M from home and UTENSIL_CUP_STEP_IN_M toward the worktop (else not in), facing the worktop;
        where he stands when that is there already; None for a cup within reach or a fixture in the way. (Turned 5 deg
        toward the cup, his step back met the worktop.)"""
        from cooke.human import natural_human as nh

        nat, side, limit = h.natural, h.holding(item), nh.MAX_STEP
        target, now, square = h.frame.point(hang_pinch()), nat.stance(), float(nat.home[2])
        own = nh.plan_stance(target, side, nat.home, now, nat.stance_ok, forward_room=0.0)
        own = now.copy() if own is None else own
        own[2] = square
        left = np.array([-math.sin(square), math.cos(square)])
        shoulder = own[:2] + (nh.SHOULDER_X if side == "l" else -nh.SHOULDER_X) * left
        if float(np.linalg.norm(target[:2] - shoulder)) <= UTENSIL_REACH_M:
            return None
        try:
            nh.MAX_STEP = UTENSIL_CUP_STEP_M
            for room in (min(nat.forward_room(), UTENSIL_CUP_STEP_IN_M), 0.0):
                far = nh.plan_stance(target, side, nat.home, now, None, forward_room=room)
                far = now.copy() if far is None else far
                far[2] = square
                if nat.stance_ok(far):
                    stepped["back"] = own
                    return far
        finally:
            nh.MAX_STEP = limit
        return None

    def moved(h, stance) -> bool:
        """Whether standing at ``stance`` (H) is a step from where he stands (natural_human's MIN_CHANGE, MIN_TURN)."""
        from cooke.human import natural_human as nh

        now = h.natural.stance()
        return bool(np.linalg.norm(stance[:2] - now[:2]) >= nh.MIN_CHANGE or abs(stance[2] - now[2]) >= nh.MIN_TURN)

    def turn(h):
        """The head-down turn on the way over the cup (one tilt, see above); toward a cup beyond his reach he steps
        toward it in the same move (the move's own stance goal, natural_human._move, with footsteps) and keeps that
        stance for the re-aims. A step that would meet a fixture on the way is left out: the turn as before."""
        from cooke.kitchen.props import geom_points

        here = pinch_world(h, h.holding(item))
        pts = geom_points(scene.model, scene.data, scene.geoms(item))
        far = pts[np.argmax(np.linalg.norm(pts - here, axis=1))]
        head = (far - here) / max(float(np.linalg.norm(far - here)), 1e-9)
        axis = np.cross(head, [0.0, 0.0, -1.0])
        angle = math.degrees(math.acos(float(np.clip(-head[2], -1.0, 1.0))))

        def plain():
            return dict(kind="steps", name="turn it head down on its way over the cup",
                        steps=tilt_steps(item, axis, angle, where=lambda hh: hang_pinch()))  # fmt: skip

        goal = cup_stance(h) if h.natural is not None else None
        if goal is None:
            h.queue.insert(0, plain())
            return
        stepped["from"] = True

        def kept(hh):
            if "from" in stepped:
                hh.hold_stance = True

        if not moved(h, goal):
            h.queue[0:0] = [plain(), dict(kind="call", fn=kept)]
            return
        tilt = tilt_steps(item, axis, angle, where=lambda hh: hang_pinch())

        def stepping(hh, first=tilt[0]):
            hh.stance_goal = goal.copy()
            return first(hh)

        def without(hh):
            hh.stance_goal = None
            stepped.pop("from", None)
            hh.queue.insert(0, plain())

        h.queue[0:0] = [dict(kind="steps", name=f"a step toward the {cup}, turning it head down on the way",
                             steps=[stepping, *tilt[1:]], optional=True, on_skip=without),
                        dict(kind="call", fn=kept)]  # fmt: skip

    def hold_turn(h):
        """After a step toward a cup beyond his reach: the re-aims keep the turn the hand has over the cup instead of
        reaching each time for the full head-down turn, which the stretched wrist cannot make there (posture caps):
        reached for, the trunk bent to its 26 deg cap and the hang swung 55 -> 25 -> 44 deg from one move to the next,
        the tip with it (7.7, 7.8, 5.3 cm off: refused). Kept from the turn itself, 49-53 deg,
        the tip came in (7.2, 4.0, 1.7 cm) but the spoon let go so slanted fell across the rim: the move
        over the cup still reaches for the full turn (25-30 deg there; then one re-aim, 2.9 cm, and in at 34 deg).
        (The turn and that move with ordinary position weight instead of precise: refused, 5.3 cm short.)"""
        side = h.holding(item)
        if "from" in stepped and side is not None:
            h.wrist_rotation[side] = h.frame.rotation(h._hand_pose(side)[1])

    def step_back(h):
        """After a step toward the cup: back to where his own steps reach that cup from (cup_stance's ``own``, at most
        MAX_STEP from home, where he stood after a drop there before), the empty hand coming in to the height it is held
        ready at in front of his shoulder (CleanupSkills.start's ready point), in one move (the move's own stance goal,
        as the step in): stood that far out his own steps stay off (natural_human.near_home) for the next things to put
        away, and the spatula was out of reach. (Stepped back with the arm held as it was over the
        cup, the bent trunk stopped the step at a quarter.) Left out when a fixture is in the way."""
        if not stepped.pop("from", None):
            return
        back = stepped.pop("back")
        side = h.last_released_side
        fwd = np.array([math.cos(back[2]), math.sin(back[2])])
        out = np.array([-fwd[1], fwd[0]]) * (1.0 if side == "l" else -1.0)
        hand = h.frame.world_point(np.r_[back[:2] + 0.30 * fwd + 0.16 * out, 0.0])
        hand[2] = scene.top(scene.plate) + 0.15

        def step(hh):
            hh.stance_goal = back.copy() if moved(hh, back) else None
            return to_point(lambda _h: hand, lambda _h: side)(hh)

        home = np.asarray(h.natural.home, float)
        ahead = h.frame.world_point(np.r_[home[:2] + 0.30 * np.array([math.cos(home[2]), math.sin(home[2])]), 0.0])

        def plain_step(hh):
            hh.stance_goal = None
            hh.queue.insert(0, dict(kind="stance", point=lambda _h: ahead, side=lambda _h: side,
                                    max_step=UTENSIL_CUP_STEP_M))  # fmt: skip

        h.queue.insert(0, dict(kind="steps", name=f"back from the {cup}", steps=[step], optional=True,
                               on_skip=plain_step))  # fmt: skip

    def reaim(h):
        """Over the spot again when the tip hangs more than UTENSIL_REAIM_M off it: the turned hand's soft IK may stop
        3.5 cm short of a move it counts as arrived (in one run: the cup 0.75 m ahead and 0.60 m aside, the tip
        4.7 cm off its middle, over the near wall; the spoon fell outside)."""
        off = float(np.linalg.norm(local_point(scene, item, ends["tip"])[:2] - cup_spot()))
        if off > UTENSIL_REAIM_M:
            hold_turn(h)
            h.queue.insert(0, dict(kind="steps", name=f"over the {cup} again ({100 * off:.1f} cm off)",
                                   steps=[to_point(over, holder(item))]))  # fmt: skip

    def aimed(h):
        """After the re-aims: a tip still UTENSIL_MISS_M or more off its spot is over the rim; the skill stops with
        the utensil in hand (the runner's recovery lays it down within his reach) rather than dropping it there."""
        off = float(np.linalg.norm(local_point(scene, item, ends["tip"])[:2] - cup_spot()))
        if h.held_side(item) is not None and off > UTENSIL_MISS_M:
            raise SkillError(f"the {item}'s tip hangs {100 * off:.1f} cm off its spot in the {cup}: not dropped there")

    def clear_release(h):
        """Let go only where the utensil touches nothing: moved away from what it overlaps (a handle already in the
        cup, the rim), once per call. (Let go overlapping a fork's handle, a spreader threw it off the table.)"""
        side = h.holding(item)
        mine = scene.geoms(item)
        others = [g for n_ in scene.items if n_ != item for g in scene.geoms(n_)] + list(scene.geoms(cup))
        worst, away = CUTLERY_CLEAR, None
        for g1 in mine:
            for g2 in others:
                fromto = np.zeros(6)
                dist = mujoco.mj_geomDistance(scene.model, scene.data, int(g1), int(g2), 0.02, fromto)
                if dist < worst:
                    worst, away = dist, fromto[:3] - fromto[3:]
        if away is None:
            return
        away[2] = 0.0
        n = float(np.linalg.norm(away))
        away = away / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])
        target = pinch_world(h, side) + away * (CUTLERY_CLEAR + 0.002 - worst)
        h.queue.insert(0, dict(kind="steps", name="clear of what is in the cup",
                               steps=[to_point(lambda hh, t=target: t, holder(item))]))  # fmt: skip

    phases += [
        dict(kind="steps", name="lift it", steps=[up(holder(item), CUTLERY_LIFT)]),
        dict(kind="call", fn=precise),
        dict(kind="call", fn=turn),
        dict(kind="steps", name=f"over the {cup}", steps=[to_point(over, holder(item))]),
        dict(kind="call", fn=reaim),
        dict(kind="call", fn=reaim),
        dict(kind="call", fn=aimed),
        dict(kind="call", fn=clear_release),
        dict(kind="call", fn=clear_release),
        dict(kind="call", fn=lambda h: _trace_cutlery(scene, item, cup, ends)),
        dict(kind="steps", name=f"into the {cup}: let go",
             steps=[grip(holder(item), 1.0), up(lambda h: h.last_released_side, 0.10)]),
        dict(kind="call", fn=step_back),
    ]  # fmt: skip
    return phases


def lying_spot(scene, item: str, dest: str):
    """Where a bottle goes lying into the basket: the free half (along y) nearest to him, its centre over it."""
    chosen = {}

    def spot():
        if "xy" not in chosen:
            c = scene.centre(dest)[:2]
            cands = [c + np.array([0.0, dy]) for dy in (-0.03, 0.03)]
            others = [scene.centre(n)[:2] for n in scene.items if n != item and scene.inside_xy(n, dest)]
            near = base_point(scene, 0.0, 0.0)[:2]
            free = [p for p in cands if min((np.linalg.norm(p - o) for o in others), default=1.0) >= 0.04] or cands
            chosen["xy"] = min(free, key=lambda p: float(np.linalg.norm(p - near)))
        return chosen["xy"]

    return spot


def bread_slot_steps(scene, item: str, rack: str) -> list[dict]:
    """Stand the slice on edge (its face toward y, as the rack's slots hold slices), line it up over a free slot (twice:
    the second move corrects the first from the measured slice), lower it onto the slot's base rails and let go.
    (r2: lowered to the rack's bottom, below the rails, it sprang back and lay across the dividers' tops.)"""

    def slot_y():
        c = scene.centre(rack)
        taken = [scene.centre(n)[1] for n in scene.items if n != item and scene.inside_xy(n, rack)]
        slots = [c[1] + o for o in (-0.0375, -0.0125, 0.0125, 0.0375)]
        return max(slots, key=lambda y: min((abs(y - t) for t in taken), default=1.0))

    chosen = {}

    def xy():
        if "y" not in chosen:
            chosen["y"] = slot_y()
        return np.r_[scene.centre(rack)[0], chosen["y"]]

    def turn(h):
        b = scene.body(item)
        normal = scene.data.xmat[b].reshape(3, 3)[:, 2]
        if abs(normal[2]) < 0.5:
            return
        sign = 1.0 if h.holding(item) == "r" else -1.0
        h.queue.insert(0, dict(kind="steps", name="stand the slice on edge",
                               steps=tilt_steps(item, [sign, 0.0, 0.0], 90.0)))  # fmt: skip

    over = to_point(lambda h: carried_target(h, scene, item, xy(), scene.top(rack) + 0.02), holder(item))
    down = to_point(lambda h: carried_target(h, scene, item, xy(), slot_floor(scene, rack, xy()[1]) + 0.004),
                    holder(item))  # fmt: skip
    return [
        dict(kind="call", fn=precise),
        dict(kind="steps", name="up for the turn", steps=[up(holder(item), 0.06)]),
        dict(kind="call", fn=turn),
        carry_steps(scene, item, xy, "over the slot"),
        dict(kind="steps", name="over the slot", steps=[over, over]),
        dict(kind="steps", name="into the slot", steps=[down]),
        dict(kind="steps", name="let go", steps=[grip(holder(item), 1.0), up(lambda h: h.last_released_side, 0.10)]),
    ]


def untilt_steps(item: str, axis_world, total_deg: float) -> list:
    """tilt_steps back: the hand holding ``item`` turned back from ``total_deg`` about the world axis to its grip, in
    the same increments, rising 1 cm. (untilt's one step back from the bowl tipped 100 deg on its side asked the arm
    for the whole turn at once and ended 30-36 cm off.) The tilt's held wrist (tilt_steps sets it
    absolute) is let go first: kept, it overrode these turns, and every dish tipped out went back down on its edge,
    89-97 deg off level (in a replay and a perturbation run, against the lying mustard)."""
    state = {}
    steps = []
    for k in range(sk.TILT_STEPS - 1, -1, -1):

        def step(h, k=k):
            side = h.holding(item)
            if "axis" not in state:
                axis = axis_world(h) if callable(axis_world) else axis_world
                state["axis"] = h.frame.rotation(np.eye(3)) @ np.asarray(axis, float)
                state["from"] = h.frame.world_point(h.body.pinch(side))
            h.wrist_rotation[side] = None
            h.extra_rot[side] = rotation_about(state["axis"], math.radians(total_deg) * k / sk.TILT_STEPS) if k else None
            up_m = 0.01 * (sk.TILT_STEPS - k) / sk.TILT_STEPS
            p = h.frame.point(state["from"] + np.array([0.0, 0.0, up_m]))
            return {side: dict(x=float(p[0]), y=float(p[1]), z=float(p[2]))}

        steps.append(step)
    return steps


def dish_spot(scene, dest: str, dish: str):
    """Where the dishes stack on a tray (chosen when first asked, kept for the skill): one stack, the plates at the
    bottom and the bowls on them, as dirty dishes are piled to carry to the sink, on the tray's far half from the
    person (the near half is 0.33 m or less from him, out of reach: solo r12/r16) as far out as the dish fits."""
    chosen = {}
    squared = squares_dishes(scene, dest)

    def xy():
        if "xy" not in chosen:
            lo, hi = scene.box(dest)
            c = (lo[:2] + hi[:2]) / 2
            base = tray_owner_base(scene)[:2]
            far = (c - base) / max(float(np.linalg.norm(c - base)), 1e-9)
            plates = [n for n, o in spec_of(scene)["objects"].items() if o["class"] == "plate"]
            if squared:
                radius = max(own_half(scene, n) for n in [dish, *plates])
            else:
                radius = max(0.5 * float(max((scene.box(n)[1] - scene.box(n)[0])[:2])) for n in [dish, *plates])
            half = (hi[:2] - lo[:2]) / 2
            reach = float(np.min(half / np.maximum(np.abs(far), 1e-9)))
            room = np.maximum(0.0, half - radius - DISH_WALL)
            chosen["xy"] = c + np.clip(far * max(0.0, reach - radius - DISH_EDGE), -room, room)
        return chosen["xy"]

    return xy


def square_turn(scene, item: str, dest: str) -> dict:
    """lay_along's turn for a held square dish: ``call`` turns the hand about the vertical so its sides lie along the
    tray's (the nearer way round: at most 45 deg); ``back(h, frac)`` cuts that turn to ``frac``."""
    kept = {}

    def yaw(name):
        R = scene.data.xmat[_inner_body(scene, name)].reshape(3, 3)
        return math.atan2(R[1, 0], R[0, 0])

    def turn(h):
        side = h.holding(item)
        kept["before"] = None if h.extra_rot[side] is None else h.extra_rot[side].copy()
        kept["d"] = 0.0
        d = (yaw(dest) - yaw(item) + math.pi / 4) % (math.pi / 2) - math.pi / 4
        if abs(d) < math.radians(3.0):
            return
        kept["d"] = d
        z = h.frame.rotation(np.eye(3)) @ np.array([0.0, 0.0, 1.0])
        h.extra_rot[side] = rotation_about(z, d) @ (np.eye(3) if kept["before"] is None else kept["before"])

    def back(h, frac: float):
        if not kept.get("d"):
            return
        side = h.holding(item)
        z = h.frame.rotation(np.eye(3)) @ np.array([0.0, 0.0, 1.0])
        h.extra_rot[side] = rotation_about(z, kept["d"] * frac) @ (np.eye(3) if kept["before"] is None
                                                                    else kept["before"])  # fmt: skip

    return dict(call=dict(kind="call", fn=turn), back=back)


def tool_spot(scene, dest: str, item: str):
    """Where a kitchen tool lies on a tray (chosen when first asked; ``xy.refresh()`` forgets it): along the tray's
    near edge, TRAY_RIM in from it, or beside the kitchen tools laid before (TOOL_GAP), toward the tray's middle; the
    dishes stack on its far half (dish_spot). Its depth is its outline's across the edge as it is held now (asked again
    after the turn: placed for a turn the arm did not make, the turner at 116 deg reached onto the plates and slid off
    them)."""
    chosen = {}

    def xy():
        if "xy" not in chosen:
            from cooke.kitchen.props import geom_points

            c, near, along, half = tray_frame(scene, dest)
            tlo, thi = scene.box(dest)
            mine = geom_points(scene.model, scene.data, scene.geoms(item))[:, :2]
            width = float(np.ptp(mine @ near))
            front = half - TRAY_RIM
            for other in (n for n, o in spec_of(scene)["objects"].items() if o["class"] == "kitchen_tool"):
                if other == item or not scene.in_play(other):
                    continue
                lo, hi = scene.box(other)
                oc = (lo[:2] + hi[:2]) / 2
                if float((oc - c) @ near) <= 0.0:
                    continue
                if np.all(oc > tlo[:2]) and np.all(oc < thi[:2]) and float(lo[2]) < float(thi[2]) + 0.03:
                    s = (geom_points(scene.model, scene.data, scene.geoms(other))[:, :2] - c) @ near
                    front = min(front, float(s.min()) - TOOL_GAP)
            chosen["xy"] = c + near * (front - width / 2)
        return chosen["xy"]

    xy.refresh = lambda: chosen.pop("xy", None)
    return xy


def lay_along(scene, item: str, dest: str) -> dict:
    """``call``: a call that turns the hand about the vertical so the held tool's long axis lies along the tray's near
    edge (the nearer way round, at most HOME_YAW_MAX_DEG at a time); ``back(h, frac)``: that turn cut to ``frac`` of
    itself (the hand's turn before it, plus ``frac`` of this one)."""
    kept = {}

    def turn(h):
        side = h.holding(item)
        kept["before"] = None if h.extra_rot[side] is None else h.extra_rot[side].copy()
        kept["d"] = 0.0
        _, _, along, _ = tray_frame(scene, dest)
        u, _ = long_axis(scene, item)
        a, a0 = math.atan2(u[1], u[0]), math.atan2(along[1], along[0])
        d = (a0 - a + math.pi / 2) % math.pi - math.pi / 2
        d = float(np.clip(d, -math.radians(HOME_YAW_MAX_DEG), math.radians(HOME_YAW_MAX_DEG)))
        if abs(d) < math.radians(3.0):
            return
        kept["d"] = d
        z = h.frame.rotation(np.eye(3)) @ np.array([0.0, 0.0, 1.0])
        h.extra_rot[side] = rotation_about(z, d) @ (np.eye(3) if kept["before"] is None else kept["before"])

    def back(h, frac: float):
        if "d" not in kept or not kept["d"]:
            return
        side = h.holding(item)
        z = h.frame.rotation(np.eye(3)) @ np.array([0.0, 0.0, 1.0])
        h.extra_rot[side] = rotation_about(z, kept["d"] * frac) @ (np.eye(3) if kept["before"] is None
                                                                    else kept["before"])  # fmt: skip

    return dict(call=dict(kind="call", fn=turn), back=back)


def onto_stack(scene, bowl: str, dest: str) -> list[dict]:
    """A bowl onto the dishes' stack on the tray: on its floor or the plates, or nested 1.2 cm into the top bowl,
    over that bowl's middle (held, a bowl passes through the dishes: let go over the stack's spot, 1-2 cm off the
    bowl below, it came to rest on that bowl's rim and rocked, and was stacked three times)."""
    spot = dish_spot(scene, dest, bowl)

    def xy():
        floor = support_top(scene, dest, spot())
        bowls = [n for n, o in spec_of(scene)["objects"].items()
                 if o["class"] == "bowl" and n != bowl and scene.in_play(n)
                 and float(np.linalg.norm(scene.centre(n)[:2] - spot()[:2])) < 0.05
                 and float(scene.box(n)[0][2]) < floor + 0.08]  # fmt: skip
        if not bowls:
            return spot()
        return scene.centre(max(bowls, key=lambda n: float(scene.box(n)[1][2])))[:2]

    def bottom():
        top = stack_top_at(scene, dest, xy(), 0.05, exclude={bowl})
        floor = support_top(scene, dest, xy())
        return top - 0.012 if top > floor + 0.005 else top

    return place_steps(scene, bowl, xy, bottom, "onto the stack")


def wait_for_top(scene, item: str) -> None:
    """SkillError while another dish lies on the ``item`` where it was left (the side plates come stacked): the one on
    top goes first, as a person unstacks them. (In one run Qwen chose the bottom plate first. Taken from under the
    other, it was lifted through it, as a held plate passes through, and the way to the tray was 7-13 cm out of reach,
    the recovery's 4.5 cm: the episode ended at 4.6 s, and the same with no robot.)"""
    where = (scene.engine.state or {}).get("where") or {}
    for name in dishes_on(scene, item):
        if not is_put_away(scene, name, where):
            raise SkillError(f"the {name} lies on the {item}: it goes first")


def wait_for_plates(scene, bowl: str, dest: str) -> None:
    """SkillError while a plate still to be stacked belongs on ``dest`` (its group's place nearest it): the plates go
    first and the bowls on them, one stack (dish_spot). (In one run Qwen stacked a bowl before the second plate,
    which was then laid on the bowl; the bowl's place was lost under it, and with the plate on it the bowl could not be
    stacked again: wait_for_top.)"""
    from . import rules as cr

    spec, where = spec_of(scene), (scene.engine.state or {}).get("where") or {}
    for name, o in spec["objects"].items():
        if o["class"] != "plate" or is_put_away(scene, name, where) or not scene.in_play(name):
            continue
        c = scene.centre(name)[:2]
        if min(cr.members(spec, o["dest"]), key=lambda p: float(np.linalg.norm(scene.centre(p)[:2] - c))) == dest:
            raise SkillError(f"the {name} goes first: the bowls stack on the plates")


def plan_stack(scene, human, item: str):
    group = dest_of(scene, item)
    dest = place_for(scene, group)
    wait_for_top(scene, item)
    if cls_of(scene, item) == "bowl":
        wait_for_plates(scene, item, dest)
    wait_for_way(scene, human, item, dest)
    tops = dishes_on(scene, item)
    phases = []
    for top in tops:

        def allow(h, t=top):
            h.allowed = set(h.allowed or ()) | {t}

        phases += [dict(kind="call", fn=allow)] + dish_steps(scene, human, top, dest, f"the {top} off the {item} first")
    phases += dish_steps(scene, human, item, dest, f"take the {item}")
    info = dict(item=item, dest=group, place=dest)
    return phases, dict(info, tools=tops) if tops else info


def dish_steps(scene, human, item: str, dest: str, name: str) -> list[dict]:
    """A plate or a bowl taken and put onto the dishes' stack on ``dest`` (plan_stack), begun from his home stance:
    begun where he stood after the task before, 0.19-0.36 m aside of home (the board's end, the bin), the tray 0.55 m
    on his other side was out of reach on the way over or down, the body 5-34 cm short (v12 release: the pickle plate
    in Opus seed 404, Argon seed 401 twice, perturbrel seed 507 three times, all aside away from the tray), while
    every stack begun at home went on. Before the pick, not after the lift: stepped home with the plate in hand, the left hand did not reach
    the tray from there either (v12 perturbdish: 66 such failures in 70 seeds, the solo 238.57 -> 250.07 s)."""

    def step_home(h):
        natural = getattr(h, "natural", None)
        if natural is None:
            return
        home = np.asarray(natural.home, float)
        left = np.array([-math.sin(home[2]), math.cos(home[2])])
        aside = float((np.asarray(natural.stance(), float)[:2] - home[:2]) @ left)
        toward = float((np.asarray(h.frame.point(scene.centre(dest)), float)[:2] - home[:2]) @ left)
        if abs(aside) <= DISH_HOME_M or aside * toward >= 0:
            return
        ahead = h.frame.world_point(np.r_[home[:2] + 0.30 * np.array([math.cos(home[2]), math.sin(home[2])]), 0.0])
        h.queue.insert(0, dict(kind="stance", point=lambda _h: ahead, side=lambda _h: "r", max_step=SPOT_STEP_M))

    phases = [dict(kind="call", fn=step_home)] + pick(scene, human, item, name) + [lift_steps(item)]
    if cls_of(scene, item) == "bowl":
        return phases + onto_stack(scene, item, dest)
    xy = dish_spot(scene, dest, item)
    bottom = lambda: stack_top_at(scene, dest, xy(), 0.07, exclude={item})  # noqa: E731
    carry, over, down, let_go = place_steps(scene, item, xy, bottom, "onto the tray")
    if not squares_dishes(scene, dest):
        return phases + [carry, over, down, let_go]

    def square():
        turn = square_turn(scene, item, dest)

        def turned(h):
            if h.tries:
                turn["back"](h, 0.5 if h.tries == 1 else 0.0)
            return to_point(lambda hh: pinch_world(hh, hh.holding(item)), holder(item))(h)

        return [turn["call"], dict(kind="steps", name=f"the {item} turned square with the tray", steps=[turned])]

    def unturn(h):
        h.extra_rot[h.last_released_side] = None

    return phases + [carry, over, *square(), *square(), dict(kind="call", fn=precise), down, let_go,
                     dict(kind="call", fn=unturn)]  # fmt: skip


def plan_pick_up(scene, human, piece: str):
    """A leftover that missed the bin (on the table or the board, or in another place: cleanup.rules.astray): picked
    up and dropped into the bin."""
    spec = spec_of(scene)
    st = scene.engine.state or {}
    in_dish = {p for pieces in (st.get("bowl_contents") or {}).values() for p in pieces}
    if piece in in_dish:
        raise SkillError(f"{piece} is still in its bowl: tip the bowl out instead")
    if not cr.astray(spec, piece, (st.get("where") or {}).get(piece)):
        raise SkillError(f"{piece} is not lying on the table")
    group = spec["objects"][piece]["dest"]
    dest = place_for(scene, group)
    phases = pick(scene, human, piece, f"take the {piece}", side=side_toward(scene, lambda: scene.centre(dest)))
    phases += [lift_steps(piece)] + place_steps(
        scene, piece, place_point(scene, dest), lambda: scene.top(dest), f"into the {dest}"
    )
    return phases, dict(item=piece, dest=group, place=dest)
