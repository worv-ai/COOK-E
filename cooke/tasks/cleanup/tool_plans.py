from __future__ import annotations

import math
import mujoco
import numpy as np
from . import rules as cr
from cooke.human import human_skills as sk
from cooke.human.human_skills import SkillError, grip, holder, rotation_about, tilt_steps, to_point, untilt, up

from cooke.tasks.cleanup import motion_settings
from cooke.tasks.cleanup.motion_settings import (
    ALIGN_HANDS, ALIGN_IN, ALIGN_STEPS, BIN_RIM_IN, BLOCK_CLEAR, BLOCK_END_MARGIN, BLOCK_IN,
    BRISTLES_DOWN_DEG, DISH_RIGHT_OK_DEG, DISH_RIGHT_TRIES, DRAW_GROUP_MARGIN, DRAW_LIMIT_FROM_MOUTH,
    DRAW_OVERSHOOT_M, DRAW_TURN_DEG, DUMP_OVER, DUMP_TIP_DEG, HOME_YAW_MAX_DEG, KEEP_HAND_ACROSS_M,
    LANE_Y, LIFT_BROOM, MIN_STROKE_M, ONE_STROKE_ROUNDS, OVER, PAN_AIM_TOL, PAN_AIM_TRIES, PAN_AWAY_M,
    PAN_CLEAR_X, PAN_DROP_BEYOND, PAN_DROP_UNDER, PAN_EDGE, PAN_EDGE_OVER, PAN_HOLD, PAN_OFF_ASIDE,
    PAN_OFF_LIFT, PAN_OFF_OUT, PAN_RIGHT_TRIES, PAN_SIDE_CLEAR, PAN_SIDE_GAP, PAN_TIP_DEG,
    PAN_TURNED_DEG, PAN_UPSET_DEG, PAN_UPSET_OK_DEG, PASS_GAP_M, PLACE_FRAME_FIX, PLOW_AHEAD_USED,
    PLOW_MARGIN_USED, PULL_BACK_FWD, PULL_BACK_LIFT_FIRST, PULL_BACK_UP, PULL_BACK_UP_BROOM,
    PULL_CLEAR, PULL_NEAR_X, PULL_OUT_OVERSHOOT_M, PUSH_DY, PUSH_FINE_M, PUSH_LINE_HALF, PUSH_SHORT_M,
    PUSH_STRIP_HALF, PUSH_YAW_DEG, REAL_COVER_IN_M, REAL_DRAW_CLEAR_M, REAL_FLAT_OFFSET,
    REAL_GATHER_END_M, REAL_LAND_BEHIND_M, REAL_MOUTH_MARGIN_M, REAL_PULL_OUT_IN_M, REAL_PUSHES,
    REAL_PUSH_CLEAR_M, REAL_PUSH_DY, REAL_PUSH_LAND_M, REAL_SEG_M, REAL_STONE_HALF_M,
    REAL_TOWEL_OVER_M, REAL_VIA_FAR_M, REAL_VIA_UP_M, REGRIP_LIFT, REGRIP_TRIES, REGRIP_TURN_MAX_DEG,
    RELEASE_GAP, SET_DOWN_AHEAD, SET_DOWN_AT_AHEAD, STAND_EASY_DEG, STRAY_TOP_M, STRIP_END_M,
    STRIP_MARGIN_M, STROKE_ROUNDS, STROKE_ROUNDS_SKIP, STUCK_M, SWEEP_FROM_HOME_M, SWEEP_REACH,
    TABLE_Z, TAKE_APPROACH_M, TAKE_CLEAR_M, TAKE_DRAW_M, TAKE_LATER_S, TAKE_LET_GO_S, TAKE_OFFER_S,
    TAKE_SET_DOWN_AHEAD, TAKE_SET_DOWN_R, TAKE_SET_DOWN_REACH, TAKE_STILL_MPS, TEST_HAND_NOISE_M,
    TOOL_GRABS, TOOL_REAIM_M, TOOL_REAIM_TRIES, TOWELS, TOWEL_LEVEL_DEG, WIPE_POINTS, WIPE_PRESS,
    _TEST_RNG,
)
from cooke.tasks.cleanup import support_geometry
from cooke.tasks.cleanup.support_geometry import (
    _inner_body, base_point, bin_point, broom_geo, carried_point_target, carried_target, carry_steps,
    grab_local, level_in_hand, local_point, pan_geo, pinch_world, place_point, side_toward, spec_of,
    stack_top_at, surface_below, surface_under, to_local,
)
from cooke.tasks.cleanup import placement_plans
from cooke.tasks.cleanup.placement_plans import (
    centre_top, lift_steps, pick, pick_at, precise, untilt_steps, wait_for_way,
)
from cooke.tasks.cleanup.grip_diagnostics import (
    carried_point, flat_tip_offset, home_closure, pin_pan, real_sweep_on, same_grip_tools,
    settle_grip_phase,
)

_STROKE_IDS = __import__("itertools").count(1)


def plan_dump(scene, human, bowl: str):
    contents = [n for n, o in spec_of(scene)["objects"].items() if o["class"] == "leftover" and o.get("bowl") == bowl]
    state = (scene.engine.state or {}).get("bowl_contents") or {}
    inside = state.get(bowl, contents)
    if not inside:
        raise SkillError(f"{bowl} has no leftovers to tip out")
    wait_for_way(scene, human, bowl, "dustbin")
    where = scene.centre(bowl)[:2].copy()

    def carry_contents(h):
        h.group[bowl] = [n for n in (scene.engine.state.get("bowl_contents") or {}).get(bowl, inside)]

    def drop_contents(h):
        mouth = np.r_[bin_point(scene), scene.top("dustbin") + 0.03]
        rng = np.random.default_rng(1)
        for k, piece in enumerate(list(h.group.get(bowl, []))):
            if piece in h.attached:
                super(sk.HumanMotionController, h)._detach(piece)
                adr, dof = h.free[piece]
                scene.data.qpos[adr : adr + 3] = mouth + np.r_[rng.uniform(-0.02, 0.02, 2), 0.02 * k]
                scene.data.qvel[dof : dof + 6] = 0.0
        h.group[bowl] = []

    def tip_axis(h):
        fwd = scene.data.xmat[scene.model.body("base").id].reshape(3, 3)[:, 0]
        fwd = np.r_[fwd[:2], 0.0] / max(float(np.linalg.norm(fwd[:2])), 1e-9)
        return list((-1.0 if h.holding(bowl) == "r" else 1.0) * fwd)

    bin_xy = place_point(scene, "dustbin")
    over_bin = lambda h: carried_target(h, scene, bowl, bin_xy(), scene.top("dustbin") + DUMP_OVER)  # noqa: E731
    to_bin = side_toward(scene, lambda: scene.centre("dustbin"))
    phases = (
        [dict(kind="call", fn=carry_contents)]
        + pick(scene, human, bowl, f"take the {bowl}", side=to_bin)
        + [
            lift_steps(bowl, 0.12, "lift it, the leftovers in it"),
            carry_steps(scene, bowl, bin_xy, "over the bin"),
            dict(kind="steps", name="over the bin", steps=[to_point(over_bin, holder(bowl))]),
            dict(kind="call", fn=drop_contents),
            dict(kind="steps", name="tip the leftovers in", steps=tilt_steps(bowl, tip_axis, DUMP_TIP_DEG)),
            dict(kind="hold", name="let them fall", until=lambda h: False, timeout=0.8),
            lift_steps(bowl, 0.06, "up, clear of the bin"),
            dict(kind="steps", name="right it", steps=untilt_steps(bowl, tip_axis, DUMP_TIP_DEG)),
            righted(scene, bowl),
        ]
        + placement_plans.place_steps(scene, bowl, lambda: where, lambda: surface_below(scene, bowl, where), "put it back down")
    )
    return phases, dict(item=bowl, dest="dustbin", contents=list(inside))


def righted(scene, item: str) -> dict:
    """A call: the held dish turned level again (about the horizontal axis that raises its low side, by what it still
    tilts) while it tilts more than DISH_RIGHT_OK_DEG, DISH_RIGHT_TRIES times at most; still tilted then, the skill
    stops with it in hand (the runner's recovery puts it down on the free worktop), as a person does not set a plate
    down on its edge. (In a perturbation run, 33-38 s: his arm against the robot's arm held over the board, the
    small plate stayed tipped 93 deg and was set down on its edge against the lying mustard, which it pushed onto the
    board; taken up again at 89 s, it flung the mustard off the table. Replayed with "right it" turning, 27 deg.)"""

    def check(h, k=0):
        if h.held_side(item) is None:
            return
        angle = sk.tilt_deg(scene, item)
        if angle <= DISH_RIGHT_OK_DEG:
            return
        if k >= DISH_RIGHT_TRIES:
            raise SkillError(f"the {item} still tilts {angle:.0f} deg: not set down on its edge")
        up = scene.data.xmat[scene.body(item)].reshape(3, 3)[:, 2]
        rot = np.cross(up, [0.0, 0.0, 1.0])
        rot = rot / max(float(np.linalg.norm(rot)), 1e-9)
        h.queue.insert(0, dict(kind="call", fn=lambda hh, k=k + 1: check(hh, k)))
        h.queue.insert(0, dict(kind="steps", name=f"right the {item} again ({angle:.0f} deg)",
                               steps=tilt_steps(item, rot, angle)))  # fmt: skip

    return dict(kind="call", fn=check)


def pan_edge(scene, pan: str) -> tuple:
    """The middle of the dustpan's open edge on its floor (its frame): PAN_EDGE for RoboDojo's."""
    return tuple(pan_geo(scene, pan).get("edge") or PAN_EDGE)


def tool_grab(scene, tool: str):
    """A tool's grab point (TOOL_GRABS, in its own frame): the towel's is the middle of whichever face is up (lying
    upside down, as it fell out of the robot's gripper in one run at 723 s, its own top face was on the
    worktop and the hand reached under it)."""
    if tool not in TOOL_GRABS:
        raise SkillError(f"no grab point for the {tool}")
    local = np.asarray(grab_local(scene, tool), float)

    def grab():
        from cooke.kitchen.effects.cleanup import _inner

        flip = tool in TOWELS and scene.data.xmat[_inner(scene.model, tool)].reshape(3, 3)[2, 2] < 0
        return local_point(scene, tool, local * [1.0, 1.0, -1.0] if flip else local)

    return grab


def yaw_back(scene, tool: str, kept: dict | None = None):
    """A call that turns the hand about the vertical so the held tool lies as it did at home (r2: the dustpan came
    back from the bin turned ~35 deg, its open edge no longer facing the crumbs). ``kept["d"]``: the turn it asked
    (radians, 0 when none); ``kept["undo"]``: the hand's turn before it (``undo_yaw``)."""

    def turn(h):
        side = h.holding(tool)
        R, R0 = scene.data.xmat[scene.body(tool)].reshape(3, 3), scene.engine.home_R[tool]
        k = int(np.argmin(np.abs(R0[2])))
        a0, a = (math.atan2(M[1, k], M[0, k]) for M in (R0, R))
        d = (a0 - a + math.pi) % (2 * math.pi) - math.pi
        d = float(np.clip(d, -math.radians(HOME_YAW_MAX_DEG), math.radians(HOME_YAW_MAX_DEG)))
        if kept is not None:
            kept["d"] = 0.0
            kept["undo"] = (side, h.extra_rot[side])
        if abs(d) < math.radians(5.0):
            return
        if kept is not None:
            kept["d"] = d
        z = h.frame.rotation(np.eye(3)) @ np.array([0.0, 0.0, 1.0])
        h.extra_rot[side] = rotation_about(z, d) @ (np.eye(3) if h.extra_rot[side] is None else h.extra_rot[side])

    return dict(kind="call", fn=turn)


def undo_yaw(kept: dict):
    """A phase's ``on_skip``: the hand's turn as it was before ``yaw_back(..., kept)``."""

    def undo(h):
        if "undo" in kept:
            side, rot = kept["undo"]
            h.extra_rot[side] = rot

    return undo


def home_steps(scene, tool: str, before_down=()) -> list[dict]:
    """Carried back, turned to its home heading again over home (the arm's carry turns the hand with it: the dustpan
    came back from the bin 28 deg off and the towel 28 deg), over home again if it hangs off it (reaim),
    and set down. A turn over home out of reach is left out (the tool is laid as it is held: in one run the
    broom taken where the robot had left it, 0.82 m ahead and turned 90 deg, swung the hand 6.4-6.8 cm out of reach and
    the return failed). ``before_down``: phases played over home before the re-aim (pan_check's levelling)."""
    home = lambda: scene.engine.home[tool][:2]  # noqa: E731
    carry, over, down, let_go = placement_plans.place_steps(scene, tool, home, lambda: TABLE_Z, f"the {tool} back")

    def reaim(h, k=0):
        """Over home again, still OVER above it, while the tool hangs more than TOOL_REAIM_M off it, so that it goes
        straight down: the way down from 6.4 cm off made up the distance as it went down (in one run at
        64.9 s: the turned hand had stopped 6.6 cm short of its last turn over home; the dustpan, taken off the spoon,
        came down 2.8 cm nearer him than home and 7.8 cm aside, its handle's end 3.5 cm past the worktop's near edge,
        pivoted 18 deg on the edge and, let go at 66.0 s, fell upside down at his feet; every sweep after it reached
        for it there, 34-40 cm out of reach). Aimed from where the hand is (measured_pinch), not where its IK put it:
        from the IK's pinch the 6.6 cm it had lagged was added to the move, the hand then kept up, and the pan went
        10 cm past home toward him, its handle's end 7.4 cm past the edge (a probe replay). Left out
        where the arm does not reach."""
        off = float(np.linalg.norm(scene.centre(tool)[:2] - np.asarray(home(), float)[:2]))
        if k >= TOOL_REAIM_TRIES or h.held_side(tool) is None or off <= TOOL_REAIM_M:
            return

        def over_home(hh):
            pinch = hh.measured_pinch(hh.holding(tool))
            lo, hi = scene.box(tool)
            xy = np.asarray(home(), float)[:2] + pinch[:2] - (lo[:2] + hi[:2]) / 2
            return np.r_[xy, TABLE_Z + OVER + pinch[2] - lo[2]]

        h.queue.insert(0, dict(kind="call", fn=lambda hh: reaim(hh, k + 1)))
        h.queue.insert(0, dict(kind="steps", name=f"the {tool} back: over it again ({100 * off:.1f} cm off)",
                               steps=[to_point(over_home, holder(tool))], optional=True))  # fmt: skip

    def turn():
        kept = {}

        def swung(h):
            p, c = pinch_world(h, h.holding(tool)), scene.centre(tool)
            z = h.frame.rotation(np.eye(3)) @ np.array([0.0, 0.0, 1.0])
            q = rotation_about(z, kept.get("d", 0.0)) @ (p - c)
            return np.r_[np.asarray(home(), float)[:2] + q[:2], p[2]]

        return [yaw_back(scene, tool, kept),
                dict(kind="steps", name=f"the {tool} back: turned as it lay", steps=[to_point(swung, holder(tool))],
                     optional=True, on_skip=undo_yaw(kept))]  # fmt: skip

    return [yaw_back(scene, tool), carry, over, *turn(), *turn(), *before_down, dict(kind="call", fn=reaim), down,
            let_go]  # fmt: skip


def bristles_off_deg(scene, broom: str) -> float:
    """How far the broom's bristles point from straight down (deg; its geometry's ``down``: RoboDojo's broom's are on its
    head's -y face, the scrub brush's under it)."""
    from cooke.kitchen.effects.cleanup import _inner

    R = scene.data.xmat[_inner(scene.model, broom)].reshape(3, 3)
    down = np.asarray(broom_geo(scene, broom)["down"], float)
    return math.degrees(math.acos(float(np.clip(-(R @ down)[2], -1.0, 1.0))))


def pan_off_home(scene, pan: str) -> tuple[float, float]:
    """(m, deg): how far his dustpan lies from its home and how far it is turned about the vertical from its heading
    there (its most horizontal axis at home, as yaw_back turns it)."""
    from cooke.kitchen.effects.cleanup import _inner

    off = float(np.linalg.norm(scene.centre(pan)[:2] - scene.engine.home[pan][:2]))
    R, R0 = scene.data.xmat[_inner(scene.model, pan)].reshape(3, 3), scene.engine.home_R[pan]
    k = int(np.argmin(np.abs(R0[2])))
    turned = (math.atan2(R[1, k], R[0, k]) - math.atan2(R0[1, k], R0[0, k]) + math.pi) % (2 * math.pi) - math.pi
    return off, math.degrees(turned)


def pan_upset_deg(scene, pan: str) -> float:
    """How far his dustpan's floor is turned from lying flat as at home (deg; 180: upside down)."""
    from cooke.kitchen.effects.cleanup import _inner

    R, R0 = scene.data.xmat[_inner(scene.model, pan)].reshape(3, 3), scene.engine.home_R[pan]
    up = R @ (R0.T @ np.array([0.0, 0.0, 1.0]))
    return math.degrees(math.acos(float(np.clip(up[2], -1.0, 1.0))))


def right_pan_steps(scene, human, pan: str, side) -> list[dict]:
    """His dustpan lying tipped or upside down taken by the middle of its top face, lifted, turned back over in the hand
    (a wrist turn about the axis that brings its floor up, at most REGRIP_TURN_MAX_DEG at once, the rest after) and
    set down at its home, as a person rights his dustpan before he sweeps into it. ``side``: the hand (a callable)."""
    from cooke.kitchen.effects.cleanup import _inner

    def axis(h):
        R, R0 = scene.data.xmat[_inner(scene.model, pan)].reshape(3, 3), scene.engine.home_R[pan]
        up = R @ (R0.T @ np.array([0.0, 0.0, 1.0]))
        a = np.cross(up, [0.0, 0.0, 1.0])
        if float(np.linalg.norm(a)) < 0.2:
            a = np.r_[scene.centre(pan)[:2] - scene.data.xpos[scene.model.body("base").id][:2], 0.0]
        return a / max(float(np.linalg.norm(a)), 1e-9)

    def high(h):
        p = pinch_world(h, h.holding(pan))
        return np.r_[p[:2], max(float(p[2]), TABLE_Z + REGRIP_LIFT)]

    def rest(h):
        left = pan_upset_deg(scene, pan)
        if left > PAN_UPSET_OK_DEG:
            h.queue.insert(0, dict(kind="steps", name="the dustpan turned on over",
                                   steps=tilt_steps(pan, axis, min(left, REGRIP_TURN_MAX_DEG))))  # fmt: skip

    def unturned(h):
        h.wrist_rotation = {"l": None, "r": None}
        h.extra_rot = {"l": None, "r": None}

    first = min(pan_upset_deg(scene, pan), REGRIP_TURN_MAX_DEG)
    home = lambda: scene.engine.home[pan][:2]  # noqa: E731
    return (pick_at(human, pan, centre_top(scene, pan), "take the dustpan, turned over", side=side, top=True)
            + [dict(kind="steps", name="the dustpan up, to turn it", steps=[to_point(high, holder(pan))]),
               dict(kind="steps", name="the dustpan turned back over", steps=tilt_steps(pan, axis, first)),
               dict(kind="call", fn=rest)]
            + placement_plans.place_steps(scene, pan, home, lambda: TABLE_Z, "the dustpan down, right side up")
            + [dict(kind="call", fn=unturned)])  # fmt: skip


def regrip_steps(scene, human, broom: str, side) -> list[dict]:
    """The held broom turned in the hand so its bristles point down (a wrist turn about the axis that brings them
    there, at most REGRIP_TURN_MAX_DEG), set down on the free worktop in front of him (else at its home) and taken
    again by its head, as a person turns a brush over before sweeping. ``side``: the hand (a callable of the human)
    that takes it again."""
    from cooke.kitchen.effects.cleanup import _inner

    turn = min(bristles_off_deg(scene, broom), REGRIP_TURN_MAX_DEG)
    spot = {}

    def axis(h):
        down = np.asarray(broom_geo(scene, broom)["down"], float)
        b = scene.data.xmat[_inner(scene.model, broom)].reshape(3, 3) @ down
        a = np.cross(b, [0.0, 0.0, -1.0])
        return a / max(float(np.linalg.norm(a)), 1e-9)

    def high(h):
        p = pinch_world(h, h.holding(broom))
        return np.r_[p[:2], max(float(p[2]), TABLE_Z + REGRIP_LIFT)]

    def down_xy():
        if "xy" not in spot:
            try:
                spot["xy"] = support_geometry.free_spot(scene, broom, scene.centre(broom)[:2], reach=TAKE_SET_DOWN_REACH,
                                       ahead=TAKE_SET_DOWN_AHEAD)[0]  # fmt: skip
            except SkillError:
                spot["xy"] = np.asarray(scene.engine.home[broom][:2], float)
        return spot["xy"]

    def unturned(h):
        h.wrist_rotation = {"l": None, "r": None}
        h.extra_rot = {"l": None, "r": None}

    return ([dict(kind="steps", name="the broom up, to turn it over", steps=[to_point(high, holder(broom))]),
             dict(kind="steps", name="the bristles turned down", steps=tilt_steps(broom, axis, turn))]
            + placement_plans.place_steps(scene, broom, down_xy, lambda: TABLE_Z, "the broom down, bristles first")
            + [dict(kind="call", fn=unturned)]
            + pick_at(human, broom, tool_grab(scene, broom), "take the broom again", side=side, top=True)
            + [lift_steps(broom, 0.06, "lift the broom")])  # fmt: skip


def kept_broom(scene, human) -> tuple[str, str] | None:
    """(his broom, the hand holding it) while the broom stays in his hand between sweeps (KEEP_BROOM), else None."""
    if not motion_settings.KEEP_BROOM or getattr(human, "body", None) is None:
        return None
    broom = support_geometry.kit_of(scene)["broom"]
    side = human.held_side(broom)
    return None if side is None else (broom, side)


def keep_hand(human, side: str, point) -> bool:
    """Whether the hand ``side`` that holds the broom sweeps around the world ``point`` too: on its side of his
    midline, in the band about it where natural_human.choose_side keeps the previous hand, or at most
    KEEP_HAND_ACROSS_M beyond that band."""
    from cooke.human.natural_human import MIDLINE

    if getattr(human, "natural", None) is None:
        return True
    lateral = human.natural.lateral(human.frame.point(np.asarray(point, float)))
    across = -lateral if side == "l" else lateral
    return across <= MIDLINE + KEEP_HAND_ACROSS_M


def uses_broom(scene, task: str) -> bool:
    """The jobs he goes on with while his broom is in his hand: a sweep, or putting the broom back or handing it over
    (any other job first puts it back: ``plan``)."""
    kind, _, variant = task.partition("_")
    return kind in ("Sweep", "PickCrumb") or (kind in ("ReturnTool", "PassTool") and variant == support_geometry.kit_of(scene)["broom"])


def tool_needed(scene, tool: str) -> str | None:
    """None when he could use ``tool`` right away, else why not: his broom or dustpan with a crumb zone ready to sweep
    (the dustpan also with crumbs in it to empty), his towel with a stain ready to wipe; the robot side's tools are not
    his to use. (In one run, asked for the broom while every zone still had things on it, he took it from the
    robot, put it back home, and asked again: eight hand-overs in 260 s.)"""
    spec, kit = spec_of(scene), support_geometry.kit_of(scene)
    facts = cr.observed_facts(scene.engine.state or {}, spec)
    if tool in (kit["broom"], kit["pan"]):
        if any(sweepable(scene, zone, facts) for zone in spec["crumbs"]["zones"]):
            return None
        if tool == kit["pan"] and ("loaded", tool) in facts and cr.pans_emptied(spec):
            return None
        return "no crumbs are ready to sweep: things still lie on them, or they are swept"
    if tool == kit["towel"]:
        for stain, cfg in spec["stains"].items():
            zone = cfg.get("zone")
            if (("clean", stain) not in facts and ("spot_clear", stain) in facts
                    and (not zone or ("swept", zone) in facts)):  # fmt: skip
                return None
        return "no stain is ready to wipe"
    return "it is the robot side's"


def sweepable(scene, zone: str, facts=None) -> bool:
    """Whether ``zone`` could be swept now: not swept yet, it and its lane (``via``, the actor's own:
    cleanup.rules.zone_lane) clear of what blocks them (the Sweep template's preconditions, on the facts last
    observed)."""
    spec = spec_of(scene)
    facts = cr.observed_facts(scene.engine.state or {}, spec) if facts is None else facts
    lane = cr.zone_lane(spec, zone, getattr(scene, "pair_role", None))
    return ("swept", zone) not in facts and ("cleared", zone) in facts and (not lane or ("cleared", lane) in facts)


def canon(kit, p, vector: bool = False) -> np.ndarray:
    """A world point (or direction) in the person's frame of the table: itself for the person; for the partner across
    the table, turned half round about the worktop's middle (y 0), so the sweep written from the person's side
    holds for him too, into his own dustpan. Its own inverse."""
    q = np.asarray(p, float).copy()
    if kit["flip"]:
        q[0] = -q[0] if vector else 2.0 * kit["mid_x"] - q[0]
        q[1] = -q[1]
    return q


def pan_mouth(scene, pan: str = "dustpan") -> tuple[np.ndarray, float]:
    """(the middle of the dustpan's open edge, world; the height of its floor's top)."""
    geo = pan_geo(scene, pan)
    p = local_point(scene, pan, (geo["open_x"], 0.0, geo["floor_z"]))
    return p, float(p[2])


def under_pan(scene, pan: str, crumbs) -> list[str]:
    """Those of ``crumbs`` lying under the dustpan's scoop (inside its outline behind the open edge, under its floor,
    on the worktop): no stroke reaches them there."""
    x0, x1, y0, y1, z0, _ = pan_geo(scene, pan)["scoop"]
    out = []
    for c in crumbs:
        q = to_local(scene, pan, scene.centre(c))
        if x0 < q[0] <= x1 and y0 <= q[1] <= y1 and q[2] < z0:
            out.append(c)
    return out


def turn_broom(broom: str, deg: float):
    """A step that only sets the broom hand's turn about the vertical (toward the body's middle) for the next moves (it
    moves nothing itself); 0 unturns it."""

    def step(h):
        side = h.holding(broom)
        inward = 1.0 if side == "r" else -1.0
        if deg:
            z = h.frame.rotation(np.eye(3)) @ np.array([0.0, 0.0, 1.0])
            h.extra_rot[side] = rotation_about(z, math.radians(inward * deg))
        else:
            h.extra_rot[side] = None
        return None

    return step


def push_yaw(scene, broom: str) -> float:
    """deg the hand turns the broom for the push into the pan (its geometry's ``push_yaw``: RoboDojo's broom
    PUSH_YAW_DEG, so its row lies across the lane; the scrub brush, held by its bar across the lane, none)."""
    return float(broom_geo(scene, broom).get("push_yaw", PUSH_YAW_DEG))


def brush_out_steps(scene, kit, crumbs, tip_offset) -> list:
    """Strokes that brush ``crumbs`` out from under the dustpan's scoop (under_pan) while it is held up off them: each
    along its open direction from just behind the crumb (PLOW_AHEAD catches it) to PAN_OFF_OUT past the open edge, the
    bristle row across the stroke as for the push. Planned before the pan is lifted (its edge as it lies at home)."""
    from cooke.kitchen.effects.cleanup import PLOW_AHEAD, lead_of

    mouth, _ = pan_mouth(scene, kit["pan"])
    R = scene.data.xmat[_inner_body(scene, kit["pan"])].reshape(3, 3)
    out = -R[:2, 0] / max(float(np.linalg.norm(R[:2, 0])), 1e-9)

    def tip_at(xy, lift=0.0):
        point = np.r_[xy, TABLE_Z + 0.004 + lift]
        return to_point(lambda h: point - tip_offset(h), lambda h: h.holding(kit["broom"]))

    geo = broom_geo(scene, kit["broom"])
    row = scene.data.xmat[_inner_body(scene, kit["broom"])].reshape(3, 3)[:2, int(geo["row_axis"])]
    lead = lead_of(geo, row / max(float(np.linalg.norm(row)), 1e-9), out)
    steps = [turn_broom(kit["broom"], push_yaw(scene, kit["broom"]))]
    for c in crumbs:
        p = scene.centre(c)[:2]
        a = p - out * (lead + PLOW_AHEAD / 2)
        b = p + out * (float((mouth[:2] - p) @ out) + PAN_OFF_OUT)
        steps += [tip_at(a, LIFT_BROOM), tip_at(a), tip_at(b), tip_at(b, LIFT_BROOM)]
    return steps + [turn_broom(kit["broom"], 0.0)]


def lane_bin(scene, kit, mid_y: float, lip: float) -> tuple[float, float, float, float] | None:
    """(x0, x1, y0, y1): the footprint (in the person's frame of the table, ``canon``) of the nearest bin standing
    across the lane in front of the dustpan beyond its lip, else None."""
    spec = spec_of(scene)
    near = None
    ends = [(spec["places"].get(p) or {}).get("body", p) for p in cr.bins(spec)]
    ends += list(spec["crumbs"].get("lane_ends") or ())
    for body in ends:
        if body not in scene.items and body not in cr.bodied_places(spec) or not scene.in_play(body):
            continue
        lo, hi = scene.box(body)
        if not np.isfinite(lo).all():
            continue
        corners = np.array([canon(kit, np.r_[x, y, 0.0]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
        if corners[:, 1].max() < mid_y - LANE_Y - 0.06 or corners[:, 1].min() > mid_y + LANE_Y + 0.06:
            continue
        box = (float(corners[:, 0].min()), float(corners[:, 0].max()), float(corners[:, 1].min()),
               float(corners[:, 1].max()))  # fmt: skip
        if box[0] > lip + 0.05 and (near is None or box[0] < near[0]):
            near = box
    return near


def zone_loose(scene, zone: str) -> list[str]:
    """The zone's crumbs (by where they started) lying loose now, wherever they lie."""
    st = scene.engine.observe()
    return [c for c, z in st["crumb_zone"].items() if z == zone and st["crumbs"].get(c) == "loose"]


def sweep_targets(scene, zone: str, kit) -> tuple[list[str], dict, np.ndarray]:
    """(the zone's loose crumbs a sweep with ``kit`` aims at, every loose crumb's point in the person's frame of the
    table, the pan's mouth there): within SWEEP_REACH, or beside his dustpan (pulled out first, a block brush only), on
    the worktop. sweep_strokes plans for these; stray_crumbs offers the others to his hand."""
    loose = zone_loose(scene, zone)
    pts = {c: canon(kit, scene.centre(c)) for c in loose}
    mouth = canon(kit, pan_mouth(scene, kit["pan"])[0])
    mid_y = float(mouth[1])
    (x0, y0), (x1, y1) = SWEEP_REACH
    block_brush = bool(broom_geo(scene, kit["broom"]).get("block"))

    def beside_pan(c):
        return (block_brush and PULL_NEAR_X <= pts[c][0] < x0 and abs(pts[c][1] - mid_y) > LANE_Y
                and float(mouth[0]) + PAN_CLEAR_X > x0)  # fmt: skip

    aimed = [c for c in loose if (x0 <= pts[c][0] <= x1 or beside_pan(c)) and y0 <= pts[c][1] <= y1
             and pts[c][2] > TABLE_Z - 0.05]  # fmt: skip
    return aimed, pts, mouth


def stray_crumbs(scene) -> list[str]:
    """Loose crumbs on the worktop that no sweep aims at (sweep_targets): knocked to his near edge, past the broom's
    reach or behind his pan, a zone's goal counts them wherever they lie, so the zone could never be swept (e.g.
    three of the board's crumbs at his edge, x 0.23-0.27, in one run; in another, two behind
    his pan). A person picks such a crumb up by hand and drops it into the bin (PickCrumb). Whether his hand reaches
    it is the agent's reach check; a crumb on something lifted (STRAY_TOP_M) is not his."""
    kit = support_geometry.kit_of(scene)
    (x0, y0), (x1, y1) = SWEEP_REACH
    out = []
    for zone in spec_of(scene)["crumbs"]["zones"]:
        pts = sweep_targets(scene, zone, kit)[1]
        out += [c for c, q in pts.items() if not (x0 <= q[0] <= x1 and y0 <= q[1] <= y1)
                and TABLE_Z - 0.05 < q[2] < TABLE_Z + STRAY_TOP_M]
    return sorted(out)


def plan_pick_crumb(scene, human, crumb: str):
    """PickCrumb: a stray crumb (stray_crumbs) picked up by hand and dropped into the bin; with his broom kept in one
    hand (KEEP_BROOM), by the other."""
    if crumb not in stray_crumbs(scene):
        raise SkillError(f"{crumb} is not a stray crumb on the worktop (the broom sweeps it, or it is collected)")
    spec = spec_of(scene)
    into_pan = not cr.pans_emptied(spec)
    dest = support_geometry.kit_of(scene)["pan"] if into_pan else cr.bins(spec)[0]
    kept = kept_broom(scene, human)
    if kept is not None:
        other = "l" if kept[1] == "r" else "r"
        side = lambda h: other  # noqa: E731
    else:
        side = side_toward(scene, lambda: scene.centre(dest))
    phases = pick_at(human, crumb, centre_top(scene, crumb), f"pick up the {crumb}", side, top=True)
    if into_pan:
        geo = pan_geo(scene, dest)
        x0, x1 = geo["scoop"][0], geo["scoop"][1]
        spot = lambda: local_point(scene, dest, ((x0 + x1) / 2, 0.0, geo["floor_z"]))  # noqa: E731
        phases += [lift_steps(crumb)] + placement_plans.place_steps(scene, crumb, lambda: spot()[:2], lambda: float(spot()[2]) + 0.02,
                                                    f"into the {dest}")  # fmt: skip
    else:
        phases += [lift_steps(crumb)] + placement_plans.place_steps(scene, crumb, place_point(scene, dest), lambda: scene.top(dest),
                                                    f"into the {dest}")  # fmt: skip
    return phases, dict(item=crumb, dest=dest, place=dest)


def sweep_strokes(scene, zone: str, tip_offset, kit) -> list:
    """Strokes for the zone's loose crumbs now, as a person sweeps with a hand brush: a few long strokes along y that
    gather each band of crumbs (as wide along x as the bristle row reaches) into the lane in front of the dustpan
    (|y - its middle| <= LANE_Y), then three strokes along -x down the lane and over the pan's lip (bristles
    lifted onto its floor at the lip, so the broom never shoves the pan). Off the cutting board the bristles step
    down at its edge. ``tip_offset(h)``: bristle tip minus pinch (world) as the hand holds the broom now.
    (r2: one stroke per crumb and per column took 80 s for a round of 7 crumbs.) Planned in the person's frame of the
    table (``canon``), with the actor's own broom and dustpan (``kit``). Returns (gathering steps, push steps, whether
    the push runs off the board's edge: then in short steps, PUSH_FINE_M)."""
    loose, pts, mouth = sweep_targets(scene, zone, kit)
    floor = pan_mouth(scene, kit["pan"])[1]
    mid_y = float(mouth[1])
    x0 = SWEEP_REACH[0][0]
    if not loose:
        return [], [], False, [], []
    from cooke.kitchen.effects.cleanup import lead_of

    geo = broom_geo(scene, kit["broom"])
    row = scene.data.xmat[scene.body(kit["broom"])].reshape(3, 3)[:, int(geo["row_axis"])]
    row = canon(kit, row, vector=True)
    row = row[:2] / max(float(np.linalg.norm(row[:2])), 1e-9)
    band_x = max(0.05, abs(float(row[0])) * 0.10)
    lead_y, lead_x = lead_of(geo, row, (0.0, 1.0)), lead_of(geo, row, (1.0, 0.0))
    if geo.get("block"):
        across = float(geo["row_half"]) * abs(float(row[0])) + float(geo["thick_half"]) * abs(float(row[1]))
        band_x = max(0.05, 2.0 * across - 0.02)
    steps = []
    marks_g, marks_p = [], []

    def put(lst, marks, new, seg, half):
        marks.append((len(lst), len(lst) + len(new), tuple(float(v) for v in seg), float(half)))
        lst.extend(new)

    def surface(x, y):
        return surface_under(scene, canon(kit, np.r_[x, y, 0.0])[:2])

    def tip_at(x, y, z):
        point = canon(kit, np.r_[x, y, z])

        def target(h):
            return point - tip_offset(h)

        return to_point(target, lambda h: h.holding(kit["broom"]))

    def low(x, y, lift=0.0):
        return tip_at(x, y, surface(x, y) + 0.004 + lift)

    def turn_hand(deg):
        return turn_broom(kit["broom"], deg)

    def via_high(x, y):
        side = lambda h: h.holding(kit["broom"])  # noqa: E731
        point = canon(kit, np.r_[x, y, surface(x, y) + 0.004 + LIFT_BROOM])

        def target(h):
            aim = point - tip_offset(h)
            here = h.measured_pinch(side(h))
            if float(canon(kit, here)[0] - canon(kit, aim)[0]) < REAL_VIA_FAR_M:
                return here
            return aim + np.array([0.0, 0.0, REAL_VIA_UP_M])

        return to_point(target, side)

    def lift_straight(dz):
        side = lambda h: h.holding(kit["broom"])  # noqa: E731
        return to_point(lambda h: pinch_world(h, side(h)) + np.array([0.0, 0.0, dz]), side)

    real = real_sweep_on(scene)

    off_board = []

    def stroke(x0, y0, x1, y1, fine=None):
        """Down at the start, along the surface (stepping down at the board's edge), up at the end. ``fine``: also a
        point every this many m along it when it steps off the board (a push off the board's edge, PUSH_FINE_M)."""
        if TEST_HAND_NOISE_M:
            nx, ny = (float(v) for v in _TEST_RNG.uniform(-TEST_HAND_NOISE_M, TEST_HAND_NOISE_M, 2))
            x0, y0, x1, y1 = x0 + nx, y0 + ny, x1 + nx, y1 + ny
        if real and math.hypot(x1 - x0, y1 - y0) > 1e-6:
            L = math.hypot(x1 - x0, y1 - y0)
            x0, y0 = x0 - (x1 - x0) / L * REAL_LAND_BEHIND_M, y0 - (y1 - y0) / L * REAL_LAND_BEHIND_M
        out = [low(x0, y0, LIFT_BROOM), low(x0, y0)]
        if real:
            out.insert(0, via_high(x0, y0))
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 0.01))
        heights = [surface(x0 + k / n * (x1 - x0), y0 + k / n * (y1 - y0)) for k in range(n)]
        every = None
        if fine and max(heights) - min(heights) > 0.005:
            every = max(1, round(fine / (math.hypot(x1 - x0, y1 - y0) / n)))
            off_board.append((x0, y0))
        here = heights[0]
        seg_every = (max(1, round(n / math.ceil(math.hypot(x1 - x0, y1 - y0) / REAL_SEG_M)))
                     if real and math.hypot(x1 - x0, y1 - y0) > REAL_SEG_M else None)  # fmt: skip
        for k in range(1, n):
            u = k / n
            x, y = x0 + u * (x1 - x0), y0 + u * (y1 - y0)
            there = heights[k]
            if abs(there - here) > 0.005:
                px, py = x0 + (k - 1) / n * (x1 - x0), y0 + (k - 1) / n * (y1 - y0)
                out += [tip_at(px, py, here + 0.004), tip_at(x, y, there + 0.004)]
                here = there
            elif every and k % every == 0:
                out.append(tip_at(x, y, here + 0.004))
            elif seg_every and k % seg_every == 0:
                out.append(tip_at(x, y, here + 0.004))
        if real:
            return out + [low(x1, y1), lift_straight(LIFT_BROOM)]
        return out + [low(x1, y1), low(x1, y1, LIFT_BROOM)]

    def standing():
        """Footprints (canon x0, x1, y0, y1) of the fixed places and the task's lane ends on the worktop."""
        spec = spec_of(scene)
        names = [(cfg or {}).get("body", p) for p, cfg in spec["places"].items()
                 if (cfg or {}).get("mode") != "area" and cr.group_of(spec, p) != "dustpan"]  # fmt: skip
        names += list(spec["crumbs"].get("lane_ends") or ())
        out = []
        for name in names:
            if name not in scene.items or not scene.in_play(name):
                continue
            lo, hi = scene.box(name)
            if not np.isfinite(lo).all():
                continue
            corners = np.array([canon(kit, np.r_[a, b, 0.0]) for a in (lo[0], hi[0]) for b in (lo[1], hi[1])])
            out.append((corners[:, 0].min(), corners[:, 0].max(), corners[:, 1].min(), corners[:, 1].max()))
        return out

    boxes = standing() if geo.get("block") else []
    y_push = (max(0.0, float(pan_geo(scene, kit["pan"])["scoop"][3]) - float(geo["thick_half"]) - REAL_MOUTH_MARGIN_M)
              if real and geo.get("block") else 0.0)  # fmt: skip
    lane_cov = (y_push + float(geo["thick_half"]) - REAL_STONE_HALF_M - 0.002) if real and geo.get("block") else LANE_Y
    reach_x = float(geo["row_half"]) * abs(float(row[0])) + float(geo["thick_half"]) * abs(float(row[1]))
    reach_y = float(geo["row_half"]) * abs(float(row[1])) + float(geo["thick_half"]) * abs(float(row[0])) + 0.005

    def blocked_x(x, y0, y1, far_x):
        """The stroke's x moved toward him until the block's far end clears every footprint on its way (y0..y1),
        unless the band's farthest stone (``far_x``) would then lie past the block's reach."""
        for bx0, bx1, by0, by1 in boxes:
            if by1 < y0 - 0.005 or by0 > y1 + 0.005 or bx1 < x - reach_x or bx0 > x + reach_x:
                continue
            clear = bx0 - reach_x - BLOCK_CLEAR
            end_m = -BLOCK_END_MARGIN if spec_of(scene).get("sweep_skip_empty") else PLOW_MARGIN_USED
            if clear < x and far_x <= clear + reach_x + end_m:
                x = clear
        return x

    steps.append(turn_hand(0.0))
    if geo.get("block"):
        out_x = float(mouth[0]) + PAN_CLEAR_X
        out_cap = math.inf
        if spec_of(scene).get("sweep_skip_empty"):
            eb = lane_bin(scene, kit, mid_y, float(mouth[0]) + 0.012)
            lim = (eb[0] - BLOCK_CLEAR - lead_x - 0.02 - PUSH_SHORT_M) if eb is not None else float(mouth[0]) + DRAW_LIMIT_FROM_MOUTH
            out_cap = lim - PULL_OUT_OVERSHOOT_M
            out_x = max(float(mouth[0]) + 0.015, min(out_x, out_cap))
        if real:
            out_x = max(out_x, min(float(mouth[0]) + PAN_SIDE_GAP + REAL_PULL_OUT_IN_M, out_cap))
            cover = float(mouth[0]) + PAN_SIDE_GAP + REAL_STONE_HALF_M + STRIP_MARGIN_M
            out_x = max(out_x, cover + REAL_COVER_IN_M)
        pull_below = (cover if real else out_x - 0.01)
        pulled = []
        for c in sorted(loose, key=lambda c: pts[c][0]):
            x, y = float(pts[c][0]), float(pts[c][1])
            dy = y - mid_y
            if x >= pull_below or abs(dy) <= LANE_Y:
                continue
            line = y if abs(dy) > LANE_Y + PAN_SIDE_CLEAR else mid_y + math.copysign(LANE_Y + PAN_SIDE_CLEAR, dy)
            if abs(y - line) > float(geo["thick_half"]):
                continue
            back = 0.02
            if real:
                back = max(back, MIN_STROKE_M + 0.005 - (out_x - x))
            mark = (x - back, line, out_x, line) if real else (x - lead_x - back, line, out_x - lead_x, line)
            put(steps, marks_g, stroke(x - lead_x - back, line, out_x - lead_x, line), mark, reach_y)
            pts[c] = np.r_[out_x + PLOW_AHEAD_USED, y, pts[c][2]]
            pulled.append(c)
        loose = [c for c in loose if pts[c][0] >= x0]
        if real and pulled:
            loose = [c for c in loose if c not in pulled]
            if not loose:
                return steps, [], False, marks_g, []
        if not loose:
            return [], [], False, [], []
        end_box = lane_bin(scene, kit, mid_y, float(mouth[0]) + 0.012)
        if end_box is None and spec_of(scene).get("sweep_skip_empty"):
            end_box = (float(mouth[0]) + DRAW_LIMIT_FROM_MOUTH + BLOCK_CLEAR + lead_x + 0.02 + PUSH_SHORT_M,)
        if end_box is not None:
            limit = end_box[0] - BLOCK_CLEAR - lead_x - 0.02 - PUSH_SHORT_M
            if real and geo.get("block"):
                limit = max(limit, float(mouth[0]) + PAN_SIDE_GAP + REAL_STONE_HALF_M + STRIP_MARGIN_M
                            + REAL_COVER_IN_M + REAL_DRAW_CLEAR_M)  # fmt: skip
            turned = False
            t_lead, t_reach = float(geo["thick_half"]), float(geo["row_half"]) + 0.005
            if spec_of(scene).get("sweep_skip_empty"):
                far = sorted((c for c in loose if pts[c][0] > limit), key=lambda c: pts[c][1])
                groups = []
                for c in far:
                    if groups and pts[c][1] - pts[groups[-1][0]][1] <= 2.0 * (t_reach - DRAW_GROUP_MARGIN):
                        groups[-1].append(c)
                    else:
                        groups.append([c])
                for grp in groups:
                    ys = [float(pts[c][1]) for c in grp]
                    y = (min(ys) + max(ys)) / 2
                    x = max(float(pts[c][0]) for c in grp)
                    back = x + t_lead + 0.01
                    clear = all(by1 < y - t_reach or by0 > y + t_reach or bx1 < limit - 0.02 or bx0 > back + t_lead
                                for bx0, bx1, by0, by1 in boxes)  # fmt: skip
                    if not clear:
                        continue
                    if not turned:
                        steps.append(turn_hand(DRAW_TURN_DEG))
                        turned = True
                    stop = limit + (0.0 if real else DRAW_OVERSHOOT_M) + t_lead
                    if back - stop < MIN_STROKE_M:
                        continue
                    put(steps, marks_g, stroke(back, y, stop, y), (back, y, stop, y), t_reach)
                    for c in grp:
                        pts[c] = np.r_[limit - 0.01 - PLOW_AHEAD_USED, pts[c][1], pts[c][2]]
            for c in sorted(loose, key=lambda c: -pts[c][0]):
                x, y = float(pts[c][0]), float(pts[c][1])
                if x <= limit:
                    continue
                x_back = x + 2.0 * lead_x + 0.01 + BLOCK_CLEAR
                clear = all(by1 < y - reach_y or by0 > y + reach_y or bx1 < x or bx0 > x_back
                            for bx0, bx1, by0, by1 in boxes)  # fmt: skip
                if clear and spec_of(scene).get("sweep_skip_empty") and (x + lead_x + 0.01) - (limit - 0.01 + lead_x) < MIN_STROKE_M:
                    continue
                if clear:
                    if turned:
                        steps.append(turn_hand(0.0))
                        turned = False
                    put(steps, marks_g, stroke(x + lead_x + 0.01, y, limit - 0.01 + lead_x, y), (x + lead_x + 0.01, y, limit - 0.01 + lead_x, y), reach_y)
                    pts[c] = np.r_[limit - 0.01 - PLOW_AHEAD_USED, y, pts[c][2]]
                    continue
                across_way = [bx0 for bx0, bx1, by0, by1 in boxes
                              if not (by1 < y - t_reach or by0 > y + t_reach or bx1 < x)]  # fmt: skip
                back = min([x + t_lead + 0.01] + [bx0 - BLOCK_CLEAR - t_lead for bx0 in across_way])
                if back < x:
                    continue
                if spec_of(scene).get("sweep_skip_empty") and back - (limit - 0.01 + t_lead) < MIN_STROKE_M:
                    continue
                if not turned:
                    steps.append(turn_hand(DRAW_TURN_DEG))
                    turned = True
                put(steps, marks_g, stroke(back, y, limit - 0.01 + t_lead, y), (back, y, limit - 0.01 + t_lead, y), t_reach)
                pts[c] = np.r_[limit - 0.01 - PLOW_AHEAD_USED, y, pts[c][2]]
            if turned:
                steps.append(turn_hand(0.0))
    for side in (1.0, -1.0):
        todo = sorted((c for c in loose if (pts[c][1] - mid_y) * side > min(LANE_Y, lane_cov)), key=lambda c: pts[c][0])
        while todo:
            x0 = float(pts[todo[0]][0])
            band = [c for c in todo if pts[c][0] <= x0 + band_x]
            todo = [c for c in todo if c not in band]
            x = (x0 + max(float(pts[c][0]) for c in band)) / 2
            far = max(abs(float(pts[c][1]) - mid_y) for c in band) + 0.04 + lead_y
            ya, yb = mid_y + side * far, mid_y + side * (LANE_Y - 0.02 + lead_y)
            if real and geo.get("block"):
                yb = mid_y + side * (REAL_GATHER_END_M + lead_y)
            if geo.get("block"):
                x = blocked_x(x, min(ya, yb), max(ya, yb), max(float(pts[c][0]) for c in band))
                if spec_of(scene).get("sweep_skip_empty"):
                    x_min = float(mouth[0]) + reach_x + PAN_SIDE_GAP
                    if x < x_min and min(float(pts[c][0]) for c in band) >= x_min - reach_x + BLOCK_END_MARGIN:
                        x = x_min
                    elif real and x < x_min:
                        x = x_min
            half_g = reach_x if geo.get("block") else band_x / 2
            if real and geo.get("block"):
                half_g = max(0.0, reach_x - REAL_STONE_HALF_M - STRIP_MARGIN_M)
            put(steps, marks_g, stroke(x, ya, x, yb), (x, ya, x, yb), half_g)
    lip = float(mouth[0]) + 0.012
    start = max(max(float(pts[c][0]) for c in loose) + 0.03 + lead_x, lip + 0.03)
    box = lane_bin(scene, kit, mid_y, lip)
    if box is not None:
        from cooke.kitchen.effects.cleanup import PLOW_BEHIND

        end = box[0]
        short = BLOCK_CLEAR + lead_x if geo.get("block") else PLOW_BEHIND + lead_x
        start = max(min(start, end - short), lip + 0.03)
        reach = abs(float(row[1])) * geo["row_half"] + abs(float(row[0])) * geo["thick_half"]
        for sign, face in ((-1.0, box[2]), (1.0, box[3])):
            beside = [c for c in loose if end - PLOW_BEHIND < pts[c][0] <= box[1] and (pts[c][1] - face) * sign >= 0]
            if beside:
                y = face + sign * (reach + PULL_CLEAR)
                xa = max(float(pts[c][0]) for c in beside) + 0.03 + lead_x
                put(steps, marks_g, stroke(xa, y, end - PLOW_BEHIND - 0.03 + lead_x, y), (xa, y, end - PLOW_BEHIND - 0.03 + lead_x, y), reach)
    def push_down(y, planned, lift):
        """(real sweep) a push's set-down, its x when it goes: its block's leading end (pushed end first, row_half ahead
        of the middle) REAL_PUSH_CLEAR_M behind the farthest loose stone of the zone near its line, plus
        REAL_LAND_BEHIND_M as every stroke. Planned at the round's start, the push started where the plough put the
        gathered stones (on the y-gather's line, x 0.505), but they lay at their own x (0.554-0.569): the block came
        down on them and passed over (real9 / real10 push.1: 0 cm)."""

        def target(h):
            xs = [float(canon(kit, scene.centre(c))[0]) for c in zone_loose(scene, zone)
                  if abs(float(canon(kit, scene.centre(c))[1]) - y) <= push_half + STRIP_MARGIN_M]  # fmt: skip
            x = max([planned] + [v + REAL_STONE_HALF_M + REAL_PUSH_CLEAR_M + float(geo["row_half"]) + REAL_LAND_BEHIND_M
                                 for v in xs])  # fmt: skip
            return canon(kit, np.r_[x, y, surface(x, y) + 0.004 + lift]) - tip_offset(h)

        return to_point(target, lambda h: h.holding(kit["broom"]))

    push = [turn_hand(push_yaw(scene, kit["broom"]))]
    push_half = PUSH_STRIP_HALF
    if real and geo.get("block"):
        push_half = max(0.0, float(geo["thick_half"]) - REAL_STONE_HALF_M - STRIP_MARGIN_M)
    if real and geo.get("block"):
        end = min(lip, float(mouth[0]) - BLOCK_IN + lead_x)
        y_max = y_push
        for _ in range(REAL_PUSHES):
            aim = {}

            def pick(h, aim=aim):
                lane_c = [canon(kit, scene.centre(c)) for c in zone_loose(scene, zone)]
                lane_c = [q for q in lane_c if abs(float(q[1]) - mid_y) <= lane_cov
                          and lip - 0.01 <= float(q[0]) <= start + 0.12]  # fmt: skip
                far = max(lane_c, key=lambda q: float(q[0])) if lane_c else None
                y = mid_y if far is None else mid_y + float(np.clip(float(far[1]) - mid_y, -y_max, y_max))
                x = start if far is None else (float(far[0]) + REAL_STONE_HALF_M + REAL_PUSH_CLEAR_M
                                               + float(geo["row_half"]) + REAL_PUSH_LAND_M)  # fmt: skip
                aim.update(x=x, y=y)

            def at(which, z_of, aim=aim, pick=pick):
                def target(h):
                    if which == "start" and "y" not in aim:
                        pick(h)
                    x = {"start": aim.get("x", start), "lip": lip, "end": end}[which]
                    y = aim.get("y", mid_y)
                    return canon(kit, np.r_[x, y, z_of(x, y)]) - tip_offset(h)

                return to_point(target, lambda h: h.holding(kit["broom"]))

            steps_p = [at("start", lambda x, y: surface(x, y) + 0.004 + LIFT_BROOM),
                       at("start", lambda x, y: surface(x, y) + 0.004),
                       at("lip", lambda x, y: floor + 0.004), at("end", lambda x, y: floor + 0.004),
                       lift_straight(LIFT_BROOM)]  # fmt: skip
            put(push, marks_p, steps_p, (max(start, end + MIN_STROKE_M + 0.005), mid_y, end, mid_y),
                max(0.0, lane_cov - STRIP_MARGIN_M))  # fmt: skip
        return steps, push, bool(off_board), marks_g, marks_p
    for dy in (REAL_PUSH_DY if real and geo.get("block") else PUSH_DY):
        y = mid_y + dy
        end = min(lip, float(mouth[0]) - BLOCK_IN + lead_x) if geo.get("block") else lip - 0.05
        strokes = stroke(start, y, lip, y, fine=PUSH_FINE_M)
        if real and geo.get("block"):
            strokes[:2] = [push_down(y, start, LIFT_BROOM), push_down(y, start, 0.0)]
        put(push, marks_p, strokes[:-1] + [tip_at(lip, y, floor + 0.004),
                                                                            tip_at(end, y, floor + 0.004),
                                                                            tip_at(end, y, floor + LIFT_BROOM)],
            (start, y, end, y), push_half)  # fmt: skip
    return steps, push, bool(off_board), marks_g, marks_p


def plan_sweep(scene, human, zone: str):
    from cooke.kitchen.effects.cleanup import _inner

    spec = spec_of(scene)
    if zone not in spec["crumbs"]["zones"]:
        raise SkillError(f"no crumb zone {zone}")
    cfg = spec["crumbs"]["zones"][zone]
    lane = cr.zone_lane(spec, zone, getattr(scene, "pair_role", None))
    x0, x1, y0, y1 = cfg["box"]
    zone_centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2, TABLE_Z])
    kit = support_geometry.kit_of(scene)
    broom, pan = kit["broom"], kit["pan"]
    held = kept_broom(scene, human)

    tip_local = broom_geo(scene, broom)["tip"]

    real = real_sweep_on(scene)

    def tip_offset(h):
        if real and broom in getattr(h, "attached", {}):
            if REAL_FLAT_OFFSET:
                return flat_tip_offset(scene, h, broom, tip_local)
            return carried_point(scene, h, broom, tip_local) - pinch_world(h, h.holding(broom))
        return local_point(scene, broom, tip_local) - pinch_world(h, h.holding(broom))

    chosen = {}
    if held is not None and keep_hand(human, held[1], zone_centre):
        chosen["s"] = held[1]

    def broom_hand(h):
        if "s" not in chosen:
            chosen["s"] = side_toward(scene, lambda: zone_centre)(h)
        return chosen["s"]

    def pan_hand(h):
        return "l" if broom_hand(h) == "r" else "r"

    held_at, rounds = {}, {}

    def steady(h):
        """The hand stays closed on the handle and the pan rests on the worktop, as a hand steadies a dustpan: the
        weld only is dropped (the hand still holds it for the planner, its contacts with the pan stay off). Carried,
        the pan followed the trunk: tipped 2-4 cm at each stroke, the crumbs slid out under its back;
        held through the gathering, a step carried it into the dish tray."""
        if h.attached.pop(pan, None) is not None:
            adr, dof = h.free[pan]
            h.data.qvel[dof : dof + 6] = 0.0
        for piece in h.group.get(pan, ()):
            if h.attached.pop(piece, None) is not None:
                adr, dof = h.free[piece]
                h.data.qvel[dof : dof + 6] = 0.0
        h.group[pan] = []
        s = pan_hand(h)
        b = _inner(scene.model, pan)
        R = scene.data.xmat[b].reshape(3, 3)
        held_at["rel"] = R.T @ (pinch_world(h, s) - scene.data.xpos[b])
        h.steady_side = s
        pin_pan(scene, h, pan, True)

    def let_go(h):
        h.steady_side = None
        pin_pan(scene, h, pan, False)

    def in_pan_crumbs(h):
        """The crumbs already in the pan go with it as the hand closes on its handle (plan_empty_dustpan's carry): the
        pan taken so jumped and threw v11's 1.7 cm stones out over its side wall; ``steady`` lets
        them go with it."""
        h.group[pan] = [c for c, loc in scene.engine.observe()["crumbs"].items() if loc == pan]

    def on_handle(step):
        """A push step with the steadying hand kept where it closed on the handle (only the broom hand's goal moves
        the trunk; the other arm, left alone, went off the handle with it). A retried step goes without it."""

        def both(h):
            out = step(h)
            s = getattr(h, "steady_side", None)
            if out is None or h.tries or s is None or s in out:
                return out
            b = _inner(scene.model, pan)
            p = h.frame.point(scene.data.xpos[b] + scene.data.xmat[b].reshape(3, 3) @ held_at["rel"])
            if h.natural is not None:
                h.natural.loose = s
            return {**out, s: dict(x=float(p[0]), y=float(p[1]), z=float(p[2]))}

        return both

    actor = getattr(scene, "actor_label", None) or "person"

    def strip_crumbs(seg, half):
        """The zone's loose crumbs (his frame) lying in the strip a stroke sweeps: within ``half`` + STRIP_MARGIN_M of
        its line, from STRIP_END_M before its start to STRIP_END_M past its end."""
        pts = {c: canon(kit, scene.centre(c)) for c in zone_loose(scene, zone)}
        a, b = np.asarray(seg[:2], float), np.asarray(seg[2:], float)
        L = max(float(np.linalg.norm(b - a)), 1e-9)
        u = (b - a) / L
        out = []
        for c, q in pts.items():
            r = np.asarray(q[:2], float) - a
            t, off = float(r @ u), abs(float(r[0] * u[1] - r[1] * u[0]))
            if -STRIP_END_M <= t <= L + STRIP_END_M and off <= half + STRIP_MARGIN_M:
                out.append(c)
        return out

    def zone_swept():
        return ("swept", zone) in cr.observed_facts(scene.engine.observe(), spec)

    def stroke_log(tag, seg, inside, go):
        at = {c: [round(float(v), 3) for v in canon(kit, scene.centre(c))[:2]] for c in zone_loose(scene, zone)}
        print(f"[stroke] t={float(scene.data.time):.2f} actor={actor} zone={zone} {tag} "
              f"seg={[round(v, 3) for v in seg]} crumbs={inside} at={at} {'go' if go else 'skip'}", flush=True)

    def guarded(steps, marks, name, tag, skip, wrap=None, until=None, start=0, stop_on_empty=False):
        """The steps as phases, one per stroke (marks), each after a call that skips it (``skip``) when its strip holds
        no loose crumb of the zone, and followed by one that logs how far each crumb moved; the steps between strokes
        (turning the brush) as they are. ``stop_on_empty``: once a stroke moved no stone, the rest are skipped."""
        phases, i = [], start
        dead = {}
        w = (lambda st: [wrap(x) for x in st]) if wrap else (lambda st: list(st))
        for n, (a, b, seg, half) in enumerate(marks):
            if i < a and steps[i:a]:
                phases.append(dict(kind="steps", name=name, steps=w(steps[i:a])))
            if a < b:
                sid = next(_STROKE_IDS)
                ph = dict(kind="steps", name=name, steps=w(steps[a:b]), until=until, _sid=sid)
                before = {}

                def check(h, sid=sid, seg=seg, half=half, n=n, before=before):
                    short = float(np.hypot(seg[2] - seg[0], seg[3] - seg[1])) < MIN_STROKE_M
                    inside = [] if short or zone_swept() or dead else strip_crumbs(seg, half)
                    go = bool(inside) or not skip
                    stroke_log(f"{tag}.{n + 1}", seg, inside, go)
                    if not go:
                        h.queue[:] = [q for q in h.queue if q.get("_sid") != sid and q.get("_after_sid") != sid]
                        return
                    before.update({c: scene.centre(c).copy() for c in zone_loose(scene, zone)})
                    h.__dict__.setdefault("_stroking", set()).add(broom)

                def after(h, seg=seg, n=n, before=before):
                    h.__dict__.setdefault("_stroking", set()).discard(broom)
                    moved = {c: round(float(np.linalg.norm(scene.centre(c)[:2] - p[:2])), 4) for c, p in before.items()}
                    if stop_on_empty and not any(v > 0.005 for v in moved.values()):
                        dead["empty"] = True
                    print(f"[stroke-moved] t={float(scene.data.time):.2f} actor={actor} zone={zone} {tag}.{n + 1} "
                          f"moved={moved}", flush=True)

                phases += [dict(kind="call", fn=check), ph, dict(kind="call", fn=after, _after_sid=sid)]
            i = max(i, b)
        if i < len(steps):
            phases.append(dict(kind="steps", name=name, steps=w(steps[i:])))
        return phases

    def skip_unless(block, strips, tag):
        """A call: the whole push (``block``: the pan's hold and the strokes) skipped when none of its strips holds a
        loose crumb of the zone."""

        bid = next(_STROKE_IDS)
        for q in block:
            q["_bid"] = bid

        def check(h):
            inside = [] if zone_swept() else sorted({c for seg, half in strips for c in strip_crumbs(seg, half)})
            print(f"[push-block] t={float(scene.data.time):.2f} actor={actor} zone={zone} {tag} crumbs={inside} "
                  f"{'pan held for the pushes' if inside else 'skip'}", flush=True)
            if not inside:
                for q in block:
                    q.setdefault("_bid", bid)
                h.queue[:] = [q for q in h.queue if q.get("_bid") != bid]

        return check

    def round_of_strokes(h, k=0):
        """Gathering with the broom alone (held all along, the other hand kept the body from turning and the far
        crumbs went out of reach, and the held pan drifted into the dish tray when a run resumed); for the push into
        the pan the other hand holds it, then lets go. The hold's phases are made afresh each round (the library
        consumes a phase's steps: reused, round 2's were empty and the hand never closed). A round that
        moved none of the zone's loose crumbs ends the sweeping (three more identical pushes, 37 s, at a
        crumb they never reached). A push off the board's edge (the partner's lane, sweep_strokes) stops once every
        stone of the zone is in, as a person stops sweeping then: its round's first push of the three took all three
        stones of the board's far half in, and the other two went down the empty lane for 26 s."""
        h.__dict__.setdefault("_stroking", set()).discard(broom)
        if k and ("swept", zone) in cr.observed_facts(scene.engine.observe(), spec_of(scene)):
            return
        gather, push, off_board, marks_g, marks_p = sweep_strokes(scene, zone, tip_offset, kit)
        if not (gather or push) or k >= (STROKE_ROUNDS_SKIP if spec.get("sweep_skip_empty") else STROKE_ROUNDS):
            return

        def all_in(hh):
            st = scene.engine.observe()
            return not any(z == zone and st["crumbs"].get(c) == "loose" for c, z in st["crumb_zone"].items())
        st = scene.engine.observe()
        now = {c: scene.centre(c) for c, z in st["crumb_zone"].items() if z == zone and st["crumbs"].get(c) == "loose"}
        before = rounds.get("loose")
        rounds["loose"] = now
        if before is not None and set(before) == set(now) and all(
                float(np.linalg.norm(now[c] - before[c])) < STUCK_M for c in now):  # fmt: skip
            return
        skip_empty = bool(spec.get("sweep_skip_empty"))
        if skip_empty and ONE_STROKE_ROUNDS and len(marks_g) > 1:
            first = next((m for m in marks_g if strip_crumbs(m[2], m[3])), None)
            if first is not None:
                inside = {i for a_, b_, _, _ in marks_g for i in range(a_, b_)}
                keep = [i for i in range(first[0]) if i not in inside]
                gather = [gather[i] for i in keep] + gather[first[0]:first[1]]
                marks_g = [(len(keep), len(gather), first[2], first[3])]
        gname, pname = f"sweep {zone} (round {k + 1})", f"into the dustpan (round {k + 1})"
        queued = guarded(gather, marks_g, gname, f"r{k + 1} gather", skip_empty) if gather else []
        if PAN_HOLD and skip_empty and marks_p:
            marks_adj = [(max(a, 2), b, seg, (half if real else min(PUSH_LINE_HALF, half))) for a, b, seg, half in marks_p]
            strokes = guarded(push, marks_adj, pname, f"r{k + 1} push", True, wrap=on_handle,
                              until=all_in if off_board else None, start=2, stop_on_empty=real)
            block = [dict(kind="steps", name="the broom over the pan's lane", steps=push[:2]),
                     dict(kind="call", fn=in_pan_crumbs)]  # fmt: skip
            block += pick_at(human, pan, tool_grab(scene, pan), "hold the dustpan", side=pan_hand, top=True)
            block += [dict(kind="call", fn=steady), *strokes,
                      dict(kind="steps", name="let go of the dustpan", steps=[grip(pan_hand, 1.0), up(pan_hand, 0.06)]),
                      dict(kind="call", fn=let_go)]  # fmt: skip
            queued += [dict(kind="call", fn=skip_unless(block, [(sg, hf) for _, _, sg, hf in marks_p], f"r{k + 1} push"))]
            queued += block
        elif PAN_HOLD:
            queued += [dict(kind="steps", name="the broom over the pan's lane", steps=push[:2]),
                       dict(kind="call", fn=in_pan_crumbs)]  # fmt: skip
            queued += pick_at(human, pan, tool_grab(scene, pan), "hold the dustpan", side=pan_hand, top=True)
            queued += [dict(kind="call", fn=steady),
                       dict(kind="steps", name=f"into the dustpan (round {k + 1})",
                            steps=[on_handle(s) for s in push[2:]], until=all_in if off_board else None),
                       dict(kind="steps", name="let go of the dustpan", steps=[grip(pan_hand, 1.0), up(pan_hand, 0.06)]),
                       dict(kind="call", fn=let_go)]  # fmt: skip
        else:
            queued.append(dict(kind="steps", name=f"into the dustpan (round {k + 1})", steps=push,
                               until=all_in if off_board else None))  # fmt: skip
        queued.append(dict(kind="call", fn=lambda hh, k=k + 1: round_of_strokes(hh, k)))
        for phase in reversed(queued):
            h.queue.insert(0, phase)

    def both_tools(h):
        h.allowed = {broom, pan}

    def pan_check(h, k=0):
        """Before the strokes: his dustpan lying away from its home or turned (PAN_AWAY_M, PAN_TURNED_DEG) is brought
        back home first by the other hand, with the crumbs in it, as a person pulls his dustpan to his side before he
        sweeps. (In one run the robot had set it on the board's far half, and the broom's way to the
        lane in front of it was 14.5 cm out of reach, twice; in another it stood 20 cm from home turned 125 deg, and the
        86 s sweep pushed the crumbs past its mouth.) Lying tipped or upside down
        (PAN_UPSET_DEG) it is turned back over first (right_pan_steps): in one run, knocked upside down
        by the bread taken from under it, it was put home so, and the strokes pushed the crumbs at its back."""
        if h.held_side(pan) is not None:
            return
        if k < PAN_RIGHT_TRIES and pan_upset_deg(scene, pan) > PAN_UPSET_DEG:
            queued = right_pan_steps(scene, human, pan, pan_hand)
            queued.append(dict(kind="call", fn=lambda hh, k=k + 1: pan_check(hh, k)))
            for phase in reversed(queued):
                h.queue.insert(0, phase)
            return
        off, turned = pan_off_home(scene, pan)
        under = []
        if off <= PAN_AWAY_M and abs(turned) <= PAN_TURNED_DEG:
            st = scene.engine.observe()
            under = under_pan(scene, pan, [c for c, z in st["crumb_zone"].items()
                                           if z == zone and st["crumbs"].get(c) == "loose"])  # fmt: skip
            if not under:
                return

        def with_crumbs(hh):
            hh.group[pan] = [c for c, loc in scene.engine.observe()["crumbs"].items() if loc == pan]

        def without(hh):
            hh.group[pan] = []

        name = "lift the dustpan off the crumbs" if under else "take the dustpan back"
        queued = [dict(kind="call", fn=with_crumbs)]
        queued += pick_at(human, pan, tool_grab(scene, pan), name, side=pan_hand, top=True)
        if under:

            def aside(hh):
                b = scene.model.body("base").id
                left = scene.data.xmat[b].reshape(3, 3)[:2, 1] * (1.0 if pan_hand(hh) == "l" else -1.0)
                xy = scene.centre(pan)[:2] + PAN_OFF_ASIDE * left
                return carried_target(hh, scene, pan, xy, float(scene.box(pan)[0][2]))

            queued += [lift_steps(pan, PAN_OFF_LIFT, "lift the dustpan"),
                       dict(kind="steps", name="hold the dustpan aside", steps=[to_point(aside, holder(pan))]),
                       dict(kind="steps", name="brush out the crumbs under the dustpan",
                            steps=brush_out_steps(scene, kit, under, tip_offset))]  # fmt: skip
        else:
            queued += [lift_steps(pan, 0.06, "lift the dustpan")]
        queued += home_steps(scene, pan, before_down=[level_steps(scene, pan)])
        queued.append(dict(kind="call", fn=without))
        for phase in reversed(queued):
            h.queue.insert(0, phase)

    def back_to_his_place(h):
        """Before he takes the broom: stood a step aside from his place (natural_human's home stance; the last job's
        step toward the dish tray, say), he steps back in front of it first, the empty hands coming to where they are
        held ready there, as a person goes back to the middle of his side of the table to sweep it. His steps, the
        broom's reach and the strokes are all planned from that place: begun 20 cm aside, at the edge of his step
        range (MAX_STEP), the stretch to the broom at its home missed it by 5.2 cm and the strokes, each with a step
        back toward his place, pushed the stones onto the dish tray and the board (in a rehearsal run, the first
        Sweep_plates after StackDish_small_plate_1: 125 s, the recovery's time out; the same world swept from where he
        stood as if it were his place took 24 s)."""
        from cooke.human import natural_human as nh

        if h.natural is None or h.held_side(broom) is not None:
            return
        home = np.asarray(h.natural.home, float)
        if float(np.linalg.norm(h.natural.stance()[:2] - home[:2])) < SWEEP_FROM_HOME_M:
            return
        fwd = np.array([math.cos(home[2]), math.sin(home[2])])
        left = np.array([-fwd[1], fwd[0]])
        top = scene.top(scene.plate) + 0.15
        ready = {s: np.r_[home[:2] + 0.30 * fwd + (0.16 if s == "l" else -0.16) * left, 0.0] for s in "lr"}

        def step(hh):
            off = float(np.linalg.norm(hh.natural.stance()[:2] - home[:2]))
            hh.stance_goal = home.copy() if off >= nh.MIN_CHANGE else None
            out = {}
            for s in "lr":
                if hh.body.held[s] is None:
                    p = hh.frame.point(np.r_[hh.frame.world_point(ready[s])[:2], top])
                    out[s] = dict(x=float(p[0]), y=float(p[1]), z=float(p[2]))
            return out

        def stay(hh):
            hh.stance_goal = None

        h.queue.insert(0, dict(kind="steps", name="back in front of your place", steps=[step], optional=True,
                               on_skip=stay))  # fmt: skip

    def regrip_check(h, k=0):
        """Before the strokes: a broom in hand with its bristles more than BRISTLES_DOWN_DEG off straight down (taken
        from the robot's hand as it held it, or picked up as the robot left it lying) is turned over and taken again
        (regrip_steps), at most REGRIP_TRIES times; then he sweeps with it as it is."""
        if k >= REGRIP_TRIES or h.held_side(broom) is None or bristles_off_deg(scene, broom) <= BRISTLES_DOWN_DEG:
            return
        queued = regrip_steps(scene, human, broom, broom_hand)
        queued.append(dict(kind="call", fn=lambda hh, k=k + 1: regrip_check(hh, k)))
        for phase in reversed(queued):
            h.queue.insert(0, phase)

    phases = [dict(kind="call", fn=precise), dict(kind="call", fn=both_tools)]
    if held is None:
        phases.append(dict(kind="call", fn=back_to_his_place))
    if held is None or "s" not in chosen:
        if held is not None and pair_keeps(scene):
            chosen["s"] = "l" if held[1] == "r" else "r"
            phases += pass_hand_phases(scene, broom, chosen["s"])
        else:
            if held is not None:
                phases += home_steps(scene, broom)
            phases += pick_at(human, broom, tool_grab(scene, broom), "take the broom", side=broom_hand, top=True)
            phases += [lift_steps(broom, 0.06, "lift the broom")]
    phases += [settle_grip_phase(scene, broom)] if broom in same_grip_tools(scene) else []
    phases += [dict(kind="call", fn=regrip_check), dict(kind="call", fn=pan_check),
               dict(kind="call", fn=round_of_strokes), lift_steps(broom, 0.06, "broom up")]  # fmt: skip
    if not motion_settings.KEEP_BROOM:
        phases += home_steps(scene, broom)
    elif pair_keeps(scene):
        phases.append(pull_back_phase(scene, broom))
    return phases, dict(item=broom, grasp=broom, tools=[broom, pan], zone=zone, lane=lane)


def plan_empty_dustpan(scene, human, pan: str | None = None):
    """``pan``: the dustpan to empty (default: his own); tipped toward its open edge, which faces away from him."""
    kit = support_geometry.kit_of(scene)
    pan = pan or kit["pan"]
    st = scene.engine.state or {}
    load = [c for c, loc in (st.get("crumbs") or {}).items() if loc == pan]
    if not load:
        raise SkillError("the dustpan is empty")
    tip_axis = canon(kit, [0.0, 1.0, 0.0], vector=True)

    def carry_crumbs(h):
        h.group[pan] = [c for c, loc in scene.engine.observe()["crumbs"].items() if loc == pan]

    def drop_crumbs(h):
        out = pan_out()
        along = np.array([-out[1], out[0]])
        lo, hi = scene.box("dustbin")
        edge = local_point(scene, pan, pan_edge(scene, pan))[:2]
        rng = np.random.default_rng(0)
        for piece in list(h.group.get(pan, [])):
            if piece in h.attached:
                super(sk.HumanMotionController, h)._detach(piece)
                adr, dof = h.free[piece]
                xy = edge + out * (PAN_DROP_BEYOND + rng.uniform(0.0, 0.01)) + along * rng.uniform(-0.02, 0.02)
                xy = np.clip(xy, lo[:2] + BIN_RIM_IN / 2, hi[:2] - BIN_RIM_IN / 2)
                z = max(scene.top("dustbin") - PAN_DROP_UNDER, stack_top_at(scene, "dustbin", xy, 0.03, exclude=set(
                    h.group.get(pan, []))) + 0.008)  # fmt: skip
                scene.data.qpos[adr : adr + 3] = np.r_[xy, z]
                scene.data.qvel[dof : dof + 6] = 0.0
        h.group[pan] = []

    def pan_out():
        from cooke.kitchen.effects.cleanup import _inner

        R = scene.data.xmat[_inner(scene.model, pan)].reshape(3, 3)
        return -R[:2, 0] / max(float(np.linalg.norm(R[:2, 0])), 1e-9)

    def edge_target():
        return np.r_[bin_point(scene) - pan_out() * (PAN_DROP_BEYOND + 0.005), scene.top("dustbin") + PAN_EDGE_OVER]

    def over_bin(h):
        return carried_point_target(h, scene, pan, pan_edge(scene, pan), edge_target() + [0.0, 0.0, 0.03])

    final = {}

    def tipped_pinch(h):
        if "p" not in final:
            pinch = pinch_world(h, h.holding(pan))
            edge = local_point(scene, pan, pan_edge(scene, pan)) - pinch
            final["p"] = edge_target() - rotation_about(tip_axis, math.radians(PAN_TIP_DEG)) @ edge
        return final["p"]

    def emptied(h):
        return not any(loc == pan for loc in scene.engine.observe()["crumbs"].values())

    def aimed(h, k=0):
        """Its open edge brought over the bin's drop point again from where it is now, as a person looks where the lip
        is before tipping (PAN_AIM_TOL, PAN_AIM_TRIES): the wrist turned the pan 22-28 deg about the vertical on the
        way over, and its edge, 18 cm from the hand, ended 5-8 cm short of the bin's middle toward his side, over its
        near wall; let go there, the crumbs fell onto the wall's top and the pan, and 1 of 15 (from home, as in the
        person-alone baseline) to 7 (from the board, where the robot had set the loaded pan; in one run
        3 of the board's crumbs out beside the bin, the board never swept again) bounced out beside the bin
        (probes pan_home_empty, pan_board_empty)."""
        off = float(np.linalg.norm(local_point(scene, pan, pan_edge(scene, pan))[:2] - edge_target()[:2]))
        if off <= PAN_AIM_TOL or k >= PAN_AIM_TRIES:
            return
        h.queue.insert(0, dict(kind="call", fn=lambda hh, k=k + 1: aimed(hh, k)))
        h.queue.insert(0, dict(kind="steps", name="over the bin again", steps=[to_point(over_bin, holder(pan))]))

    def square_first(h):
        """His dustpan lying turned from its heading at home (PAN_TURNED_DEG; where the robot set it down) is taken
        back home first with its crumbs in it, as before a sweep (plan_sweep's pan_check): its lip faces the bin and
        the tip turns it toward the bin from there. (In a perturbation run, 275 s: taken where the robot had
        set it down turned 66 deg, its lip faced his right; tipped about the axis meant for its home heading, it swung
        out over the robot's half of the table, 8 of the 9 stones in it landed beyond the bin out of his reach and one
        on the floor, and the six sweeps after it failed.)"""
        if pan != kit["pan"] or h.held_side(pan) is not None or abs(pan_off_home(scene, pan)[1]) <= PAN_TURNED_DEG:
            return
        queued = [dict(kind="call", fn=carry_crumbs)]
        queued += pick_at(human, pan, tool_grab(scene, pan), "take the dustpan back first",
                          side=side_toward(scene, lambda: scene.centre(pan)), top=True)  # fmt: skip
        queued += [lift_steps(pan, 0.06, "lift the dustpan")]
        queued += home_steps(scene, pan, before_down=[level_steps(scene, pan)])
        queued.append(dict(kind="call", fn=lambda hh: hh.group.__setitem__(pan, [])))
        for phase in reversed(queued):
            h.queue.insert(0, phase)

    phases = [dict(kind="call", fn=square_first), dict(kind="call", fn=carry_crumbs)]
    phases += pick_at(human, pan, tool_grab(scene, pan), "take the dustpan",
                      side=side_toward(scene, lambda: scene.centre("dustbin")), top=True)  # fmt: skip
    phases += [lift_steps(pan, 0.10, "lift it level"), dict(kind="call", fn=precise),
               dict(kind="steps", name="over the bin", steps=[to_point(over_bin, holder(pan))]),
               dict(kind="call", fn=aimed),
               dict(kind="call", fn=drop_crumbs),
               dict(kind="steps", name="tip it into the bin",
                    steps=tilt_steps(pan, tip_axis, PAN_TIP_DEG, where=tipped_pinch, enough=emptied)),
               dict(kind="hold", name="let them fall", until=emptied, timeout=1.0),
               dict(kind="steps", name="level it", steps=[untilt(pan)]),
               lift_steps(pan, 0.04, "clear of the bin")]  # fmt: skip
    phases += home_steps(scene, pan)
    return phases, dict(item=pan, grasp=pan, tools=[pan], dest="dustbin")


def level_steps(scene, item: str, enough_deg: float = TOWEL_LEVEL_DEG) -> dict:
    """A call: the held flat ``item`` (the towel) turned level about the horizontal when its face tilts more than
    ``enough_deg``. (Taken 0.745 m ahead in the table's middle it hung tilted, and the stains near him were wiped from
    6-7 mm over them at the closest, 76-86%.)"""

    def level(h):
        rec = scene.engine.records[item]
        k = int(np.argmin(np.asarray(rec["hi"]) - np.asarray(rec["lo"])))
        n = scene.data.xmat[rec["body"]].reshape(3, 3)[:, k]
        n = n if n[2] >= 0 else -n
        angle = math.degrees(math.acos(float(np.clip(n[2], -1.0, 1.0))))
        if angle < enough_deg:
            return
        axis = np.cross(n, [0.0, 0.0, 1.0])
        h.queue.insert(0, dict(kind="steps", name=f"turn the {item} level ({angle:.0f} deg)",
                               steps=tilt_steps(item, axis / np.linalg.norm(axis), angle)))  # fmt: skip

    return dict(kind="call", fn=level)


def plan_wipe(scene, human, stain: str):
    spec = spec_of(scene)
    if stain not in spec["stains"]:
        raise SkillError(f"no stain {stain}")
    zone = spec["stains"][stain].get("zone")
    effects = scene.cleanup_effects
    towel = support_geometry.kit_of(scene)["towel"]

    def clean(h):
        return effects is not None and effects.wiped_fraction(stain) >= float(spec["wipe"]["coverage"])

    first, deepest, firmer = WIPE_PRESS
    press = dict(depth=first, felt=0.0)

    def at(k, n=12):
        def target(h):
            felt = effects.pressed_s(stain) if effects is not None else 0.0
            if k and felt <= press["felt"] + 1e-9:
                press["depth"] = max(deepest, press["depth"] - firmer)
            press["felt"] = felt
            c = scene.centre(stain)
            a = 2 * math.pi * k / n
            r = 0.018 if (k // n) % 2 == 0 else 0.03
            xy = c[:2] + r * np.array([math.cos(a), math.sin(a)])
            return carried_target(h, scene, towel, xy, float(scene.box(stain)[1][2]) + press["depth"])

        return to_point(target, holder(towel))

    def over(h):
        return carried_target(h, scene, towel, scene.centre(stain)[:2], float(scene.box(stain)[1][2]) + 0.05)

    real = real_sweep_on(scene)

    def rise(h):
        p = scene.centre(towel)
        return carried_target(h, scene, towel, p[:2], TABLE_Z + REAL_TOWEL_OVER_M)

    def over_high(h):
        return carried_target(h, scene, towel, scene.centre(stain)[:2], TABLE_Z + REAL_TOWEL_OVER_M)

    phases = [dict(kind="call", fn=precise)]
    held_side = human.held_side(towel) if getattr(human, "body", None) is not None else None
    if held_side is not None and pair_keeps(scene) and not keep_hand(human, held_side, scene.centre(stain)):
        phases += pass_hand_phases(scene, towel, "l" if held_side == "r" else "r")
    if held_side is not None and pair_keeps(scene):
        phases.append(flat_in_hand(scene, towel))
    if not in_his_hand(human, towel):
        phases += pick_at(human, towel, tool_grab(scene, towel), "take the towel",
                          side=side_toward(scene, lambda: scene.centre(towel)), top=True)  # fmt: skip
        phases += [lift_steps(towel, 0.08, "lift the towel")]
    phases += [settle_grip_phase(scene, towel)] if towel in same_grip_tools(scene) else []
    kept = held_side is not None and pair_keeps(scene)
    phases += [level_hold_phase(scene, towel, True)] if kept else []
    phases += [level_steps(scene, towel),
               *([dict(kind="steps", name="the towel over the tools", optional=True,
                       steps=[to_point(rise, holder(towel)), to_point(over_high, holder(towel))])] if real else []),
               dict(kind="steps", name="over the stain", steps=[to_point(over, holder(towel))]),
               level_steps(scene, towel),
               *([flat_in_hand(scene, towel)] if pair_keeps(scene) else []),
               dict(kind="steps", name="wipe in circles", steps=[at(k) for k in range(WIPE_POINTS)], until=clean),
               lift_steps(towel, 0.06, "towel up")]  # fmt: skip
    phases += [level_hold_phase(scene, towel, False)] if kept else []
    if pair_keeps(scene) and more_wipes_for_him(scene, human, stain):
        phases.append(pull_back_phase(scene, towel))
    else:
        phases += home_steps(scene, towel)
    return phases, dict(item=towel, grasp=towel, tools=[towel], stain=stain, zone=zone)


def plan_align(scene, human, item: str):
    """The clean cutting board pushed square with the table (the final scene neat): both hands on its
    near edge, ALIGN_HANDS either side of its middle; it is turned to the nearest square heading in ALIGN_STEPS pushes,
    the hands following its edge (cleanup_effects.Aligner turns the fixed board as the hands move: a proxy); the hands
    lifted off it."""
    effects = scene.cleanup_effects
    if effects is None or item not in effects.align.things:
        raise SkillError(f"nothing to square up: {item}")
    al = effects.align
    cfg = spec_of(scene)["align"][item]
    start = al.yaw(item)
    off = (math.radians(float(cfg["yaw_deg"])) - start + math.pi / 2) % math.pi - math.pi / 2
    t = al.things[item]
    pos0, R0 = al.frame(item)
    from cooke.kitchen.props import geom_points

    p = geom_points(scene.model, scene.data, scene.geoms(item))
    local = (p - pos0) @ R0
    lo, hi = local.min(axis=0), local.max(axis=0)
    top = float(p[:, 2].max())
    base = base_point(scene, 0.0, 0.0)
    edges = [(np.array([lo[0], (lo[1] + hi[1]) / 2]), np.array([0.0, 1.0])),
             (np.array([hi[0], (lo[1] + hi[1]) / 2]), np.array([0.0, 1.0])),
             (np.array([(lo[0] + hi[0]) / 2, lo[1]]), np.array([1.0, 0.0])),
             (np.array([(lo[0] + hi[0]) / 2, hi[1]]), np.array([1.0, 0.0]))]  # fmt: skip
    mid_l = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2])

    def world(local_xy, yaw_delta=0.0):
        q = pos0[:2] + R0[:2, :2] @ np.asarray(local_xy, float)
        c = t["pivot"][:2]
        cz, sz = math.cos(yaw_delta), math.sin(yaw_delta)
        return c + np.array([[cz, -sz], [sz, cz]]) @ (q - c)

    mid, along = min(edges, key=lambda e: float(np.linalg.norm(world(e[0]) - base[:2])))
    inward = (mid_l - mid) / max(float(np.linalg.norm(mid_l - mid)), 1e-9)
    contacts = [mid + along * k * ALIGN_HANDS + inward * ALIGN_IN for k in (-1.0, 1.0)]

    def hands(frac, z_over):
        def step(h):
            if frac is not None:
                al.set_yaw(item, start + off * frac)
            out = {}
            pts_w = [np.r_[world(c, off * (frac or 0.0)), top + z_over] for c in contacts]
            left_first = sorted(pts_w, key=lambda q: -float(h.frame.point(q)[1]))
            for side, q in zip(("l", "r"), left_first):
                v = h.frame.point(q)
                out[side] = dict(x=float(v[0]), y=float(v[1]), z=float(v[2]))
            return out

        return step

    phases = [dict(kind="call", fn=precise),
              dict(kind="steps", name="both hands over its near edge", steps=[hands(None, 0.05)]),
              dict(kind="steps", name="both hands on its near edge", steps=[hands(None, 0.012)]),
              dict(kind="steps", name="push it square",
                   steps=[hands((k + 1) / ALIGN_STEPS, 0.012) for k in range(ALIGN_STEPS)]),
              dict(kind="steps", name="hands off it", steps=[hands(1.0, 0.08)])]  # fmt: skip
    return phases, dict(item=item)


def in_his_hand(human, item: str) -> bool:
    return getattr(human, "body", None) is not None and human.held_side(item) is not None


def two_people(scene) -> bool:
    """A two-person run (the pair and the Qwen H-H runners set ``two_people`` on each person's scene)."""
    return bool(getattr(scene, "two_people", False)) or getattr(scene, "pair_role", None) is not None


def pair_keeps(scene) -> bool:
    """(v13) the person keeps a shared tool while he still has a job for it and goes back to his place
    with it between jobs, in every condition (alone, with a partner, with the robot: the same person everywhere;
    task.yaml ``keep_tools``; other tasks and v11/v12: never)."""
    return bool(spec_of(scene).get("keep_tools"))


def kept_towel(scene, human) -> tuple[str, str] | None:
    """(the towel, the hand holding it) while he keeps it between wipes (pair_keeps), else None."""
    if not pair_keeps(scene) or getattr(human, "body", None) is None:
        return None
    towel = support_geometry.kit_of(scene)["towel"]
    side = human.held_side(towel)
    return None if side is None else (towel, side)


def uses_towel(scene, task: str) -> bool:
    """The jobs he goes on with while he keeps the towel: a wipe, or putting the towel back."""
    kind, _, variant = task.partition("_")
    return kind == "Wipe" or (kind in ("ReturnTool", "PassTool") and variant == support_geometry.kit_of(scene)["towel"])


def more_wipes_for_him(scene, human, stain: str) -> bool:
    """(v13) another stain but ``stain`` not yet clean within his standing reach (task.yaml reach_m
    from his base), so he keeps the towel for it instead of taking it home. (Kept only for a stain on the same hand's
    side, and levelled after the pull back, the solo was slower: 270.7 and 273.8 s against 264.6 s, keep3/keep4.)"""
    spec = spec_of(scene)
    effects = scene.cleanup_effects
    if effects is None or not spec.get("keep_towel", True):
        return False
    from .agent import REACH_AHEAD_M, REACH_SIDE_M

    b = scene.model.body("base").id
    base, R = scene.data.xpos[b][:2], scene.data.xmat[b].reshape(3, 3)[:2, :2]
    reach = (spec.get("reach") or {}).get("reach_m")
    for other in spec["stains"]:
        if other == stain or effects.wiped_fraction(other) >= float(spec["wipe"]["coverage"]):
            continue
        if reach is not None:
            if float(np.linalg.norm(scene.centre(other)[:2] - base)) <= float(reach):
                return True
            continue
        at = R.T @ (scene.centre(other)[:2] - base)
        if at[0] <= REACH_AHEAD_M and abs(at[1]) <= REACH_SIDE_M:
            return True
    return False


def more_sweeps_for_him(scene, human) -> bool:
    """(v13: "as it held the brush, should brush all crumbs it can") a zone his role offers him, not yet
    swept, with a loose crumb within his standing reach box (cleanup.agent.reach_check's REACH_AHEAD_M ahead,
    REACH_SIDE_M aside, from his base)."""
    from .agent import REACH_AHEAD_M, REACH_SIDE_M

    if not pair_keeps(scene):
        return False
    spec = spec_of(scene)
    role = getattr(scene, "pair_role", None)
    b = scene.model.body("base").id
    base, R = scene.data.xpos[b][:2], scene.data.xmat[b].reshape(3, 3)[:2, :2]
    facts = cr.observed_facts(scene.engine.observe(), spec)
    for zone in spec["crumbs"]["zones"]:
        if not cr.role_offers(role, f"Sweep_{zone}") or ("swept", zone) in facts:
            continue
        for c in zone_loose(scene, zone):
            at = R.T @ (scene.centre(c)[:2] - base)
            if at[0] <= REACH_AHEAD_M and abs(at[1]) <= REACH_SIDE_M:
                return True
    return False


def pass_hand_phases(scene, tool: str, to_side: str) -> list[dict]:
    """(v13) the kept tool passed to his other hand in front of him at his place, when his next job with
    it is on that hand's side (kept in the hand away from it, the towel wiped stain_3 at his far right with the left
    hand tipped 29-63 deg, 30.5 s against 13.5 s, and the brush went back to the middle to change hands, near_left
    +10.6 s: keep2). Both hands meet in front of his chest; the receiving hand takes it there (a rigid grasp, as every
    grasp of his), the other opens."""
    from cooke.human import natural_human as nh

    other = "l" if to_side == "r" else "r"

    def meet(h):
        if h.natural is None:
            return None
        home = np.asarray(h.natural.home, float)
        fwd = np.array([math.cos(home[2]), math.sin(home[2])])
        left = np.array([-fwd[1], fwd[0]])
        h.stance_goal = home.copy() if float(np.linalg.norm(h.natural.stance()[:2] - home[:2])) >= nh.MIN_CHANGE else None
        out = {}
        for s_, lat in ((other, 0.0), (to_side, PASS_GAP_M if to_side == "l" else -PASS_GAP_M)):
            if PLACE_FRAME_FIX:
                q = hand_point_at(h, PULL_BACK_FWD, lat, TABLE_Z + PULL_BACK_UP)
            else:
                q = h.frame.point(np.r_[home[:2] + PULL_BACK_FWD * fwd, TABLE_Z + PULL_BACK_UP] + np.r_[lat * left, 0.0])
            out[s_] = dict(x=float(q[0]), y=float(q[1]), z=float(q[2]))
        return out

    def transfer(h):
        old = h.held_side(tool)
        if old is None or old == to_side:
            return
        closed_old = float(h.body.closure[old])
        h._detach(tool)
        h.body.held[old] = None
        h.natural.carried_grasps.pop(old, None) if h.natural is not None else None
        h._enable_contacts(old, tool)
        h._bind_attachment(to_side, tool)
        if h.natural is not None:
            h.natural.adopt_grasp(to_side, tool)
        h.wrist_rotation[to_side] = h.frame.rotation(h._hand_pose(to_side)[1])
        if tool in same_grip_tools(scene) and h.natural is not None:
            h.natural.carried_grasps.pop(to_side, None)
            h.natural.item[to_side], h.natural.kind[to_side], h.natural.upright[to_side] = tool, "top", False
            h.wrist_rotation[to_side] = None
            h.body.closure[to_side] = home_closure(scene, h, tool, to_side, closed_old)

    phases = [dict(kind="steps", name=f"the {tool} to your other hand", steps=[meet], optional=True),
              dict(kind="call", fn=transfer),
              dict(kind="steps", name="the other hand lets go", steps=[grip(lambda h: other, 1.0)])]
    if tool in same_grip_tools(scene):
        phases.append(pull_back_phase(scene, tool))
    return phases


def flat_in_hand(scene, tool: str) -> dict:
    """(v13: the person's grasp of a shared tool need not be physical, as the other tasks' persons') a call
    that sets the held flat tool level in his hand (its thin axis vertical, its heading kept): the towel he kept hung
    29-63 deg off level from the grip it was taken in, and wiped in 24-38 s instead of 13 (keep2-keep4)."""

    return dict(kind="call", fn=lambda h: level_in_hand(scene, h, tool))


def level_hold_phase(scene, tool: str, on: bool) -> dict:
    """(v13: the person's physics need not be perfect with a shared tool) from now on (``on``) or no
    longer, the kept towel is held level in his hand on every control tick (level_in_hand in install_same_grip's carry),
    whatever his wrist does: kept from his last wipe, it hung 8-21 deg off level over stain_3 at his far right and the
    wipe missed for 62 s in one run, where a towel taken fresh from home wiped it in 9 s."""

    def set_(h):
        held = h.__dict__.setdefault("level_hold", set())
        (held.add if on else held.discard)(tool)
        if real_sweep_on(scene):
            return
        m = scene.model
        saved = h.__dict__.setdefault("_level_geoms", {})
        geoms = [int(g) for g in np.asarray((getattr(h, "item_geoms", {}) or {}).get(tool, ()), int).tolist()]
        if on:
            for g in geoms:
                saved.setdefault(g, (int(m.geom_contype[g]), int(m.geom_conaffinity[g])))
                m.geom_contype[g], m.geom_conaffinity[g] = 0, 0
        else:
            for g in geoms:
                if g in saved:
                    m.geom_contype[g], m.geom_conaffinity[g] = saved.pop(g)

    return dict(kind="call", fn=set_)


def pull_back_phase(scene, tool: str) -> dict:
    """(v13 pair) after a job with a shared tool he keeps, back to his place with it in hand (both hands
    to where they are held ready in front of him, his stance home) before the next job, so he goes round the shared
    middle instead of through it and is not in his partner's way. Optional: skipped where a fixture is in the way."""
    from cooke.human import natural_human as nh

    brooms = {pair["broom"] for pair in (spec_of(scene).get("sweep_sets") or [{"broom": "hand_brush"}])}
    up = PULL_BACK_UP_BROOM if tool in brooms else PULL_BACK_UP

    def step(h):
        if h.natural is None:
            return None
        home = np.asarray(h.natural.home, float)
        fwd = np.array([math.cos(home[2]), math.sin(home[2])])
        left = np.array([-fwd[1], fwd[0]])
        off = float(np.linalg.norm(h.natural.stance()[:2] - home[:2]))
        h.stance_goal = home.copy() if off >= nh.MIN_CHANGE else None
        out = {}
        for s_ in "lr":
            lat = 0.16 if s_ == "l" else -0.16
            if PLACE_FRAME_FIX:
                q = hand_point_at(h, PULL_BACK_FWD, lat, TABLE_Z + up)
            else:
                q = h.frame.point(np.r_[home[:2] + PULL_BACK_FWD * fwd + lat * left, TABLE_Z + up])
            out[s_] = dict(x=float(q[0]), y=float(q[1]), z=float(q[2]))
        return out

    def lift(h):
        """First straight up to the ready height where the hands are: going there in one move from the towel
        held 6 cm over the stain, the low start of the way swept his hand through his dustpan beside his place (38 mm
        into it, solo seed 401 98.1 s: the pan shoved 1.3 cm; with the jobs in another order it lay 7-9 cm off home for
        every sweep after, and a stone at its open edge fell out)"""
        if h.natural is None:
            return None
        out = {}
        for s_ in "lr":
            q = np.asarray(h.body.pinch(s_), float)
            z = float(hand_point_at(h, PULL_BACK_FWD, 0.16 if s_ == "l" else -0.16, TABLE_Z + up)[2])
            out[s_] = dict(x=float(q[0]), y=float(q[1]), z=max(float(q[2]), z))
        return out

    def stay(h):
        h.stance_goal = None

    steps = [lift, step] if PULL_BACK_LIFT_FIRST else [step]
    return dict(kind="steps", name=f"back to your place with the {tool}", steps=steps, optional=True, on_skip=stay)


def hand_point_at(h, ahead_m: float, left_m: float, z_world: float) -> np.ndarray:
    """His frame H's point ``ahead_m`` in front of and ``left_m`` to the left of his home stance (natural_human's
    ``home``, itself in H), at the world height ``z_world``."""
    home = np.asarray(h.natural.home, float)
    fwd = np.array([math.cos(home[2]), math.sin(home[2])])
    left = np.array([-fwd[1], fwd[0]])
    w = h.frame.world_point(np.r_[home[:2] + ahead_m * fwd + left_m * left, 0.0])
    return h.frame.point(np.r_[w[:2], z_world])


def stand_easy_phase() -> list[dict]:
    """The last phase of every job, so the body and arms do not stay twisted: with both hands empty and the
    trunk turned or bent aside more than STAND_EASY_DEG, both hands go to where they hang at rest (the solver's REST
    arms and a straight trunk at his place, its pinch points; stood aside, he steps back to his place with it), the
    hand path rising over the worktop's edge as every reach does. Optional; skipped otherwise (a kept tool in hand, an upright trunk)."""
    from cooke.human import human_retarget as hr
    from cooke.human import natural_human as nh

    def step(h):
        body = getattr(h, "body", None)
        if body is None or h.natural is None or any(body.held[s] is not None for s in "lr"):
            return None
        ik = body.ik
        turn = max(abs(math.degrees(float(ik.d.qpos[ik._qadr(n)]))) for n in ("torso_waist_yaw", "torso_waist_roll"))
        if turn < STAND_EASY_DEG:
            return None
        saved = ik.d.qpos.copy()
        try:
            for n in (*hr.WAIST, *(f"{s}_{j}" for s in "lr" for j in hr.ARM)):
                ik.d.qpos[ik._qadr(n)] = ik.rest[ik._qadr(n)]
            mujoco.mj_kinematics(ik.m, ik.d)
            T = np.asarray(h.natural.home_T, float)
            rest = {s: T[:3, :3] @ ik.point(s, ik.hands[s].at(body.closure[s])[0]) + T[:3, 3] for s in "lr"}
        finally:
            ik.d.qpos[:] = saved
            mujoco.mj_kinematics(ik.m, ik.d)
        home = np.asarray(h.natural.home, float)
        off = float(np.linalg.norm(h.natural.stance()[:2] - home[:2]))
        h.stance_goal = home.copy() if off >= nh.MIN_CHANGE else None
        h.stood_easy = True
        return {s: dict(x=float(p[0]), y=float(p[1]), z=float(p[2])) for s, p in rest.items()}

    def done(h):
        """Hanging at rest the hands are clear of the worktop: not "engaged", so the job's closing withdrawal
        (scripted_human.withdraw_targets, withdraw_low) leaves them there. Engaged, it lifted both back to beside
        his hips over the worktop and the trunk turned 16 deg and bent 15 aside again (in a two-person run, 36 s on)."""
        if getattr(h, "stood_easy", False):
            h.stood_easy = False
            for s in "lr":
                if h.body.held[s] is None:
                    h.body.engaged[s] = None

    return [dict(kind="steps", name="stands easy", steps=[step], optional=True), dict(kind="call", fn=done)]


def plan_return(scene, human, tool: str):
    """Taken where it lies and put back home; one still in his hand (the broom kept between sweeps) straight back,
    whenever he is done with it (``in_hand``: atomics.yaml's ReturnTool then waits for no ``tool_done``)."""
    if in_his_hand(human, tool):
        if tool == support_geometry.kit_of(scene)["broom"] and more_sweeps_for_him(scene, human):
            raise SkillError(f"you still have a sweep within your reach for the {tool}")
        if pair_keeps(scene) and tool == support_geometry.kit_of(scene)["towel"] and more_wipes_for_him(scene, human, ""):
            raise SkillError(f"you still have a wipe within your reach for the {tool}")
        return home_steps(scene, tool), dict(item=tool, grasp=tool, tool=tool, dest="home", in_hand="1")
    phases = pick_at(human, tool, tool_grab(scene, tool), f"take the {tool}", top=True) + [lift_steps(tool, 0.06)]
    phases += home_steps(scene, tool)
    return phases, dict(item=tool, grasp=tool, tool=tool, dest="home")


def plan_pass(scene, human, tool: str):
    """Hand a cleaning tool to the robot (the shared-resources layout has one towel, his): taken from
    wherever it lies and laid flat at its hand-off spot (task.yaml ``tools.<tool>.handoff``, an ``area`` place where
    the robot's arm takes it), turned as it lay. The robot puts it back there; he returns it home (ReturnTool)."""
    spec = spec_of(scene)
    place = cr.handoff_of(spec, tool)
    if not place:
        raise SkillError(f"the {tool} has no hand-off spot")
    x0, x1, y0, y1 = spec["places"][place]["box"]
    spot = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    phases = [] if in_his_hand(human, tool) else (
        pick_at(human, tool, tool_grab(scene, tool), f"take the {tool}", top=True) + [lift_steps(tool, 0.06)])  # fmt: skip
    carry, over, down, let_go = placement_plans.place_steps(scene, tool, lambda: spot, lambda: surface_under(scene, spot),
                                            f"the {tool} to the robot")  # fmt: skip
    phases += [carry, over, down, let_go]
    return phases, dict(item=tool, grasp=tool, tool=tool, dest=place, after=cr.area_zone(spec, place))


def robot_fingers(scene) -> np.ndarray:
    """World centres of the robot's finger geoms (kitchen_robots.finger_owner); none without a robot."""
    geoms = getattr(scene, "_robot_finger_geoms", None)
    if geoms is None:
        from cooke.robot.kitchen_robots import finger_owner

        m = scene.model
        geoms = [g for g in range(m.ngeom) if finger_owner((m.body(int(m.geom_bodyid[g])).name or "").lower())]
        scene._robot_finger_geoms = geoms
    return scene.data.geom_xpos[geoms].copy() if geoms else np.zeros((0, 3))


def take_grab(scene, item: str):
    """Where he takes ``item`` from the robot's hand (a grab callable): a tool's own grab point, anything else's top
    centre, unless that lies within TAKE_CLEAR_M of the robot's fingers; then the point of the object's long axis (3-D,
    through its middle: an upright bottle's is vertical) farthest from them. Chosen at the first call, on the object
    (it follows the object)."""
    from cooke.kitchen.props import geom_points

    chosen = {}

    def grab():
        if "local" not in chosen:
            fingers = robot_fingers(scene)

            def clear(p):
                return float(np.min(np.linalg.norm(fingers - p, axis=1))) if len(fingers) else math.inf

            point = (tool_grab(scene, item) if item in TOOL_GRABS else centre_top(scene, item))()
            if clear(point) < TAKE_CLEAR_M:
                pts = geom_points(scene.model, scene.data, scene.geoms(item))
                c = pts.mean(axis=0)
                u = np.linalg.svd(pts - c, full_matrices=False)[2][0]
                s = (pts - c) @ u
                along = [c + u * (s.min() + f * np.ptp(s)) for f in np.linspace(0.1, 0.9, 9)]
                point = max([point, *along], key=clear)
            chosen["local"] = to_local(scene, item, point)
        return local_point(scene, item, chosen["local"])

    return grab


def take_steps(scene, human, item: str, grab, name: str) -> list[dict]:
    """He takes ``item`` out of the robot's hand: his hand comes in level from his side to TAKE_APPROACH_M short of
    the grab point, a top pinch there, then he holds it until the robot's hand has opened (the robot's release on pull,
    cleanup_collab; at once without a robot), else after TAKE_LET_GO_S he lets go again and the take fails."""
    human.grab_points[item] = grab
    chosen = {}

    def pick_side(h):
        if "s" not in chosen:
            chosen["s"] = h.natural.side_for(item, h.objects_h()) if h.natural is not None else "r"
            if h.natural is not None:
                h.natural.classify(chosen["s"], item)
        return chosen["s"]

    def keep_top(h):
        s = pick_side(h)
        if h.natural is not None:
            h.natural.item[s], h.natural.kind[s], h.natural.upright[s] = item, "top", False

    def short_of(h):
        p = grab()
        d = np.r_[(scene.data.xpos[scene.model.body("base").id] - p)[:2], 0.0]
        return p + TAKE_APPROACH_M * d / max(float(np.linalg.norm(d)), 1e-9)

    def held(h):
        if item not in h.attached:
            raise SkillError(f"the hand closed but did not hold the {item}")

    def not_let_go(h):
        raise SkillError(f"the robot did not let go of the {item}")

    wait = dict(kind="hold", name="wait for the robot to let go", until=lambda h: scene.engine.robot_holds(item) is None,
                timeout=TAKE_LET_GO_S, on_timeout=[dict(kind="steps", name="let it go again", steps=[grip(pick_side, 1.0)]),
                                                   dict(kind="call", fn=not_let_go)])  # fmt: skip

    def drawn_out(h):
        p = pinch_world(h, h.holding(item))
        d = np.r_[(scene.data.xpos[scene.model.body("base").id] - p)[:2], 0.0]
        return p + TAKE_DRAW_M * d / max(float(np.linalg.norm(d)), 1e-9) + [0.0, 0.0, TAKE_DRAW_M / 3]

    return [
        dict(kind="steps", name=name, steps=[to_point(short_of, pick_side, gripper=1.0)]),
        dict(kind="call", fn=keep_top),
        dict(kind="steps", name=name, steps=[to_point(lambda h: grab(), pick_side), grip(pick_side, 0.0)]),
        dict(kind="call", fn=held),
        wait,
        dict(kind="steps", name="draw it out of the robot's hand", steps=[to_point(drawn_out, holder(item))]),
    ]  # fmt: skip


def plan_take(scene, human, item: str):
    """TakeFromRobot (offered only to a person working with the robot): what the robot has held still within his
    reach for TAKE_OFFER_S (the runner's ``scene.robot_offer_s(item)``: seconds held still; no runner, never) taken
    out of its hand (take_steps); a tool, taken only when he can use it now (``tool_needed``), then goes back home
    (home_steps; the broom stays in his hand to sweep with, KEEP_BROOM), anything else is set down on the free
    worktop in front of him (its own task puts it away from there). The robot's hand opens as he holds it: a robot
    left holding a tool when its run ended (in one run the broom, 150 s) or offering one no longer blocks
    every job that needs it."""
    side = scene.engine.robot_holds(item)
    if side is None:
        raise SkillError(f"the robot does not hold the {item}")
    held_s = getattr(scene, "robot_offer_s", None)
    still = float(held_s(item)) if held_s is not None else 0.0
    if still < TAKE_OFFER_S:
        raise SkillError(f"the robot is not holding the {item} out (still {still:.1f} s of {TAKE_OFFER_S:g})")
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(scene.model, scene.data, mujoco.mjtObj.mjOBJ_XBODY, scene.body(item), velocity, 0)
    if float(np.linalg.norm(velocity[3:])) > TAKE_STILL_MPS:
        raise SkillError(f"the robot is moving the {item}")
    why = None
    if item in spec_of(scene)["tools"]:
        why = tool_needed(scene, item)
        kit = support_geometry.kit_of(scene)
        if why and not (item in (kit["broom"], kit["pan"], kit["towel"]) and still >= TAKE_LATER_S):
            raise SkillError(f"you do not need the {item} now: {why}")
    phases = take_steps(scene, human, item, take_grab(scene, item), f"take the {item} from the robot")
    if item in spec_of(scene)["tools"]:
        if motion_settings.KEEP_BROOM and item == support_geometry.kit_of(scene)["broom"] and not why:
            return phases + [lift_steps(item, 0.04)], dict(item=item, grasp=item, tool=item, take_from="robot",
                                                           in_hand="1")  # fmt: skip
        phases += [lift_steps(item, 0.04)] + home_steps(scene, item)
        return phases, dict(item=item, grasp=item, tool=item, dest="home", take_from="robot")
    lo, hi = scene.box(item)
    radius = min(TAKE_SET_DOWN_R, float(max(hi[:2] - lo[:2])) / 2)
    try:
        xy, bottom = support_geometry.free_spot(scene, item, scene.centre(item)[:2], reach=TAKE_SET_DOWN_REACH,
                               ahead=TAKE_SET_DOWN_AHEAD, radius=radius)  # fmt: skip
    except SkillError:
        trays = [p for p, c in spec_of(scene)["places"].items() if c.get("mode") == "on"]
        xy, bottom = support_geometry.free_spot(scene, item, base_point(scene, SET_DOWN_AT_AHEAD, 0.0)[:2], supports=trays,
                               ahead=SET_DOWN_AHEAD, radius=radius)  # fmt: skip
    phases += [lift_steps(item, 0.04)] + placement_plans.place_steps(scene, item, lambda: xy, lambda: bottom, f"put the {item} down",
                                                     over_m=RELEASE_GAP)  # fmt: skip
    return phases, dict(item=item, grasp=item, take_from="robot")
