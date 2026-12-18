from __future__ import annotations

import math
import os
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from cooke.human import human_skills as sk

from cooke.tasks.fruit_skewer import motion_settings
from cooke.tasks.fruit_skewer.motion_settings import (
    BOARD, CARRY_TIP_UP_DEG, PERSON_SKEWERS, HANDLE_PAD_ABOVE_M, HANDOFF_HOVER_M, HANDOUT_RADIUS_M,
    HANDOUT_REACH_M, HANDOUT_TIP_UP_DEG, HANDOUT_UP_M, HANDOUT_XY, HANDOUT_YAW_DEG, HANDOVER_GRIP_S,
    HANDOVER_HOLD_S, HANDOVER_RADIUS_M, HANDOVER_XY, HANDOVER_Z_RANGE, HOLDERS, HOLDER_CLEAR_M,
    HOLD_ABOVE_M, HOLD_AT, HOLD_YAW_DEG, KINDS, OFFER_STILL_S, PAD_ABOVE_M, PICK_YAWS,
    PIECE_HANDOVER_UP_M, PLATE, PUSH_ON_STEPS, PUSH_ON_STEP_M, PUSH_YAW_RANGE_LIST, RELEASE_MISS_M,
    SAUCER, SAUCER_GAP_M, SAUCER_HAND_CLEAR_M, SERVE_BESIDE_M, SERVE_CLEAR_M, SERVE_LANES_4_M,
    SERVE_LANES_M, SERVE_PACK_STEP_M, SERVE_PADDLE_CLEAR_M, SERVE_ROBOT_CLEAR_M, SERVE_STEP_FALLBACK,
    SERVE_STEP_SHIFT_M, SERVE_STEP_YAW_DEG, SERVE_TURN_PAUSE_S, SERVE_TURN_STEP_DEG, SERVE_WAIT_S,
    SERVE_WRIST_DPS, SERVE_YAWS_DEG, SKEWER_HAND, STICK_GRAB_M, TAKE_OFF_AWAY_M, TRAVEL_CLEAR_M,
)
from cooke.tasks.fruit_skewer import grasp_search
from cooke.tasks.fruit_skewer.grasp_search import (
    hold_above, hold_at, pinch_on_stick, release_required, segment_distance, wrap180, yaw_of,
    yaw_rotation,
)
from cooke.tasks.fruit_skewer import scene_queries
from cooke.tasks.fruit_skewer.scene_queries import FruitScene, handle_grab_local, kind_of, other, stick_coord
from cooke.tasks.fruit_skewer import pick_plans
from cooke.tasks.fruit_skewer.pick_plans import (
    goto, lift_off_rest, rest_steps, settle, step_back_home, wait, withdraw_steps,
)
from cooke.tasks.fruit_skewer.thread_plan import plan_skewer_piece


def lower_and_release(scene: FruitScene, item: str, side: str, spot, gap: float, items_low, name: str,
                      hand_floor=None, recentre_low: bool = False, info: dict | None = None) -> list[dict]:  # fmt: skip
    """Carry ``item`` (held by ``side``) above ``spot`` (world xy, z = the surface top), centre it by the measured
    pose, lower until the lowest point of ``items_low()`` is ``gap`` above the surface, open, lift. ``hand_floor(h)``:
    a height the hand's own lowest collision point must stay above while lowering (the saucer's rim: its floor is
    level with the rim, so the curled fingers under a pinched piece met the rim and tipped the saucer).
    ``recentre_low``: centre it again at the bottom before letting go (the arm drifts sideways on the way down; a
    strawberry let go near the saucer's rim rolled off it). ``info`` gets the release height and offset."""

    def low(h):
        from cooke.kitchen.props import geom_points

        return float(min(geom_points(scene.model, scene.data, scene.geoms(n))[:, 2].min() for n in items_low(h)))

    def over(h):
        """Across at the height it is carried (or higher): a diagonal descent swept a taken-off piece through the
        pieces left on the held stick; it goes down only above the spot."""
        here = h.frame.world_point(h.body.pinch(side))
        c = scene.centre(item)
        target = here + np.r_[spot(h)[:2] - c[:2], 0.0]
        target[2] = here[2] + max(0.0, spot(h)[2] + 0.06 - low(h))
        return target

    def above(h):
        here = h.frame.world_point(h.body.pinch(side))
        return here - np.r_[0.0, 0.0, max(0.0, low(h) - (spot(h)[2] + 0.06))]

    def centre_over(h):
        c = scene.centre(item)
        err = spot(h)[:2] - c[:2]
        if np.linalg.norm(err) < 0.006:
            return None
        return h.frame.world_point(h.body.pinch(side)) + np.r_[np.clip(err, -0.04, 0.04), 0.0]

    def down(h):
        here = h.frame.world_point(h.body.pinch(side))
        drop = low(h) - (spot(h)[2] + gap)
        if hand_floor is not None:
            from cooke.kitchen.props import geom_points

            hand_low = float(geom_points(scene.model, scene.data, h.hand_geoms[side])[:, 2].min())
            drop = min(drop, hand_low - hand_floor(h))
        return here - np.r_[0.0, 0.0, max(0.0, drop)]

    def note(h):
        if info is not None:
            info.update(
                release_gap_mm=round((low(h) - spot(h)[2]) * 1000, 1),
                release_off_mm=round(float(np.linalg.norm(scene.centre(item)[:2] - spot(h)[:2])) * 1000, 1),
            )

    def centre_low(h):
        c = scene.centre(item)
        err = spot(h)[:2] - c[:2]
        if np.linalg.norm(err) < 0.003:
            return None
        return h.frame.world_point(h.body.pinch(side)) + np.r_[np.clip(err, -0.02, 0.02), 0.0]

    def check_release(h):
        """FRUIT_PERSON_RELEASE_CHECK (the bowl_place release check): a hand held off its spot does not
        open there (it fails; with FRUIT_PERSON_HELD_PUTDOWN the piece is then put down on his board)."""
        miss = float(np.linalg.norm(scene.centre(item)[:2] - spot(h)[:2]))
        if not np.isfinite(miss) or miss > RELEASE_MISS_M:
            raise sk.SkillError(f"the {scene.pieces.get(item, item)} did not reach its release spot ({miss * 100:.1f} cm away)")

    low_fix = []
    if recentre_low:
        low_fix = [dict(kind="steps", name=f"{name}: centre it at the bottom",
                        steps=[goto(centre_low, lambda h: side) for _ in range(2)]),
                   settle(side, tol=0.004, timeout=0.8)]  # fmt: skip
    return [
        dict(kind="steps", name=f"{name}: carry above", steps=[goto(over, lambda h: side)]),
        settle(side, tol=0.006, timeout=1.0),
        dict(kind="steps", name=f"{name}: down above it", steps=[goto(above, lambda h: side)]),
        settle(side, tol=0.006, timeout=0.8),
        dict(kind="steps", name=f"{name}: centre above", steps=[goto(centre_over, lambda h: side) for _ in range(2)]),
        settle(side, tol=0.006, timeout=0.8),
        dict(kind="steps", name=f"{name}: lower", steps=[goto(down, lambda h: side)]),
        settle(side, tol=0.005, timeout=0.8),
        *low_fix,
        dict(kind="call", fn=note),
        *([dict(kind="call", fn=check_release, name=f"{name}: over the spot?")] if motion_settings.RELEASE_CHECK else []),
        dict(kind="steps", name=f"{name}: let go and lift the hand", steps=[sk.grip(lambda h: side, 1.0),
                                                                          sk.up(lambda h: side, 0.06)]),  # fmt: skip
    ]


def board_spot(scene: FruitScene, skewer: str | None = None, *, retry_piece=None, avoided=()):
    """A free spot on the person's board for a piece, clear of the skewers lying on it (they lie at y >= -0.03, x <= 0.41)
    and, of those, the farthest from the stick he holds (after a side step the held stick hangs over the board; a spot
    8 cm from it put the lowering hand's thumb on the piece left on it)."""
    lo, hi = scene.box(BOARD)
    cands = [np.array([x, y]) for x in (0.36, 0.42, 0.47) for y in (lo[1] + 0.035, lo[1] + 0.085)]
    cands += [np.array([hi[0] - 0.035, -0.05])]
    best = cands[2]
    if avoided:
        low, high = scene.box(retry_piece)
        half = (high[:2] - low[:2]) / 2 + 0.005
        others = [scene.box(n) for n in [*scene.items, *(f"bowl_{k}" for k in KINDS)]
                  if n != retry_piece and scene.body(n) >= 0]
        cands = [xy for xy in cands if np.all(xy - half >= lo[:2]) and np.all(xy + half <= hi[:2])
                 and all(np.linalg.norm(xy - old) >= 0.045 for old in avoided)
                 and not any(np.all(xy + half > a[:2]) and np.all(xy - half < b[:2])
                             for a, b in others if b[2] >= hi[2] - 0.005)]
        if not cands:
            raise sk.SkillError("no other free board spot for the held piece")
        best = cands[0]
    if skewer is not None:
        centre, axis, tip_end, back = scene.stick(skewer)
        a, b = (centre + axis * back)[:2], (centre + axis * tip_end)[:2]

        def gap(c):
            ab = b - a
            t = float(np.clip((c - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0))
            return float(np.linalg.norm(c - (a + t * ab)))

        best = max(cands, key=gap)
    return np.array([best[0], best[1], hi[2]])


def plan_take_off_top(scene: FruitScene, h, skewer: str) -> tuple[list[dict], dict]:
    held = scene_queries.held_skewer(scene, h)
    if held is None or held[0] != skewer:
        raise sk.SkillError(f"you do not hold {skewer}")
    on = scene.on(skewer)
    if not on:
        raise sk.SkillError(f"{skewer} has nothing on it")
    side = other(held[1])
    if h.body.held[side] is not None:
        raise sk.SkillError(f"the {'left' if side == 'l' else 'right'} hand is not free")
    piece = on[-1]
    info = dict(item=piece, kind=scene.pieces[piece], skewer=skewer, hand=side, before=on, moving=[skewer, *on])
    state = {}

    def prepare(h):
        h.force_side, h.hold_stance, h.straight_reach = side, True, True
        R, closure, yaw = pinch_on_stick(scene, h, side, piece, skewer)
        grasp_search.set_grasp(h, side, R, closure)
        b = scene.body(piece)
        lo, hi = scene.box(piece)
        point = np.r_[(lo[:2] + hi[:2]) / 2, hi[2] + PAD_ABOVE_M]
        local = scene.data.xmat[b].reshape(3, 3).T @ (point - scene.data.xpos[b])
        h.grab_points[piece] = lambda: scene.data.xpos[b] + scene.data.xmat[b].reshape(3, 3) @ local
        state["height"] = max(scene.top(n) for n in [skewer, *on]) + TRAVEL_CLEAR_M
        info.update(grasp_yaw_deg=yaw)

    def hover(h):
        p = h.grab_points[piece]().copy()
        p[2] = state["height"]
        return p

    def align_over(h):
        p = h.frame.world_point(h.body.pinch(side))
        p[:2] += np.clip(h.grab_points[piece]()[:2] - grasp_search.measured_pinch(h, side)[:2], -0.04, 0.04)
        return p

    def down(h):
        return grasp_search.tracked_target(h, side, h.grab_points[piece]())

    def held_check(h):
        if piece not in h.attached:
            raise sk.SkillError(f"the hand closed but did not hold {piece}")

    def slide(h):
        centre, axis, tip_end, _ = scene.stick(skewer)
        s_now, _ = stick_coord(scene, skewer, scene.plug_pose(piece)[0])
        left = tip_end + scene.half_len(piece) + 0.015 - s_now
        if left <= 0.0:
            return None
        rel = scene.plug_pose(piece)[0] - centre
        across = rel - (rel @ axis) * axis
        return h.frame.world_point(h.body.pinch(side)) + axis * min(left, PUSH_ON_STEP_M) - across

    def freed(h):
        info["freed"] = scene.pierced_by(piece) is None
        if not info["freed"]:
            raise sk.SkillError(f"{piece} did not come off the tip")

    def lift_clear(h):
        here = h.frame.world_point(h.body.pinch(side))
        return np.r_[here[:2], max(here[2], state["height"])]

    phases = [
        *lift_off_rest(scene, side, "lift the hand off the table"),
        dict(kind="call", fn=prepare),
        dict(kind="steps", name="above the top piece", steps=[goto(hover, lambda h: side, gripper=1.0)]),
        settle(side),
        dict(kind="steps", name="align above it", steps=[goto(align_over, lambda h: side) for _ in range(2)]),
        dict(kind="steps", name="down onto it", steps=[goto(down, lambda h: side)]),
        settle(side, tol=0.005),
        dict(kind="steps", name="thumb and index pinch", steps=[sk.grip(lambda h: side, 0.0)]),
        dict(kind="call", fn=held_check),
    ]
    for _ in range(PUSH_ON_STEPS):
        phases += [dict(kind="steps", name="slide it off the tip", steps=[goto(slide, lambda h: side)]),
                   wait(0.12, "slide it off the tip")]  # fmt: skip
    phases += [
        wait(0.2, "check it is off"),
        dict(kind="call", fn=freed),
        dict(kind="steps", name="lift it clear", steps=[goto(lift_clear, lambda h: side)]),
    ]
    spot = {}
    away = []
    if motion_settings.WALK:
        sside = held[1]
        home_yaw = float(h.natural.home[2])
        fwd_w = h.frame.world_rotation(Rotation.from_euler("z", home_yaw).as_matrix())[:, 0]
        fwd_w = np.r_[fwd_w[:2], 0.0] / max(float(np.linalg.norm(fwd_w[:2])), 1e-9)
        shift = -TAKE_OFF_AWAY_M[0] * fwd_w + np.array([0.0, 0.0, TAKE_OFF_AWAY_M[1]])
        kept = {}

        def skewer_away(hh, sign=1.0):
            kept.setdefault("R", hh.frame.world_rotation(hh.natural.bowl_grasps[sside][0]))
            grasp_search.set_grasp(hh, sside, kept["R"], hh.natural.bowl_grasps[sside][1])
            return hh.frame.world_point(hh.body.pinch(sside)) + sign * shift

        away = [dict(kind="steps", name="hold the skewer out of the way",
                     steps=[goto(lambda hh: skewer_away(hh, 1.0), lambda hh: sside)]),
                settle(sside, timeout=1.0)]  # fmt: skip
        back = [dict(kind="steps", name="the skewer back down",
                     steps=[goto(lambda hh: skewer_away(hh, -1.0), lambda hh: sside)]),
                settle(sside, timeout=1.0)]  # fmt: skip
    phases += away
    phases += lower_and_release(scene, piece, side, lambda h: spot.setdefault("p", board_spot(scene, skewer)), 0.006,
                                lambda h: [piece], "onto your board")  # fmt: skip
    phases += [
        dict(kind="steps", name="hand back beside you", steps=[goto(pick_plans.ready_point(scene, side, skewer), lambda h: side)]),
    ]
    if away:
        phases += back
    phases += [*rest_steps(scene, side, skewer), wait(0.5, "let it settle")]
    return phases, info


def check_take_off_top(scene: FruitScene, h, info: dict) -> tuple[bool, str]:
    piece, skewer = info["item"], info["skewer"]
    if piece in h.attached:
        return False, f"{piece} is still held"
    if scene.pierced_by(piece) is not None:
        return False, f"{info['kind']} still on {scene.pierced_by(piece)}"
    on_board = scene.inside_xy(piece, BOARD) and scene.box(piece)[0][2] < scene.top(BOARD) + 0.02
    rest = scene.on(skewer) == info["before"][:-1]
    ok = on_board and rest
    return ok, (f"{info['kind']} off {skewer}, " + ("on your board" if on_board else "NOT on your board") +
                ("" if rest else f"; the stick now holds {', '.join(map(kind_of, scene.on(skewer)))}"))  # fmt: skip


def serve_step_yaw() -> float:
    """World yaw (handle -> tip) the stick is laid at on the 4-lane plate (opt-in FRUIT_PERSON_SERVE_YAW_DEG; v4l: the
    default -65 deg points the tip under the parked YAM left gripper, which a lowered stick touched)."""
    text = os.environ.get("FRUIT_PERSON_SERVE_YAW_DEG", "")
    try:
        return float(text) if text else SERVE_STEP_YAW_DEG
    except ValueError:
        return SERVE_STEP_YAW_DEG


def serve_lanes(scene: "FruitScene") -> tuple:
    """SERVE_LANES_M, or SERVE_LANES_4_M on a scene with a fourth person skewer (opt-in by the scene file)."""
    if "skewer_person_4" not in scene.skewers and "skewer_4" not in scene.skewers:
        return SERVE_LANES_M
    spacing = os.environ.get("FRUIT_SERVE_LANE_SPACING_M")
    if spacing is not None:
        spacing = float(spacing)
        if not math.isfinite(spacing) or spacing <= 0:
            raise ValueError("FRUIT_SERVE_LANE_SPACING_M must be finite and positive")
        return tuple(spacing * offset for offset in (-0.5, 0.5, -1.5, 1.5))
    return SERVE_LANES_4_M


def serve_candidates(scene, skewer, plate_xy, across, beside):
    """Rank actual placement positions, including the reach and stance offsets, for the opt-in spacing check."""
    shift = SERVE_STEP_SHIFT_M if beside else 0.0
    candidates = [(d, np.asarray(plate_xy) + d * across - np.array([back, 0.0]) + shift)
                  for d in serve_lanes(scene) for back in (0.0, 0.025, 0.05)]
    if motion_settings.SERVE_PACK_FAR and motion_settings.SERVE_PACK_DENSE:
        span = [float((xy - shift - plate_xy) @ across) for _, xy in candidates]
        lo, hi = min(span), max(span)
        candidates = [(s, np.asarray(plate_xy) + s * across + shift)
                      for s in np.linspace(lo, hi, int(round((hi - lo) / SERVE_PACK_STEP_M)) + 1)]
    if motion_settings.SERVE_PACK_FAR:
        base = scene.data.xpos[scene.model.body("base").id][:2]
        return sorted(candidates, key=lambda item: -float(np.linalg.norm(item[1] - base)))
    return sorted(candidates, key=lambda item: (-lane_clearance(scene, skewer, item[1]), abs(item[0])))


def carry_level(axis, yaw_deg: float) -> np.ndarray:
    """The world rotation that turns the stick from ``axis`` to point along ``yaw_deg``, level with its tip
    CARRY_TIP_UP_DEG up (composed onto the measured wrist by the caller)."""
    want = np.r_[math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg)),
                 math.tan(math.radians(CARRY_TIP_UP_DEG))]  # fmt: skip
    return Rotation.align_vectors([want / np.linalg.norm(want)], [np.asarray(axis, float)])[0].as_matrix()


def note_fallback_miss(h, skewer: str) -> None:
    """SERVE_STEP_TO_SPOT: a fallback serve of ``skewer`` found no natural reach either (``h.serve_fallback_misses``)."""
    misses = dict(getattr(h, "serve_fallback_misses", None) or {})
    misses[skewer] = misses.get(skewer, 0) + 1
    h.serve_fallback_misses = misses


def fallback_missed(h, skewer: str) -> bool:
    """Whether a fallback serve of ``skewer`` already found no natural reach (SERVE_STEP_TO_SPOT then applies)."""
    return bool(motion_settings.SERVE_STEP_TO_SPOT and (getattr(h, "serve_fallback_misses", None) or {}).get(skewer, 0))


def serve_hand_point(spot_xy, centre, axis, pinch, yaw_deg: float) -> np.ndarray:
    """World xy of his pinch when the stick, held at ``pinch`` with its middle at ``centre`` along ``axis``, is turned
    about the vertical to ``yaw_deg`` and its middle lies over ``spot_xy`` (turn_over's own offset)."""
    turn = float(((yaw_deg - yaw_of(axis)) + 180.0) % 360.0 - 180.0)
    offset = yaw_rotation(turn) @ (np.asarray(centre, float) - np.asarray(pinch, float))
    return np.asarray(spot_xy, float)[:2] - offset[:2]


def robot_xy_clearance(scene: FruitScene, a, b) -> float:
    """Least horizontal distance (m) from the segment a-b (world xy) to the robot's collision geoms' boxes, as the
    robot stands now (kept only within one sim instant: kept for the whole run, a robot that had its arm over the
    plate at his first serve blocked every later one, fresh Astra seeds 7-8)."""
    from cooke.kitchen.props import geom_points

    m, d = scene.model, scene.data
    if getattr(scene, "_robot_xy_boxes_t", None) != float(d.time):
        boxes = []
        for g in range(m.ngeom):
            name = (m.geom(g).name or "") + " " + (m.body(int(m.geom_bodyid[g])).name or "")
            if "yam_" in name and (m.geom_contype[g] or m.geom_conaffinity[g]):
                p = geom_points(m, d, [g])
                boxes.append((p.min(0)[:2], p.max(0)[:2]))
        scene._robot_xy_boxes, scene._robot_xy_boxes_t = boxes, float(d.time)
    best = math.inf
    for s in np.linspace(0.0, 1.0, 25):
        q = np.asarray(a, float) + s * (np.asarray(b, float) - np.asarray(a, float))
        for lo, hi in scene._robot_xy_boxes:
            best = min(best, float(np.linalg.norm(q - np.clip(q, lo, hi))))
    return best


def lane_clearance(scene: FruitScene, skewer: str, xy) -> float:
    """Horizontal distance from ``xy`` to the nearest other skewer's centre line lying over the plate (inf if none)."""
    lo, hi = scene.box(PLATE)
    best = math.inf
    for other_sw in scene.skewers:
        if other_sw == skewer:
            continue
        c, axis, tip_end, back = scene.stick(other_sw)
        if not (lo[0] < c[0] < hi[0] and lo[1] < c[1] < hi[1] and c[2] < hi[2] + 0.04):
            continue
        a, b = (c + axis * back)[:2], (c + axis * tip_end)[:2]
        best = min(best, segment_distance(np.asarray(xy, float), a, b))
    return best


def shared_paddle_tops(scene: FruitScene, skewer: str | None = None) -> list[float]:
    """v4 (opt-in by the scene: a holder_shared): the tops of the other skewers standing in the shared holder in the
    middle of the table, which his serve carries the loaded stick past (v4g solo: the serve knocked skewer_3). Empty
    on v1-v3 (their holders stand beside him, away from the plate)."""
    if scene.body(HOLDERS["shared"]) < 0:
        return []
    return [scene.top(n) for n in scene.skewers if n != skewer and scene_queries.in_holder(scene, n) == HOLDERS["shared"]]


def plan_serve(scene: FruitScene, h, skewer: str) -> tuple[list[dict], dict]:
    held = scene_queries.held_skewer(scene, h)
    if held is None or held[0] != skewer:
        raise sk.SkillError(f"you do not hold {skewer}")
    side = held[1]
    on = scene.on(skewer)
    info = dict(item=skewer, skewer=skewer, hand=side, before=on, moving=[skewer, *on])
    plate_lo, plate_hi = scene.box(PLATE)
    plate_c = (plate_lo + plate_hi) / 2
    state = {}

    def spot(h):
        return np.r_[state.get("xy", plate_c[:2]), plate_hi[2] - 0.004]

    base = scene.data.xpos[scene.model.body("base").id]
    shoulder_y = float(base[1]) + (0.127 if side == "l" else -0.127)
    beside = abs(float(plate_c[1]) - shoulder_y) > SERVE_BESIDE_M
    fallback = SERVE_STEP_FALLBACK and getattr(h, "serve_reach_failed", None) == skewer
    beside = beside or fallback
    to_spot = bool(fallback and fallback_missed(h, skewer))
    info["side_step"] = bool(beside)
    info["serve_step_fallback"] = bool(fallback)
    info["serve_step_to_spot"] = to_spot

    def spot_hand_point(h):
        """SERVE_STEP_TO_SPOT: where his skewer hand will be when the stick lies at the first clear spot turn_over tries
        (the spot minus the stick's middle offset from his pinch, turned to the serve yaw), or None (no clear spot)."""
        yaw = serve_yaw(h)
        spots, spaced = serve_spots(yaw)
        if not spaced or not spots:
            return None
        centre, axis, _, _ = scene.stick(skewer)
        return np.r_[serve_hand_point(spots[0][1], centre, axis, grasp_search.measured_pinch(h, side), yaw), plate_c[2]]

    def step_point(h):
        """Where the side step brings his skewer hand: the plate's middle, or (fallback) the freest lane, or (a fallback
        already failed: SERVE_STEP_TO_SPOT) his hand's point at the first clear spot."""
        if not fallback:
            return plate_c.copy()
        if to_spot:
            hand = spot_hand_point(h)
            if hand is not None:
                info["serve_step_point"] = np.round(hand, 3).tolist()
                return hand
        across = yaw_rotation(serve_step_yaw() + 90.0)[:2, 0]
        d = max(serve_lanes(scene),
                key=lambda d: (round(lane_clearance(scene, skewer, plate_c[:2] + d * across), 3), -abs(d)))
        return np.r_[plate_c[:2] + d * across, plate_c[2]]

    def lift_clear(h):
        """Straight up until the loaded stick clears the bowls and boards by SERVE_CLEAR_M (before the step and turn:
        a turn at the hold height swept his board)."""
        from cooke.kitchen.props import geom_points

        low = float(min(geom_points(scene.model, scene.data, scene.geoms(n))[:, 2].min() for n in [skewer, *on]))
        tops = [scene.top(n) for n in [*(f"bowl_{k}" for k in KINDS), BOARD] if scene.body(n) >= 0]
        rise = max(tops) + SERVE_CLEAR_M - low
        paddles = shared_paddle_tops(scene, skewer)
        if paddles:
            rise = max(rise, max(paddles) + SERVE_PADDLE_CLEAR_M - low)
        if rise <= 0.005:
            return None
        return h.frame.world_point(h.body.pinch(side)) + np.array([0.0, 0.0, rise])

    def serve_yaw(h):
        """The laying yaw of the serve (no side effects: SERVE_WAIT_S's robot check uses it too)."""
        centre, axis, _, _ = scene.stick(skewer)
        reach = float(np.linalg.norm((centre - grasp_search.measured_pinch(h, side))[:2]))
        bowl_xy = [scene.centre(f"bowl_{k}")[:2] for k in KINDS if scene.body(f"bowl_{k}") >= 0]

        def hand_clearance(yaw):
            u = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
            hand = plate_c[:2] - u * reach
            return min((float(np.linalg.norm(hand - b)) for b in bowl_xy), default=1.0)

        yaw_serve = max(SERVE_YAWS_DEG, key=lambda y: round(min(hand_clearance(y), 0.15), 2))
        if beside:
            facing = yaw_of(scene.data.xmat[scene.model.body("base").id].reshape(3, 3)[:, 0])
            yaw_serve = facing + serve_step_yaw()
            if len(serve_lanes(scene)) == 4:
                yaw_serve = serve_step_yaw()
        return yaw_serve

    def serve_spots(yaw_serve, robot=True):
        """The serving spots to try, in order, as (lane, xy): side by side with the skewers already on the plate (the
        lane farthest from them: laid on top of one, the second skewer shoved the first 2-3 cm), those clear of
        the robot when SERVE_ROBOT_CLEAR_M is set."""
        across = yaw_rotation(yaw_serve + 90.0)[:2, 0]
        lanes = sorted(serve_lanes(scene), key=lambda d: (-lane_clearance(scene, skewer, plate_c[:2] + d * across), abs(d)))
        spaced = os.environ.get("FRUIT_SERVE_LANE_SPACING_M") is not None and len(lanes) == 4
        candidates = serve_candidates(scene, skewer, plate_c[:2], across, beside) if spaced else [
            (d, plate_c[:2] + d * across - np.array([back, 0.0]) + (SERVE_STEP_SHIFT_M if beside else 0.0))
            for d in lanes for back in (0.0, 0.025, 0.05)]
        u = np.array([math.cos(math.radians(yaw_serve)), math.sin(math.radians(yaw_serve))])
        _, _, tip_c, back_c = scene.stick(skewer)
        out = []
        for d, xy in candidates:
            if spaced and lane_clearance(scene, skewer, xy) < 0.8 * float(os.environ["FRUIT_SERVE_LANE_SPACING_M"]):
                continue
            if robot and SERVE_ROBOT_CLEAR_M is not None and robot_xy_clearance(
                    scene, xy + u * back_c, xy + u * (tip_c + 0.01)) < SERVE_ROBOT_CLEAR_M:
                continue
            out.append((d, xy))
        return out, spaced

    def turn_over(h):
        """Turn the stick to SERVE_YAW_DEG (about the vertical, on the measured wrist) and carry its middle over the
        plate, 6 cm above it, in one move (the skewer's middle offset from the pinch turns with the hand). After a
        side step (plate beside him) the stick points straight away from him, so his hand comes down in front of him,
        behind the plate, not over the bowls."""
        centre, axis, _, _ = scene.stick(skewer)
        yaw_serve = serve_yaw(h)
        info["serve_yaw_deg"] = yaw_serve
        turn = float(((yaw_serve - yaw_of(axis)) + 180.0) % 360.0 - 180.0)
        R = carry_level(axis, yaw_of(axis) + turn) @ grasp_search.actual_wrist(h, side)
        grasp_search.set_grasp(h, side, R, h.natural.bowl_grasps[side][1])
        measured = grasp_search.measured_pinch(h, side)
        offset = yaw_rotation(turn) @ (centre - measured)
        commanded = h.frame.world_point(h.body.pinch(side))
        from cooke.kitchen.props import geom_points

        low = float(min(geom_points(scene.model, scene.data, scene.geoms(n))[:, 2].min() for n in [skewer, *on]))
        bowls = [scene.top(n) for n in (f"bowl_{k}" for k in KINDS) if scene.body(n) >= 0]
        lift = max(plate_hi[2] + 0.06, max(bowls, default=-1.0) + SERVE_CLEAR_M,
                   max(shared_paddle_tops(scene, skewer), default=-1.0) + SERVE_PADDLE_CLEAR_M) - low
        spots, spaced = serve_spots(yaw_serve)
        found = None
        for d, xy in spots:
            goal = np.r_[xy, centre[2] + lift]
            target = goal - offset + (commanded - measured)
            miss, lean = grasp_search.ik_probe(h, side, target, R, h.natural.bowl_grasps[side][1])
            if grasp_search.natural_pose(miss, lean):
                found = (xy, target, d)
                break
        if found is None and SERVE_STEP_FALLBACK and (spaced or SERVE_ROBOT_CLEAR_M is not None):
            if fallback:
                note_fallback_miss(h, skewer)
            h.serve_reach_failed = skewer
        if found is None and spaced:
            raise sk.SkillError("no clear serving lane within a natural reach")
        if found is None and SERVE_ROBOT_CLEAR_M is not None:
            raise sk.SkillError("no serving spot on the plate clear of the robot within a natural reach")
        if found is None:
            found = (xy, target, 0.0)
        state["xy"], target, info["serve_lane_m"] = found[0], found[1], found[2]
        return target

    phases = [
        dict(
            kind="call",
            fn=lambda h: setattr(h, "hold_stance", True)
            or setattr(h, "straight_reach", True)
            or setattr(h, "wrist_rate_dps", SERVE_WRIST_DPS),
        ),
    ]

    def turn_step(h):
        """One SERVE_TURN_STEP_DEG turn of the stick toward pointing away from him, about the vertical at his hand
        (the hand stays; the wrist turns on its measured pose). In one go the 120 deg turn flung the piece off the tip
       ; a person turns a loaded skewer slowly."""
        _, axis, _, _ = scene.stick(skewer)
        facing = yaw_of(scene.data.xmat[scene.model.body("base").id].reshape(3, 3)[:, 0])
        left_turn = float(((facing + serve_step_yaw() - yaw_of(axis)) + 180.0) % 360.0 - 180.0)
        last = state.get("turn_left")
        if last is not None and abs(last) - abs(left_turn) < 2.0:
            state["turn_done"] = True
        state["turn_left"] = left_turn
        if abs(left_turn) < 3.0 or state.get("turn_done"):
            return None
        turn = float(np.clip(left_turn, -SERVE_TURN_STEP_DEG, SERVE_TURN_STEP_DEG))
        grasp_search.set_grasp(h, side, carry_level(axis, yaw_of(axis) + turn) @ grasp_search.actual_wrist(h, side),
                  h.natural.bowl_grasps[side][1])  # fmt: skip
        return h.frame.world_point(h.body.pinch(side))

    if beside:
        phases += [
            dict(kind="steps", name="lift it clear", steps=[goto(lift_clear, lambda h: side)]),
            settle(side, tol=0.006, timeout=1.0),
            dict(kind="stance", point=step_point, side=lambda h: side, max_step=sk.SKILL_MAX_STEP, walk=True),
        ]
        for _ in range(int(math.ceil(160.0 / SERVE_TURN_STEP_DEG))):
            phases += [dict(kind="steps", name="turn it to point away", steps=[goto(turn_step, lambda h: side)]),
                       wait(SERVE_TURN_PAUSE_S, "turn it to point away")]  # fmt: skip
    def natural_spot(h, spots) -> bool:
        """Whether any of ``spots`` is within turn_over's natural reach from the hand's pose now (the same probe,
        nothing written: no grasp set, no state kept)."""
        centre, axis, _, _ = scene.stick(skewer)
        yaw_serve = serve_yaw(h)
        turn = float(((yaw_serve - yaw_of(axis)) + 180.0) % 360.0 - 180.0)
        R = carry_level(axis, yaw_of(axis) + turn) @ grasp_search.actual_wrist(h, side)
        measured = grasp_search.measured_pinch(h, side)
        offset = yaw_rotation(turn) @ (centre - measured)
        commanded = h.frame.world_point(h.body.pinch(side))
        from cooke.kitchen.props import geom_points

        low = float(min(geom_points(scene.model, scene.data, scene.geoms(n))[:, 2].min() for n in [skewer, *on]))
        bowls = [scene.top(n) for n in (f"bowl_{k}" for k in KINDS) if scene.body(n) >= 0]
        lift = max(plate_hi[2] + 0.06, max(bowls, default=-1.0) + SERVE_CLEAR_M,
                   max(shared_paddle_tops(scene, skewer), default=-1.0) + SERVE_PADDLE_CLEAR_M) - low  # fmt: skip
        for _, xy in spots:
            target = np.r_[xy, centre[2] + lift] - offset + (commanded - measured)
            if grasp_search.natural_pose(*grasp_search.ik_probe(h, side, target, R, h.natural.bowl_grasps[side][1])):
                return True
        return False

    def reachable_clear(h) -> bool:
        """Opt-in (``h.serve_wait_reachable``, the H+R own-stall fix): the wait ends when a spot clear
        of the robot is also within his natural reach, or when no spot is within reach even with the robot ignored
        (then the robot is not what stops him and the serve goes on to its own failure). Probed every 0.5 s."""
        now = float(scene.data.time)
        memo = state.get("reach_memo")
        if memo is not None and now - memo[0] < 0.5:
            return memo[1]
        yaw = serve_yaw(h)
        ok = natural_spot(h, serve_spots(yaw)[0]) or not natural_spot(h, serve_spots(yaw, robot=False)[0])
        state["reach_memo"] = (now, ok)
        return ok

    if SERVE_WAIT_S > 0 and SERVE_ROBOT_CLEAR_M is not None:
        def plate_clear(h):
            if getattr(h, "serve_wait_reachable", False):
                return reachable_clear(h)
            yaw = serve_yaw(h)
            return bool(serve_spots(yaw)[0]) or not serve_spots(yaw, robot=False)[0]

        phases += [dict(kind="hold", name="wait for the robot to clear the plate", until=plate_clear,
                        timeout=SERVE_WAIT_S, activity="wait", wait_reason="the robot is in the way of the plate")]
    phases += [
        dict(kind="steps", name="carry it over the plate", steps=[goto(turn_over, lambda h: side)]),
        settle(side, tol=0.006, timeout=1.0),
    ]
    low_items = lambda h: [skewer, *scene.on(skewer)]  # noqa: E731
    phases += lower_and_release(scene, skewer, side, spot, 0.004, low_items, "onto the plate")[2:]
    phases += [dict(kind="call", fn=lambda h: setattr(h, "wrist_rate_dps", None))]
    phases += withdraw_steps(scene, side) + [wait(1.0, "let it settle")]
    if beside:
        phases += step_back_home(scene, side)
    return phases, info


def check_serve(scene: FruitScene, h, info: dict) -> tuple[bool, str]:
    skewer = info["item"]
    if skewer in h.attached:
        return False, f"{skewer} is still held"
    on = scene.on(skewer)
    stick_c, _, _, _ = scene.stick(skewer)
    lo, hi = scene.box(PLATE)
    on_plate = bool(lo[0] < stick_c[0] < hi[0] and lo[1] < stick_c[1] < hi[1] and stick_c[2] < hi[2] + 0.04)
    all_on = on == info["before"]
    ok = on_plate and all_on
    lost = [kind_of(p) for p in info["before"] if p not in on]
    return ok, (f"{skewer} {'on the plate' if on_plate else 'NOT on the plate'}, " +
                (f"all {len(on)} pieces still on" if all_on else f"lost {', '.join(lost) or 'the order'}"))  # fmt: skip


def in_handover_area(scene: FruitScene, item: str) -> bool:
    """Over the hand-over spot (the robot holds a skewer out there), or where the person holds a skewer out to the robot
    (in front of him at waist height, the stick pointing at the robot)."""
    c = scene.centre(item)
    up = c[2] - scene.worktop_z()
    if not HANDOVER_Z_RANGE[0] < up < HANDOVER_Z_RANGE[1]:
        return False
    yaw = math.radians(HANDOUT_YAW_DEG)
    out_c = HANDOUT_XY + HANDOUT_REACH_M * np.array([math.cos(yaw), math.sin(yaw)])
    return bool(np.linalg.norm(c[:2] - HANDOVER_XY) < HANDOVER_RADIUS_M or
                np.linalg.norm(c[:2] - out_c) < HANDOUT_RADIUS_M)  # fmt: skip


def still(scene: FruitScene, item: str) -> bool:
    v = np.zeros(6)
    mujoco.mj_objectVelocity(scene.model, scene.data, mujoco.mjtObj.mjOBJ_BODY, scene.body(item), v, 0)
    return bool(np.linalg.norm(v[3:]) < 0.03 and np.linalg.norm(v[:3]) < 0.3)


def update_offers(scene: FruitScene, h) -> None:
    """The sandwich rule (human_skills.update_offers): an item counts as held out by the robot once its jaw has
    held it still in the hand-over area for OFFER_STILL_S without the person touching it (sampled every tick); the offer
    then lasts while the jaw holds it in the area (the YAM's soft drives jitter it a little)."""
    now = float(scene.data.time)
    touched = scene.robot_touched()
    for item in set(scene._offers) | touched:
        holding_out = item in touched and in_handover_area(scene, item)
        if not holding_out or (item not in scene._offers and (item in h.attached or not still(scene, item))):
            scene._offers.pop(item, None)
            continue
        scene._offers.setdefault(item, now)


def robot_offers(scene: FruitScene, item: str) -> bool:
    since = scene._offers.get(item)
    return since is not None and float(scene.data.time) - since >= OFFER_STILL_S


def stick_grab_point(scene: FruitScene, skewer: str) -> np.ndarray:
    """World point on the bare stick STICK_GRAB_M past the paddle's inner end (or the middle of the widest bare
    stretch when a piece is within 3 cm of it), the pads at its top."""
    centre, axis, tip_end, back = scene.stick(skewer)
    _, _, half_h, _, _ = scene.handle(skewer)
    inner = back + 2 * half_h
    s_grab = inner + STICK_GRAB_M
    spans = [(stick_coord(scene, skewer, scene.plug_pose(p)[0])[0], scene.half_len(p)) for p in scene.on(skewer)]
    if any(abs(sc - s_grab) < hl + 0.03 for sc, hl in spans):
        edges = sorted([(inner + 0.04, inner + 0.04)] + [(sc - hl, sc + hl) for sc, hl in spans] + [(tip_end, tip_end)])
        gaps = [(b[0] - a[1], 0.5 * (a[1] + b[0])) for a, b in zip(edges, edges[1:])]
        s_grab = max(gaps)[1]
    p = centre + axis * s_grab
    p[2] += scene.rule.skewers[scene.k_of(skewer)].radius + HANDLE_PAD_ABOVE_M
    return p


def robot_parts(scene: FruitScene, skewer: str) -> set:
    """Which parts of the skewer ("handle", "stick", "tip") a robot jaw touches now."""
    from cooke.robot.kitchen_robots import finger_owner

    s = scene.rule.skewers[scene.k_of(skewer)]
    names = {s.handle: "handle", s.stick: "stick", s.tip: "tip"}
    m, d = scene.model, scene.data
    out = set()
    for i in range(int(d.ncon)):
        g1, g2 = int(d.contact.geom1[i]), int(d.contact.geom2[i])
        for a, b in ((g1, g2), (g2, g1)):
            if a in names and finger_owner((m.body(int(m.geom_bodyid[b])).name or "").lower()) is not None:
                out.add(names[a])
    return out


def plan_take_skewer_from_robot(scene: FruitScene, h, skewer: str | None) -> tuple[list[dict], dict]:
    if scene_queries.held_skewer(scene, h) is not None:
        raise sk.SkillError(f"you already hold {scene_queries.held_skewer(scene, h)[0]}")
    offered = [s for s in scene.skewers if robot_offers(scene, s) and (skewer is None or s == skewer)]
    if not offered:
        raise sk.SkillError("the robot holds no skewer out")
    skewer = offered[0]
    side = SKEWER_HAND
    if h.body.held[side] is not None:
        raise sk.SkillError("the left hand is not free")
    on = scene.on(skewer)
    info = dict(item=skewer, hand=side, before=on, moving=[skewer, *on], from_robot=True)
    sw = scene.rule.skewers[scene.k_of(skewer)]
    by_stick = "handle" in robot_parts(scene, skewer)
    info["grasp_part"] = "stick" if by_stick else "handle"

    def grab_local(sc):
        if not by_stick:
            return handle_grab_local(sc, skewer)
        b = sc.body(skewer)
        return sc.data.xmat[b].reshape(3, 3).T @ (stick_grab_point(sc, skewer) - sc.data.xpos[b])

    geoms = [sw.stick] if by_stick else [sw.handle]
    _, axis, _, _ = scene.stick(skewer)
    across = wrap180(yaw_of(axis) + 90.0)
    phases = pick_plans.top_pick(scene, skewer, side, info, pad_above=HANDLE_PAD_ABOVE_M, geoms=geoms, yaws=(across,),
                      absolute=True, grab_local=grab_local, hover_m=HANDOFF_HOVER_M,
                      lift_to=lambda hh: grasp_search.measured_pinch(hh, side)[2], name=f"the {info['grasp_part']}")  # fmt: skip
    phases = [p for p in phases if p["kind"] != "stance"]

    def guard(step):
        def call(hh):
            if skewer not in hh.attached and not robot_offers(scene, skewer):
                raise sk.SkillError("the robot is no longer holding the skewer out")
            return step(hh)

        return call

    grip_at = next(i for i, p in enumerate(phases) if "pinch" in p.get("name", ""))
    for p in phases[:grip_at]:
        if p["kind"] == "steps":
            p["steps"] = [guard(st) for st in p["steps"]]
    phases = phases[: grip_at + 2]

    def hold_point(hh):
        closure = hh.natural.bowl_grasps[side][1]
        R = grasp_search.pinch_rotation(hh.natural.index_pinches[side], closure, yaw_rotation(HOLD_YAW_DEG) @ [1.0, 0.0, 0.0])
        grasp_search.set_grasp(hh, side, R, closure)
        return np.r_[HOLD_AT, scene.worktop_z() + HOLD_ABOVE_M]

    phases += [
        dict(kind="hold", name="wait for the robot to let go", until=lambda hh: not scene.finger_touch(skewer),
             timeout=8.0, **release_required("the skewer")),
        dict(kind="call", fn=lambda hh: info.update(robot_let_go=not scene.finger_touch(skewer))),
        dict(kind="steps", name="bring it in front of you", steps=[goto(hold_point, lambda hh: side)]),
        settle(side, timeout=1.0),
    ]  # fmt: skip
    return phases, info


def check_take_skewer(scene: FruitScene, h, info: dict) -> tuple[bool, str]:
    ok, text = pick_plans.check_pick_skewer(scene, h, info)
    touching = scene.finger_touch(info["item"])
    on_ok = scene.on(info["item"]) == info["before"]
    ok = ok and not touching and on_ok
    return ok, text + ("; the robot still touches it" if touching else "; taken from the robot") + (
        "" if on_ok else "; pieces lost"
    )


def plan_hand_skewer_to_robot(scene: FruitScene, h, skewer: str) -> tuple[list[dict], dict]:
    held = scene_queries.held_skewer(scene, h)
    if held is None or held[0] != skewer:
        raise sk.SkillError(f"you do not hold {skewer}")
    side = held[1]
    on = scene.on(skewer)
    info = dict(item=skewer, hand=side, before=on, moving=[skewer, *on])
    grip_since = {}

    def out_there(hh):
        """Handing it over as a person would: his hand in front of him at waist height (HANDOUT_XY,
        HANDOUT_UP_M), the skewer roughly level with the tip a little up and pointing at the robot, so the robot's
        jaw takes the free stick toward the tip. Turned onto that direction on the measured wrist (no wind-up); his
        pinch stays where it is on the skewer. Before, he stretched it out over the middle tray at the
        robot's hand-over spot, the stick across: on v2 his hand ended low over the bowls and the skewer drooped."""
        _, axis, _, _ = scene.stick(skewer)
        facing = yaw_of(scene.data.xmat[scene.model.body("base").id].reshape(3, 3)[:, 0])
        yaw = math.radians(facing + HANDOUT_YAW_DEG)
        want = np.r_[math.cos(yaw), math.sin(yaw), math.tan(math.radians(HANDOUT_TIP_UP_DEG))]
        want /= np.linalg.norm(want)
        fix = Rotation.align_vectors([want], [axis])[0].as_matrix()
        grasp_search.set_grasp(hh, side, fix @ grasp_search.actual_wrist(hh, side), hh.natural.bowl_grasps[side][1])
        commanded, measured = hh.frame.world_point(hh.body.pinch(side)), grasp_search.measured_pinch(hh, side)
        return np.r_[HANDOUT_XY, scene.worktop_z() + HANDOUT_UP_M] + (commanded - measured)

    def robot_has_it(hh):
        now = float(scene.data.time)
        if not scene.finger_touch(skewer):
            grip_since.clear()
            return False
        return now - grip_since.setdefault("t", now) >= HANDOVER_GRIP_S

    def back_home(hh):
        closure = hh.natural.bowl_grasps[side][1]
        R = grasp_search.pinch_rotation(hh.natural.index_pinches[side], closure, yaw_rotation(HOLD_YAW_DEG) @ [1.0, 0.0, 0.0])
        grasp_search.set_grasp(hh, side, R, closure)
        return np.r_[hold_at(), scene.worktop_z() + hold_above()]

    def let_go(hh):
        if skewer in hh.attached and robot_has_it(hh):
            hh.queue[:0] = [dict(kind="steps", name="let the robot have it",
                                 steps=[sk.grip(lambda h2: side, 1.0), sk.up(lambda h2: side, 0.05)]),
                            *withdraw_steps(scene, side)]  # fmt: skip

    hold = dict(kind="hold", name="hold it out for the robot", until=robot_has_it, timeout=HANDOVER_HOLD_S,
                on_timeout=[dict(kind="steps", name="nobody took it: back in front of you",
                                 steps=[goto(back_home, lambda hh: side)])])  # fmt: skip
    def up_clear(hh):
        """POSE: first straight up until the hand is HOLDER_CLEAR_M over the skewers still standing in his holder
        (from the nearer, tilted hold the turn toward the robot swept one out of the cup, 16:10 try)."""
        tops = [scene.top(n) for n in PERSON_SKEWERS if n != skewer and scene_queries.in_holder(scene, n) is not None]
        p = hh.frame.world_point(hh.body.pinch(side)).copy()
        z = max([p[2], *[t + HOLDER_CLEAR_M for t in tops]])
        return None if z - p[2] < 0.01 else np.r_[p[:2], z]

    phases = [
        dict(kind="call", fn=lambda hh: setattr(hh, "hold_stance", True) or setattr(hh, "straight_reach", True)),
        *([dict(kind="steps", name="lift it clear of the holder", steps=[goto(up_clear, lambda hh: side)]),
           settle(side, tol=0.006, timeout=1.0)] if motion_settings.POSE else []),
        dict(kind="steps", name="hold it out to the robot", steps=[goto(out_there, lambda hh: side)]),
        settle(side, tol=0.006, timeout=1.0),
        dict(kind="steps", name="hold it out to the robot", steps=[goto(out_there, lambda hh: side)]),
        settle(side, tol=0.006, timeout=1.0),
        hold,
        dict(kind="call", fn=let_go),
    ]
    return phases, info


def check_hand_skewer(scene: FruitScene, h, info: dict) -> tuple[bool, str]:
    skewer = info["item"]
    if skewer in h.attached:
        return False, "nobody took it: still in your hand"
    touching = scene.finger_touch(skewer)
    up = scene.centre(skewer)[2] - scene.worktop_z()
    on_ok = scene.on(skewer) == info["before"]
    ok = touching and up > 0.06 and on_ok
    return ok, ("the robot holds it" if touching and up > 0.06 else f"the robot does not hold it ({up * 100:.0f} cm "
                "above the table)") + ("" if on_ok else "; pieces lost")  # fmt: skip


def plan_hand_piece_to_robot(scene: FruitScene, h, kind: str) -> tuple[list[dict], dict]:
    if kind not in KINDS:
        raise sk.SkillError(f"unknown fruit {kind}")
    held = scene_queries.held_skewer(scene, h)
    side = other(held[1]) if held else "r"
    if h.body.held[side] is not None:
        raise sk.SkillError(f"the {'left' if side == 'l' else 'right'} hand is not free")
    candidates = scene.bowl_pieces(kind)
    if not candidates:
        raise sk.SkillError(f"no {kind} left in its bowl")
    h.natural.prepare_bowl_hand(side)
    out_point = np.r_[HANDOVER_XY, scene.worktop_z() + PIECE_HANDOVER_UP_M + 0.016]
    options = []
    for n in candidates:
        for yaw in PICK_YAWS:
            point, R, closure, clearance, _ = grasp_search.choose_pinch(scene, h, side, n, PAD_ABOVE_M, yaws=(yaw,), absolute=True)
            if clearance < -0.002:
                continue
            miss, lean = grasp_search.ik_probe(h, side, point, R, closure)
            ok = grasp_search.natural_pose(miss, lean)
            if ok:
                miss2, lean2 = grasp_search.ik_probe(h, side, out_point, R, closure)
                ok = grasp_search.natural_pose(miss2, lean2)
                lean = max(abs(lean), abs(lean2))
            options.append((not ok, -round(clearance, 3), abs(lean), n, yaw))
    if not options:
        raise sk.SkillError(f"no pinch of a {kind}")
    options.sort()
    bad, _, _, piece, yaw = options[0]
    if bad:
        raise sk.SkillError(f"no natural pinch of a {kind} reaches the hand-over spot")
    info = dict(item=piece, kind=kind, hand=side, pick_yaw_deg=yaw)
    clear = [held[0], *scene.on(held[0])] if held else []
    phases = pick_plans.top_pick(scene, piece, side, info, pad_above=PAD_ABOVE_M, yaws=(yaw,), absolute=True,
                      clear_of=lambda hh: clear, name=f"the {kind}")  # fmt: skip
    grip_since = {}

    def out_there(hh):
        commanded, measured = hh.frame.world_point(hh.body.pinch(side)), grasp_search.measured_pinch(hh, side)
        offset = scene.centre(piece) - measured
        return np.r_[HANDOVER_XY, scene.worktop_z() + PIECE_HANDOVER_UP_M] - offset + (commanded - measured)

    def robot_has_it(hh):
        now = float(scene.data.time)
        if not scene.finger_touch(piece):
            grip_since.clear()
            return False
        return now - grip_since.setdefault("t", now) >= HANDOVER_GRIP_S

    def let_go(hh):
        if piece in hh.attached and robot_has_it(hh):
            hh.queue[:0] = [dict(kind="steps", name="let the robot have it",
                                 steps=[sk.grip(lambda h2: side, 1.0), sk.up(lambda h2: side, 0.05)])]  # fmt: skip

    put_down = lower_and_release(scene, piece, side, lambda hh: board_spot(scene), 0.006, lambda hh: [piece],
                                 "nobody took it: onto your board")  # fmt: skip
    phases += [
        dict(kind="steps", name="hold it out for the robot", steps=[goto(out_there, lambda hh: side)]),
        settle(side, tol=0.006, timeout=1.0),
        dict(kind="hold", name="hold it out for the robot", until=robot_has_it, timeout=HANDOVER_HOLD_S,
             on_timeout=put_down),
        dict(kind="call", fn=let_go),
    ]  # fmt: skip
    return phases, info


def check_hand_piece(scene: FruitScene, h, info: dict) -> tuple[bool, str]:
    piece = info["item"]
    if piece in h.attached:
        return False, f"{piece} is still in your hand"
    up = scene.centre(piece)[2] - scene.worktop_z()
    ok = scene.finger_touch(piece) and up > 0.05
    return ok, (
        "the robot holds it"
        if ok
        else (
            "nobody took it (put down on your board)" if scene.inside_xy(piece, BOARD) else "the robot does not hold it"
        )
    )


def plan_take_piece_from_robot(scene: FruitScene, h, kind: str | None) -> tuple[list[dict], dict]:
    offered = [p for p in scene.pieces if robot_offers(scene, p) and (not kind or scene.pieces[p] == kind)]
    if not offered:
        raise sk.SkillError("the robot holds no piece out")
    piece = offered[0]
    held = scene_queries.held_skewer(scene, h)
    side = other(held[1]) if held else "r"
    if h.body.held[side] is not None:
        raise sk.SkillError(f"the {'left' if side == 'l' else 'right'} hand is not free")
    info = dict(item=piece, kind=scene.pieces[piece], hand=side, from_robot=True)
    jaw = robot_jaw_axis(scene, piece)
    yaws = sorted(PUSH_YAW_RANGE_LIST, key=lambda y: abs(float(np.dot(yaw_rotation(y) @ [1.0, 0, 0], jaw))))
    phases = pick_plans.top_pick(
        scene,
        piece,
        side,
        info,
        pad_above=PAD_ABOVE_M,
        yaws=tuple(yaws[:1]),
        absolute=True,
        hover_m=HANDOFF_HOVER_M,
        lift_to=lambda hh: grasp_search.measured_pinch(hh, side)[2],
        name=f"the {info['kind']}",
    )
    phases = [p for p in phases if p["kind"] != "stance"]
    grip_at = next(i for i, p in enumerate(phases) if "pinch" in p.get("name", ""))

    def guard(step):
        def call(hh):
            if piece not in hh.attached and not robot_offers(scene, piece):
                raise sk.SkillError("the robot is no longer holding the piece out")
            return step(hh)

        return call

    for p in phases[:grip_at]:
        if p["kind"] == "steps":
            p["steps"] = [guard(st) for st in p["steps"]]
    phases = phases[: grip_at + 2]
    phases += [
        dict(kind="hold", name="wait for the robot to let go", until=lambda hh: not scene.finger_touch(piece),
             timeout=8.0, **release_required("the piece")),
    ]  # fmt: skip
    phases += lower_and_release(scene, piece, side, lambda hh: board_spot(scene), 0.006, lambda hh: [piece],
                                "onto your board")  # fmt: skip
    phases += [wait(0.5, "let it settle")]
    return phases, info


def robot_jaw_axis(scene: FruitScene, piece: str) -> np.ndarray:
    """Horizontal unit axis between the robot's finger contacts on the piece (x when it cannot tell)."""
    from cooke.robot.kitchen_robots import finger_owner

    m, d = scene.model, scene.data
    mine = set(scene.geoms(piece))
    pts = []
    for i in range(int(d.ncon)):
        g1, g2 = int(d.contact.geom1[i]), int(d.contact.geom2[i])
        for a, b in ((g1, g2), (g2, g1)):
            if a in mine and finger_owner((m.body(int(m.geom_bodyid[b])).name or "").lower()) is not None:
                pts.append(d.contact.pos[i].copy())
    if len(pts) < 2:
        return np.array([1.0, 0.0, 0.0])
    pts = np.asarray(pts)
    c = scene.centre(piece)
    rel = pts[:, :2] - c[:2]
    u, _, vt = np.linalg.svd(rel - rel.mean(0))
    axis = np.r_[vt[0], 0.0]
    return axis / max(np.linalg.norm(axis), 1e-9)


def check_take_piece(scene: FruitScene, h, info: dict) -> tuple[bool, str]:
    piece = info["item"]
    if piece in h.attached:
        return False, f"{piece} is still in your hand"
    on_board = scene.inside_xy(piece, BOARD) and scene.box(piece)[0][2] < scene.top(BOARD) + 0.02
    touching = scene.finger_touch(piece)
    ok = on_board and not touching
    return ok, f"{info['kind']} taken from the robot and " + ("put on your board" if on_board else "NOT on your board")


def check_skewer_piece(scene: FruitScene, h, info: dict) -> tuple[bool, str]:
    piece, skewer, kind = info["item"], info["skewer"], info["kind"]
    if piece in h.attached:
        return False, f"{piece} is still held"
    on = scene.on(skewer)
    want = [*info["before"], piece]
    ok = on == want
    if scene.pierced_by(piece) != skewer:
        return False, f"{kind} not on {skewer} (stick now: {', '.join(map(kind_of, on)) or 'empty'})"
    return ok, (f"{kind} on {skewer} at place {on.index(piece) + 1}" if ok else
                f"{kind} on {skewer} but the order is {', '.join(map(kind_of, on))}")  # fmt: skip


def free_hand_for(scene: FruitScene, h, bowl_y: float) -> str:
    """The hand that picks: the other hand when one holds a skewer; else by placement (the bowl on his left: the
    left hand), the sandwich person's either-arm rule."""
    held = scene_queries.held_skewer(scene, h)
    if held is not None:
        return other(held[1])
    return "l" if bowl_y > float(scene.data.xpos[scene.model.body("base").id][1]) + 0.05 else "r"


def plan_put_on_saucer(scene: FruitScene, h, kind: str) -> tuple[list[dict], dict]:
    if not scene.has_saucer():
        raise sk.SkillError("there is no hand-over saucer in this scene")
    if kind not in KINDS:
        raise sk.SkillError(f"unknown fruit {kind}")
    on = scene.saucer_pieces()
    if on:
        raise sk.SkillError(f"the saucer already holds a {scene.pieces[on[0]]}")
    candidates = scene.bowl_pieces(kind)
    if not candidates:
        raise sk.SkillError(f"no {kind} left in its bowl")
    side = free_hand_for(scene, h, float(scene.centre(scene.bowl(kind))[1]))
    if h.body.held[side] is not None:
        raise sk.SkillError(f"the {'left' if side == 'l' else 'right'} hand is not free")
    held = scene_queries.held_skewer(scene, h)
    h.natural.prepare_bowl_hand(side)
    spot = scene.saucer_spot()
    options = []
    for n in candidates:
        for yaw in PICK_YAWS if side == "r" else tuple(-y for y in PICK_YAWS):
            point, R, closure, clearance, _ = grasp_search.choose_pinch(scene, h, side, n, PAD_ABOVE_M, yaws=(yaw,), absolute=True)
            if clearance < -0.002:
                continue
            miss, lean = grasp_search.ik_probe(h, side, point, R, closure)
            ok = grasp_search.natural_pose(miss, lean)
            worst = abs(lean)
            if ok:
                for dz in (0.06, 0.02):
                    miss2, lean2 = grasp_search.ik_probe(h, side, spot + [0.0, 0.0, dz], R, closure)
                    ok = ok and grasp_search.natural_pose(miss2, lean2)
                    worst = max(worst, abs(lean2))
            options.append((not ok, -round(clearance, 3), worst, n, yaw))
    if not options:
        raise sk.SkillError(f"no pinch of a {kind}")
    options.sort()
    bad, _, _, piece, yaw = options[0]
    if bad:
        raise sk.SkillError(f"no natural pinch of a {kind} reaches the saucer")
    info = dict(item=piece, kind=kind, hand=side, pick_yaw_deg=yaw)
    if held:
        info["moving"] = [held[0], *scene.on(held[0])]
    clear = (lambda hh: [held[0], *scene.on(held[0])]) if held else ()
    phases = pick_plans.top_pick(scene, piece, side, info, pad_above=PAD_ABOVE_M, yaws=(yaw,), absolute=True, clear_of=clear,
                      name=f"the {kind}")  # fmt: skip
    phases[0:0] = lift_off_rest(scene, side, "lift the hand off the table")
    phases += [dict(kind="stance", point=lambda hh: scene.saucer_spot(), side=lambda hh: side,
                    max_step=sk.SKILL_MAX_STEP)]  # fmt: skip
    rim = lambda hh: scene.top(SAUCER) + SAUCER_HAND_CLEAR_M  # noqa: E731
    phases += lower_and_release(scene, piece, side, lambda hh: scene.saucer_spot(), SAUCER_GAP_M, lambda hh: [piece],
                                "onto the saucer", hand_floor=rim, recentre_low=True, info=info)  # fmt: skip
    if held:
        phases += [dict(kind="steps", name="hand back beside you",
                        steps=[goto(pick_plans.ready_point(scene, side, held[0]), lambda hh: side)]),
                   *rest_steps(scene, side, held[0])]  # fmt: skip
    else:
        phases += withdraw_steps(scene, side)
    phases += [wait(0.6, "let it settle")]
    return phases, info


def check_put_on_saucer(scene: FruitScene, h, info: dict) -> tuple[bool, str]:
    piece = info["item"]
    if piece in h.attached:
        return False, f"{piece} is still in your hand"
    ok = scene.on_saucer(piece) and still(scene, piece)
    off = np.linalg.norm(scene.centre(piece)[:2] - scene.saucer_spot()[:2])
    return ok, (f"{info['kind']} on the saucer ({off * 1000:.0f} mm from its middle)" if ok else
                f"{info['kind']} NOT on the saucer")  # fmt: skip


def plan_take_from_saucer(scene: FruitScene, h, skewer: str) -> tuple[list[dict], dict]:
    return plan_skewer_piece(scene, h, None, skewer, source="saucer")
