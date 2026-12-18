from __future__ import annotations

import itertools
import math
import time
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
from cooke.runtime import wall_clock
from cooke.human import human_skills as sk

from cooke.tasks.fruit_skewer import motion_settings
from cooke.tasks.fruit_skewer.motion_settings import (
    APPROACH_REACH_CHECK, APPROACH_ROUTE_SEARCH, ARM_CLEAR_M, ASSIST_THREAD_FINGERS, AWAY_NEAR_M,
    AWAY_SHIFT_M, PERSON_SKEWERS, FAR_EXTRA_YAWS, FAR_LEAN_MAX_DEG, FAR_TRY_LEAN_DEG,
    FRUIT_GRASP_TILT_DEG, GUARDED_SKEWER_CLEARANCE, HOLDER_CLEAR_M, KINDS, LINE_TOL_M, LINE_UP_M,
    LOW_REACH, MAX_SIGHTS, NATURAL_FAST_ALIGN, NATURAL_PACE, NEAR_M, PAD_ABOVE_M, PAIRED_ALIGNMENT,
    PAIRED_CENTRE, PAIRED_PIERCE, PICK_YAWS, PIERCE_KEEP_WRISTS, PIERCE_RETRY, PLAN_PROBE_ITERS,
    POSE_HOLDER_CLEAR_M, POSE_LINE_UP_PAUSE_S, PREALIGN_WRISTS, PUSH_FINE_STEP_M, PUSH_FINE_ZONE_M,
    PUSH_ON_STEPS, PUSH_ON_STEP_M, PUSH_STEP_M, PUSH_YAW_RANGE, RELEASE_OPEN_DELTA, SAUCER,
    SEATED_RELEASE, SKEWER_ORIENTATION, STATION_LOCAL, STATION_LOCAL_CLEAR_M, STATION_OVER_M,
    STEP_LIFT_M, THREAD_ADAPTIVE_HEIGHT, THREAD_LIFT_M, THREAD_POSITION_EXTENDED,
    THREAD_POSITION_SEARCH, THREAD_REACH_CHECK, THREAD_RETREAT_M, THREAD_ROLL_SEARCH,
    THREAD_TIP_DETOUR, THREAD_VIA_HIGH, TILT_TOL_DEG, TRAJECTORY_GUARD, TURN_ROUTE_SEARCH,
    WALK_FAR_LEAN_MAX_DEG, WALK_FA_CLEAR_M, WALK_FA_STEPS_M, WALK_PINCH_CLEAR_M, WALK_TRY_LEAN_DEG,
    WALK_TURNS_DEG,
)
from cooke.tasks.fruit_skewer import grasp_search
from cooke.tasks.fruit_skewer.grasp_search import (
    capture_insertion_wrists, carried_stick_clearance, diverse_grasp_choices, hold_above,
    holder_clearance, insertion_wrist_preparation, local_station_clearance, paired_alignment_targets,
    paired_tip_targets, park_vector, point_after_stance, preview_shifted_transfer,
    preview_thread_tip_detour, probe_rolled_thread_offsets, probe_thread_offsets, rolled_thread_frame,
    select_clear_shift, stance_reach_distance, station_carry_point, station_info, station_park,
    station_plan_budget_s, station_push_ok_any, station_turns, thread_lean_range,
    thread_position_offsets, thread_wrist_tolerance, tilt_between, walk_stance, wrap180, yaw_of,
    yaw_rotation,
)
from cooke.tasks.fruit_skewer import scene_queries
from cooke.tasks.fruit_skewer.scene_queries import (
    FruitScene, graze_allowed_body, other, station_bowl_gap_m, stick_coord,
)
from cooke.tasks.fruit_skewer import pick_plans
from cooke.tasks.fruit_skewer.pick_plans import (
    alignment_target, assisted_thread_fingers, forced_stance_phases, fruit_transit_height, goto,
    lift_off_rest, prepare_empty_return, rest_steps, seating_observation, settle,
    thread_wrist_rotation, turn_to_stick, wait,
)


def plan_skewer_piece(
    scene: FruitScene, h, kind: str | None, skewer: str, source: str = "bowl", clear_min: float | None = None
) -> tuple[list[dict], dict]:
    """SkewerPiece (``source`` "bowl": a piece of ``kind`` from its bowl) or TakePieceFromSaucer (``source``
    "saucer": the piece lying on the hand-over saucer, any kind). ``clear_min``: the least pinch clearance from the
    neighbouring pieces (WALK: when no pinch clears them by -2 mm, the plan is made again allowing WALK_PINCH_CLEAR_M)."""
    if clear_min is None:
        if not motion_settings.WALK:
            return plan_skewer_piece(scene, h, kind, skewer, source, clear_min=-0.002)
        try:
            return plan_skewer_piece(scene, h, kind, skewer, source, clear_min=-0.002)
        except sk.SkillError as exc:
            if "no natural pinch" not in str(exc) and "no pinch of a" not in str(exc):
                raise
        return plan_skewer_piece(scene, h, kind, skewer, source, clear_min=WALK_PINCH_CLEAR_M)
    held = scene_queries.held_skewer(scene, h)
    if held is None or held[0] != skewer:
        raise sk.SkillError(f"you do not hold {skewer}" + (f" (you hold {held[0]})" if held else ""))
    side = other(held[1])
    if h.body.held[side] is not None:
        raise sk.SkillError(f"the {'left' if side == 'l' else 'right'} hand is not free")
    pad_above = PAD_ABOVE_M
    bowl_relax = (max(0., .003 - station_bowl_gap_m())
                  if motion_settings.THREAD_STATION and motion_settings.NATURAL_PLAN and source == "bowl" else 0.)
    bowl_geom_ids = []

    def relaxed_bowls():
        """Keyword arguments for PinchClearance.gap (empty unless the station bowl-rim allowance is on)."""
        if bowl_relax <= 0:
            return {}
        if not bowl_geom_ids:
            m = scene.model
            bowl_geom_ids.extend(g for g in range(m.ngeom)
                                 if graze_allowed_body(scene, m.body(int(m.geom_bodyid[g])).name))
        return dict(relaxed=(set(bowl_geom_ids), bowl_relax))
    pinch_cache = {}
    box_cache = {}
    geometry_cache = {}
    pick_probe_count = 0
    best_pick_reach = None
    best_reachable_clearance = None
    stance_diagnostics = {}
    native_screen = None
    native_rejections = 0
    native_rejection_examples = {}
    approach_reach_rejections = 0
    approach_reach_examples = []

    def report_plan(stage, piece):
        callback = getattr(h, "fruit_plan_progress", None)
        if callback is not None:
            callback(stage=stage, piece=piece, probes=pick_probe_count)

    def note_native_rejection(item, phase, gap, detail=None):
        key = item, phase, (detail or {}).get("obstacle")
        if key not in native_rejection_examples and len(native_rejection_examples) < 32:
            native_rejection_examples[key] = dict(item=item, phase=phase, gap_mm=round(gap * 1000, 3),
                                                  geometry=detail)

    def note_pick(miss, lean, clearance, yaw, stance):
        nonlocal pick_probe_count, best_pick_reach, best_reachable_clearance
        if not motion_settings.NATURAL_PLAN:
            return
        pick_probe_count += 1
        row = dict(miss_mm=round(miss * 1000, 3), lean_deg=round(lean, 2),
                   clearance_mm=round(clearance * 1000, 3), yaw_deg=float(yaw),
                   stance=None if stance is None else np.asarray(stance).tolist())
        if best_pick_reach is None or row["miss_mm"] < best_pick_reach["miss_mm"]:
            best_pick_reach = row
        if miss < .004 and -8. < lean < WALK_FAR_LEAN_MAX_DEG:
            if best_reachable_clearance is None or row["clearance_mm"] > best_reachable_clearance["clearance_mm"]:
                best_reachable_clearance = row

    def choose(item, yaw, shift=None, tilt=None):
        if not motion_settings.NATURAL_PLAN:
            return grasp_search.choose_pinch(scene, h, side, item, pad_above, yaws=(yaw,), absolute=True)
        key = (item, float(yaw), shift, tilt)
        if key not in pinch_cache:
            if item not in geometry_cache:
                from cooke.kitchen.props import geom_points
                geometry_cache[item] = dict(points=geom_points(scene.model, scene.data, scene.geoms(item)),
                                            boxes=(grasp_search.neighbour_boxes(scene, item, skip_bowls=True) if bowl_relax > 0 else grasp_search.neighbour_boxes(scene, item)))
            pinch_cache[key] = grasp_search.choose_pinch(scene, h, side, item, pad_above, yaws=(yaw,), absolute=True,
                                            pinch_shift=shift, _geometry=geometry_cache[item], fruit_tilt_deg=tilt)
        return pinch_cache[key]
    if source == "saucer":
        if not scene.has_saucer():
            raise sk.SkillError("there is no hand-over saucer in this scene")
        candidates = [n for n in scene.saucer_pieces() if n not in h.attached and not scene.finger_touch(n)]
        if not candidates:
            raise sk.SkillError("no piece lies on the saucer")
        kind = scene.pieces[candidates[0]]
        candidates = candidates[:1]
        lift_over = SAUCER
    else:
        if kind not in KINDS:
            raise sk.SkillError(f"unknown fruit {kind}")
        candidates = scene.bowl_pieces(kind)
        if not candidates:
            raise sk.SkillError(f"no {kind} left in its bowl")
        if motion_settings.PICK_FIRST_NATURAL:
            base_xy = scene.data.xpos[scene.model.body("base").id][:2]
            candidates = sorted(candidates, key=lambda n: float(np.linalg.norm(scene.centre(n)[:2] - base_xy)))
        if motion_settings.GRASP_FIXES:
            screen_yaws = sorted({yaw + turn for yaw in (*PICK_YAWS, *FAR_EXTRA_YAWS)
                                  for turn in (-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0)})
            screened = {}
            for candidate in candidates:
                report_plan("ranking grasp geometry", candidate)
                screened[candidate] = max(
                    choose(candidate, yaw)[3]
                    for yaw in screen_yaws
                )
            candidates.sort(key=lambda n: -round(screened[n], 4))
        lift_over = scene.bowl(kind)
    before = scene.on(skewer)
    pick_yaws = tuple(np.arange(-90.0, 91.0, 15.0)) if motion_settings.NATURAL_PLAN else PICK_YAWS + FAR_EXTRA_YAWS

    def probe(*args, **kwargs):
        if motion_settings.NATURAL_PLAN:
            kwargs.setdefault("iters", PLAN_PROBE_ITERS)
        return grasp_search.ik_probe(*args, **kwargs, orientation_weight=SKEWER_ORIENTATION if motion_settings.NATURAL_REACH else 1.0)

    def reached_clearance(item, point, closure, arm, stance=None, desired_rotation=None):
        nonlocal native_screen, native_rejections, approach_reach_rejections
        if not motion_settings.NATURAL_REACH:
            return math.inf
        from cooke.human.bowl_pinch import signed_box_clearance
        R = arm["wrist_rotation"]
        p = arm["pinch"]
        if stance is not None:
            p = point_after_stance(h, p, stance)
            turn = float(stance[2] - h.natural.stance()[2])
            R = h.frame.world_rotation(Rotation.from_euler("z", turn).as_matrix() @ h.frame.rotation(R))
        grasp = h.natural.index_pinches[side]
        samples = np.concatenate([grasp.samples(c) - grasp.at(c)[0]
                                  for c in (closure, max(0.0, closure - 0.08))])
        cloud = samples @ R.T + p
        if item not in box_cache:
            box_cache[item] = (grasp_search.neighbour_boxes(scene, item, skip_bowls=True) if bowl_relax > 0 else grasp_search.neighbour_boxes(scene, item))
        lows, highs = box_cache[item]
        clearance = signed_box_clearance(np.concatenate([cloud + [0, 0, z] for z in (0, .04, .10, .20)]), lows, highs)
        if motion_settings.NATURAL_SELF_CLEARANCE and clearance >= clear_min and np.linalg.norm(p - point) < .0045:
            from cooke.tasks.fruit_skewer.grasp_clearance import PinchClearance

            if native_screen is None:
                native_screen = PinchClearance(scene, h, side)
            body_gap = native_screen.carried_body_gap([skewer, *before], arm["joints"], **park_kw())
            if body_gap < .001:
                native_rejections += 1
                note_native_rejection(item, "pickup body", body_gap)
                return min(clearance, clear_min - .001)
            poses = [(p, R), (np.asarray(point), R)]
            if desired_rotation is not None:
                poses.append((np.asarray(point), desired_rotation))
            transform = (np.eye(3), park_w) if parking else None
            if stance is not None:
                origin = point_after_stance(h, np.zeros(3), stance)
                turn = np.column_stack([point_after_stance(h, v, stance) - origin for v in np.eye(3)])
                transform = turn, origin + turn @ park_w
            heights = (0., .01) if motion_settings.NATURAL_LOW_TRANSIT else (0., .01, .04, .10, .20)
            gap, detail = math.inf, None
            for at, rotation in poses:
                for c in (closure, max(0., closure - .08)):
                    value = native_screen.gap(item, at, rotation, c, arm_joints=arm["joints"], **relaxed_bowls(),
                                               carried=[skewer, *before], carried_transform=transform, heights=heights)
                    if value < gap:
                        gap, detail = value, native_screen.last_gap_detail
            if gap < .003:
                native_rejections += 1
                note_native_rejection(item, "pickup hand", gap, detail)
                return min(clearance, clear_min - .001)
            if motion_settings.NATURAL_LOW_TRANSIT and desired_rotation is not None:
                top = fruit_transit_height(scene, item, math.inf)
                for fraction in (1., .5):
                    waypoint = np.asarray(point).copy()
                    waypoint[2] += fraction * (top - waypoint[2])
                    virtual, rotation = ((waypoint, desired_rotation) if stance is None
                                         else grasp_search.probe_from(h, side, waypoint, desired_rotation, stance))
                    for path_closure in (max(0., closure - .08), closure):
                        path_arm = {}
                        path_miss, path_lean = probe(h, side, virtual, rotation, path_closure, arm_out=path_arm)
                        if APPROACH_REACH_CHECK and path_miss >= .004:
                            approach_reach_rejections += 1
                            if len(approach_reach_examples) < 24:
                                approach_reach_examples.append(dict(
                                    item=item, height_fraction=fraction, closure=path_closure,
                                    miss_mm=round(path_miss * 1000, 3), lean_deg=round(path_lean, 3)))
                            return min(clearance, clear_min - .001)
                        path_p, path_r = path_arm["pinch"], path_arm["wrist_rotation"]
                        if transform is not None:
                            path_p = transform[0] @ path_p + transform[1]
                            path_r = transform[0] @ path_r
                        body_gap = native_screen.carried_body_gap([skewer, *before], path_arm["joints"], **park_kw())
                        path_gap = native_screen.gap(item, path_p, path_r, path_closure, **relaxed_bowls(),
                                                    arm_joints=path_arm["joints"], carried=[skewer, *before],
                                                    carried_transform=transform, heights=(0.,))
                        if body_gap < .001 or path_gap < .003:
                            native_rejections += 1
                            note_native_rejection(item, f"vertical {fraction:g} closure {path_closure:g}",
                                                  min(body_gap, path_gap),
                                                  native_screen.last_gap_detail if path_gap <= body_gap else None)
                            return min(clearance, clear_min - .001)
        return clearance

    station = motion_settings.THREAD_STATION and motion_settings.NATURAL_PLAN and source == "bowl"
    local_thread = motion_settings.THREAD_LOCAL and source == "bowl" and not station
    station_skips = 0
    plan_t0 = getattr(h, "fruit_plan_t0", None)
    parking = station and station_park() is not None
    park_w = park_vector(h) if parking else np.zeros(3)

    def park_kw():
        """Carried-skewer transform for checks made in the current body's frame while it is parked."""
        return dict(carried_transform=(np.eye(3), park_w)) if parking else {}

    def station_over_budget():
        """Station mode: one wall-clock budget for the whole action (all passes), not per candidate."""
        budget = station_plan_budget_s()
        return bool(
            station
            and budget
            and plan_t0 is not None
            and wall_clock.expired("fruit_station", time.monotonic() - plan_t0, budget, strict=True)
        )
    start_stance = np.asarray(h.natural.stance(), float).copy()

    h.natural.prepare_bowl_hand(side)
    pinch = h.natural.index_pinches[side]
    centre, axis, tip_end, back = scene.stick(skewer)
    stick_yaw = yaw_of(axis)
    near = thread_lean_range(h)
    thread_fits = {}
    thread_offset_trials = {}
    thread_roll_trials = {}
    thread_route_rejections = 0

    def thread_geometry(yaw, closure, piece, pickup_arm, stance, stick_axis):
        """Predict the carried fruit transform for either fixed or turned sticks."""
        rotation = grasp_search.pinch_rotation(pinch, closure, yaw_rotation(yaw) @ [1., 0., 0.])
        offset = np.array([0., 0., -.016])
        start = tip_end + .045
        if motion_settings.NATURAL_SELF_CLEARANCE and pickup_arm is not None and "wrist_rotation" in pickup_arm:
            fruit_point, fruit_channel = scene.plug_pose(piece)
            if stance is not None:
                origin = point_after_stance(h, np.zeros(3), stance)
                turn = np.column_stack([point_after_stance(h, v, stance) - origin for v in np.eye(3)])
                fruit_point = turn.T @ (fruit_point - origin)
                fruit_channel = turn.T @ fruit_channel
            picked_rotation = pickup_arm["wrist_rotation"]
            rotation, _ = thread_wrist_rotation(picked_rotation, pinch.at(closure)[1],
                                                fruit_channel, stick_axis, yaw)
            offset = rotation @ picked_rotation.T @ (fruit_point - pickup_arm["pinch"])
            start = tip_end + scene.half_len(piece) + LINE_UP_M
        return rotation, offset, start

    def thread_route_clear(piece, closure, pickup_arm, target, rotation,
                           carried_rotation=None, carried_translation=None):
        """Screen the fruit-hand turn against the carried stick in scratch IK."""
        nonlocal thread_route_rejections
        if TRAJECTORY_GUARD:
            return True
        if native_screen is None or pickup_arm is None or "wrist_rotation" not in pickup_arm:
            return True
        from scipy.spatial.transform import Slerp

        start = pickup_arm["pinch"].copy()
        start[2] = fruit_transit_height(scene, piece, scene.worktop_z() + hold_above() + .02)
        turns = Slerp([0., 1.], Rotation.from_matrix([pickup_arm["wrist_rotation"], rotation]))
        peer = held[1]
        original = h.body.engaged[peer].copy()
        prop_rotation = np.eye(3) if carried_rotation is None else carried_rotation
        prop_translation = np.zeros(3) if carried_translation is None else carried_translation
        forward = h.frame.world_rotation(h.body.T[:3, :3])[:, 0].copy()
        forward[2] = 0.
        forward /= max(float(np.linalg.norm(forward)), 1e-9)
        try:
            for distance in dict.fromkeys((0., 0. if station else motion_settings.THREAD_FORWARD_M)):
                shift = distance * forward
                h.body.engaged[peer] = h.frame.point(h.frame.world_point(original) + shift)
                for fraction in (.0, .25, .5, .75, 1.):
                    arm = {}
                    point = (1. - fraction) * start + fraction * (target + shift)
                    probe(h, side, point, turns(fraction).as_matrix(), closure, arm_out=arm)
                    gap = native_screen.carried_body_gap([skewer, *before], arm["joints"],
                                                         carried_transform=(prop_rotation, prop_translation + shift))
                    if gap < .001:
                        thread_route_rejections += 1
                        note_native_rejection(piece, f"thread turn {fraction:g}, forward {distance:g}", gap)
                        return False
            return True
        finally:
            h.body.engaged[peer] = original

    def thread_fit(yaw, closure, piece, pickup_arm=None, stance=None):
        """Cache both insertion endpoints while testing candidate body turns."""
        end = (pick_plans.slot_centre(scene, skewer, piece, grasp_search.measured_pinch(h, held[1]))
               if motion_settings.NATURAL_SELF_CLEARANCE else back + .08)
        rotation, offset, start = thread_geometry(yaw, closure, piece, pickup_arm, stance, axis)
        route_start = tuple(pickup_arm["pinch"]) if pickup_arm and "pinch" in pickup_arm else ()
        key = (float(yaw), float(closure), float(end), *rotation.ravel(), *offset, *route_start)
        if key not in thread_fits:
            selected_roll = 0.
            fits = [probe(h, side, centre + axis * at - offset, rotation, closure, insertion_probe=True)
                    for at in (start, end)]
            valid = all(grasp_search.natural_pose(m, lean, near) for m, lean in fits)
            if valid:
                valid = thread_route_clear(piece, closure, pickup_arm, centre + axis * start - offset, rotation)
            if (not valid and THREAD_ROLL_SEARCH and TRAJECTORY_GUARD
                    and motion_settings.NATURAL_SELF_CLEARANCE and native_screen is not None):
                trials = []
                for angle in (-15., 15., -30., 30., -45., 45.):
                    rolled, rolled_offset = rolled_thread_frame(rotation, offset, axis, angle)
                    checks, candidate_fits = [], []
                    good = True
                    for at in (start, end):
                        arm = {}
                        miss, lean = probe(h, side, centre + axis * at - rolled_offset, rolled, closure,
                                           arm_out=arm, insertion_probe=True)
                        wrist_error = math.degrees(Rotation.from_matrix(arm["wrist_rotation"] @ rolled.T).magnitude())
                        gap = native_screen.carried_body_gap([skewer, *before], arm["joints"])
                        good = (good and grasp_search.natural_pose(miss, lean, near) and wrist_error < thread_wrist_tolerance()
                                and arm.get("peer_miss", math.inf) < .004 and gap >= .001)
                        candidate_fits.append((miss, lean))
                        checks.append(dict(miss_mm=round(miss * 1000, 3), lean_deg=round(lean, 3),
                                           wrist_error_deg=round(wrist_error, 3), body_gap_mm=round(gap * 1000, 3)))
                    trials.append(dict(roll_deg=angle, valid=bool(good), endpoints=checks))
                    if good:
                        valid, fits, selected_roll = True, candidate_fits, angle
                        break
                thread_roll_trials[key] = trials
            if (not valid and THREAD_POSITION_SEARCH and TRAJECTORY_GUARD
                    and motion_settings.NATURAL_SELF_CLEARANCE and native_screen is not None):
                selected, trials = probe_thread_offsets(
                    h, scene, side, held, [centre + axis * at - offset for at in (start, end)],
                    rotation, closure, near, native_screen, probe)
                thread_offset_trials[key] = trials
                if selected is not None:
                    _, shift, shifted_fits = selected
                    valid = thread_route_clear(piece, closure, pickup_arm,
                                               centre + axis * start + shift - offset, rotation,
                                               carried_translation=shift)
                    if valid:
                        fits = shifted_fits
            if (not valid and THREAD_ROLL_SEARCH and THREAD_POSITION_SEARCH
                    and thread_roll_trials.get(key) and native_screen is not None):
                selected, combined = probe_rolled_thread_offsets(
                    h, scene, side, held, [centre + axis * at for at in (start, end)],
                    rotation, offset, axis, closure, near, native_screen, probe,
                    thread_roll_trials[key])
                thread_roll_trials[key].extend(combined)
                if selected is not None:
                    angle, rolled, rolled_offset, (_, shift, shifted_fits) = selected
                    valid = thread_route_clear(piece, closure, pickup_arm,
                                               centre + axis * start + shift - rolled_offset, rolled,
                                               carried_translation=shift)
                    if valid:
                        fits, selected_roll = shifted_fits, angle
            thread_fits[key] = (valid,
                                max(abs(lean) for _, lean in fits), fits, selected_roll)
        return thread_fits[key]

    def alternate_thread_pose(yaw, closure, stance, lean_range, piece, pickup_arm):
        """Scratch two-hand solves; the selected turn is executed after pickup.

        A clear pinch need not twist the fruit-holding wrist to match a fixed
        stick heading. Both hands must still reach, and the held stick's swept
        segment must clear the standing holder at the proposed stance.
        """
        pivot = grasp_search.measured_pinch(h, held[1])
        original = dict(h.natural.bowl_grasps)
        R_left = grasp_search.actual_wrist(h, held[1])
        left_closure = original[held[1]][1]
        try:
            for turn in ((-15., 15., -30., 30., -45., 45., -60., 60., -90., 90.) if not station
                         else [t for t in station_turns() if t]):
                safe = True
                for angle in np.linspace(0., turn, int(abs(turn) / 5) + 1):
                    rotate = yaw_rotation(angle)
                    ends = tuple(pivot + rotate @ (centre + axis * at - pivot) for at in (back, tip_end))
                    if stance is not None:
                        ends = tuple(point_after_stance(h, p, stance) for p in ends)
                    if holder_clearance(scene, ends, skewer) < WALK_FA_CLEAR_M:
                        safe = False
                        break
                if not safe:
                    continue
                rotate = yaw_rotation(turn)
                c, a = pivot + rotate @ (centre - pivot), rotate @ axis
                push = wrap180(yaw + turn)
                R_push, offset, start = thread_geometry(push, closure, piece, pickup_arm, stance, a)
                end = (pick_plans.slot_centre(scene, skewer, piece, pivot) if motion_settings.NATURAL_SELF_CLEARANCE else back + .08)
                h.natural.bowl_grasps[held[1]] = (h.frame.rotation(rotate @ R_left), left_closure)
                good, worst = True, 0.
                for at in (start, end):
                    arm = {}
                    miss, lean = probe(h, side, c + a * at - offset, R_push, closure, arm_out=arm,
                                       insertion_probe=True)
                    worst = max(worst, abs(lean))
                    good = (good and grasp_search.natural_pose(miss, lean, lean_range)
                            and arm.get("peer_miss", math.inf) < .004
                            and arm.get("peer_turn_error_deg", math.inf) < thread_wrist_tolerance())
                    if good and native_screen is not None:
                        good = native_screen.carried_body_gap(
                            [skewer, *before], arm["joints"],
                            carried_transform=(rotate, pivot - rotate @ pivot)) >= .001
                    if not good:
                        break
                if good:
                    good = thread_route_clear(piece, closure, pickup_arm, c + a * start - offset, R_push,
                                              carried_rotation=rotate,
                                              carried_translation=pivot - rotate @ pivot)
                if good:
                    return turn, push, worst
        finally:
            h.natural.bowl_grasps = original
        return None

    def stance_candidates(item):
        sign = grasp_search.toward_sign(h, scene.centre(item))
        stances = [(grasp_search.stance_goal(h, sign * turn, sign * lat), lat, turn, sign * turn)
                   for lat, turn in itertools.product(motion_settings.FAR_STEPS_M, motion_settings.FAR_TURNS_DEG)]  # fmt: skip
        if motion_settings.WALK and motion_settings.NATURAL_CLOSE_STANCE:
            home_s = np.asarray(h.natural.home, float)
            forward = np.array([math.cos(home_s[2]), math.sin(home_s[2])])
            stances += [(np.r_[g[:2] + distance * forward, g[2:]],
                         float(np.linalg.norm(g[:2] + distance * forward - home_s[:2])), turn, turned)
                        for g, _, turn, turned in list(stances)
                        for distance in (.025, .05, .075)]
        if motion_settings.WALK:
            home_s = np.asarray(h.natural.home, float)
            for turn in ((0.0, -10.0, 10.0, -20.0, 20.0, -30.0, 30.0) if motion_settings.NATURAL_PLAN else WALK_TURNS_DEG):
                g = walk_stance(h, h.frame.point(scene.centre(item)), side, snap=False, turn_deg=turn)
                if g is not None:
                    stances.append((g, float(np.linalg.norm(g[:2] - home_s[:2])), turn,
                                    math.degrees(float(g[2] - home_s[2]))))  # fmt: skip
                    if grasp_search.walk_fore_aft(scene):
                        fwd_h = np.array([math.cos(home_s[2]), math.sin(home_s[2])])
                        for d in WALK_FA_STEPS_M:
                            g2 = np.r_[g[:2] + d * fwd_h, g[2:]]
                            stances.append((g2, float(np.linalg.norm(g2[:2] - home_s[:2])), turn,
                                            math.degrees(float(g2[2] - home_s[2]))))  # fmt: skip
        if motion_settings.NATURAL_PLAN and motion_settings.NATURAL_CLOSE_STANCE:
            target_h = h.frame.point(scene.centre(item))
            stances.sort(key=lambda entry: stance_reach_distance(entry[0], target_h, side))
        return stances

    options = []
    low_ok = {}
    deadline = (time.monotonic() + motion_settings.PLAN_DEADLINE_S) if motion_settings.PLAN_DEADLINE_S else None
    searched_candidates = []
    for n in candidates:
        report_plan("searching pickup and insertion poses", n)
        if motion_settings.NATURAL_PLAN:
            deadline = (time.monotonic() + motion_settings.PLAN_DEADLINE_S) if motion_settings.PLAN_DEADLINE_S else None
        if (
            motion_settings.NATURAL_REACH
            and deadline is not None
            and wall_clock.expired("fruit_reach", time.monotonic(), deadline + motion_settings.PLAN_DEADLINE_S, strict=True)
        ):
            break
        if station_over_budget():
            break
        if (
            deadline is not None
            and wall_clock.expired("fruit_deadline", time.monotonic(), deadline, strict=True)
            and options
        ):
            break
        if motion_settings.PICK_FIRST_NATURAL and any(not o[0] and o[1] == 0.0 for o in options):
            break
        searched_candidates.append(n)
        _, chan = scene.plug_pose(n)
        sign = grasp_search.toward_sign(h, scene.centre(n))
        far_needed = {}
        far = None
        stances_for_piece = stance_candidates(n) if motion_settings.NATURAL_PLAN else None
        if motion_settings.NATURAL_PLAN and motion_settings.NATURAL_CLOSE_STANCE:
            target_h = h.frame.point(scene.centre(n))
            stance_diagnostics[n] = [dict(stance=g[0].tolist(), allowed=bool(h.natural.stance_ok(g[0])),
                                          reach_m=round(stance_reach_distance(g[0], target_h, side), 4))
                                     for g in stances_for_piece]
        viable_turns = ({0., *(g[3] for g in stances_for_piece if h.natural.stance_ok(g[0]))}
                        if motion_settings.NATURAL_PLAN else {0.})
        offsets = tuple(itertools.product((0., -.006, .006), repeat=2)) if motion_settings.NATURAL_GRASP_SEARCH else (None,)
        tilts = (tuple(dict.fromkeys((FRUIT_GRASP_TILT_DEG, 0., 20., 35., 50.)))
                 if motion_settings.NATURAL_PITCH_SEARCH else (FRUIT_GRASP_TILT_DEG,))
        yaw_choices = list(itertools.product(pick_yaws, offsets, tilts))
        if motion_settings.NATURAL_PLAN:
            yaw_clearances = {choice: max(choose(n, choice[0] + turn, choice[1], choice[2])[3]
                                          for turn in viable_turns) for choice in yaw_choices}
            yaw_choices = diverse_grasp_choices(yaw_choices, yaw_clearances)
        for yaw_rel, grasp_shift, tilt in yaw_choices:
            report_plan("checking wrist and stance candidates", n)
            if motion_settings.NATURAL_PLAN and yaw_clearances[(yaw_rel, grasp_shift, tilt)] < clear_min - 1e-9:
                continue
            if (
                motion_settings.NATURAL_REACH
                and deadline is not None
                and wall_clock.expired("fruit_reach", time.monotonic(), deadline + motion_settings.PLAN_DEADLINE_S, strict=True)
            ):
                break
            if station_over_budget():
                break
            if not motion_settings.NATURAL_PLAN and yaw_rel in FAR_EXTRA_YAWS and not far_needed.get(n):
                continue
            far = None
            point, R, closure, clearance, _ = choose(n, yaw_rel, grasp_shift, tilt)
            yaw = yaw_rel
            home_station_ok = not station or station_push_ok_any(stick_yaw - (yaw_of(chan) - yaw_rel))
            arm = {}
            probe_closure = max(0.0, closure - 0.08) if motion_settings.NATURAL_PLAN else closure
            miss, lean = probe(h, side, point, R, probe_closure, arm_out=arm)
            clearance = min(clearance, reached_clearance(n, point, closure, arm, desired_rotation=R))
            note_pick(miss, lean, clearance, yaw, None)
            goal = None
            arm_clear = grasp_search.forearm_clearance(scene, skewer, arm["forearm"]) if before else math.inf
            if motion_settings.POSE and holder_clearance(scene, arm["forearm"], skewer) < POSE_HOLDER_CLEAR_M:
                arm_clear = min(arm_clear, -1.0)
            home_ok = (grasp_search.natural_pose(miss, lean) and yaw_rel not in FAR_EXTRA_YAWS and arm_clear >= ARM_CLEAR_M
                       and home_station_ok)
            if motion_settings.NATURAL_REACH:
                home_ok = home_ok and clearance >= clear_min
            home_thread_ok = (not motion_settings.NATURAL_PLAN or not home_ok or
                              thread_fit(wrap180(stick_yaw - (yaw_of(chan) - yaw)), closure, n, arm)[0])
            if not home_ok or not home_thread_ok or lean > (WALK_TRY_LEAN_DEG if motion_settings.WALK else FAR_TRY_LEAN_DEG):
                far_needed[n] = True
                found = None
                stances = stances_for_piece if motion_settings.NATURAL_PLAN else stance_candidates(n)
                fa = grasp_search.walk_fore_aft(scene)
                stance_probes = 0
                for g, lat, turn, turned in stances:
                    if deadline is not None and wall_clock.expired(
                        "fruit_reach", time.monotonic(), deadline + motion_settings.PLAN_DEADLINE_S, strict=True
                    ):
                        break
                    if station_over_budget():
                        break
                    if not h.natural.stance_ok(g):
                        continue
                    y_abs = yaw_rel + turned
                    if station and not station_push_ok_any(stick_yaw - (yaw_of(chan) - y_abs)):
                        station_skips += 1
                        continue
                    if not motion_settings.NATURAL_PLAN and not PUSH_YAW_RANGE[0] <= wrap180(stick_yaw - (yaw_of(chan) - y_abs)) <= PUSH_YAW_RANGE[1]:
                        continue
                    pt, Rw, cl, clr, _ = choose(n, y_abs, grasp_shift, tilt)
                    if motion_settings.GRASP_FIXES and clr < clear_min:
                        continue
                    if motion_settings.NATURAL_PLAN and motion_settings.NATURAL_CLOSE_STANCE and stance_probes >= 8:
                        break
                    stance_probes += 1
                    p2, R2 = grasp_search.probe_from(h, side, pt, Rw, g)
                    arm2 = {}
                    m2, l2 = probe(h, side, p2, R2, max(0.0, cl - .08) if motion_settings.NATURAL_PLAN else cl, arm_out=arm2)
                    clr = min(clr, reached_clearance(n, pt, cl, arm2, g, desired_rotation=Rw))
                    note_pick(m2, l2, clr, y_abs, g)
                    if motion_settings.NATURAL_REACH and clr < clear_min:
                        continue
                    clear2 = grasp_search.forearm_clearance(scene, skewer, arm2["forearm"], STEP_LIFT_M) if before else math.inf
                    if clear2 < ARM_CLEAR_M:
                        continue
                    low_ok[(n, y_abs, tuple(np.round(g, 4)))] = (
                        grasp_search.low_reach_clearance(scene, skewer, arm2["forearm"]) >= ARM_CLEAR_M
                    )
                    if motion_settings.NATURAL_SELF_CLEARANCE and not parking and not low_ok[(n, y_abs, tuple(np.round(g, 4)))]:
                        continue
                    cost = abs(l2) + 10.0 * lat + 0.05 * turn
                    if fa:
                        forearm_world = (tuple(point_after_stance(h, p, g) for p in arm2["forearm"])
                                         if motion_settings.GRASP_FIXES else arm2["forearm"])
                        hold_clear = holder_clearance(scene, forearm_world, skewer)
                        stick_clear = carried_stick_clearance(scene, h, skewer, g) if before or skewer else math.inf
                        if min(hold_clear, stick_clear) < WALK_FA_CLEAR_M:
                            continue
                        cost += 20.0 * max(0.0, 0.12 - min(hold_clear, stick_clear))
                    lean_max = WALK_FAR_LEAN_MAX_DEG if motion_settings.WALK else FAR_LEAN_MAX_DEG
                    if m2 < 0.004 and -8.0 < l2 < lean_max and (found is None or cost < found[9]):
                        if motion_settings.NATURAL_PLAN:
                            proposed_push = wrap180(stick_yaw - (yaw_of(chan) - y_abs))
                            if not thread_fit(proposed_push, cl, n, arm2, g)[0]:
                                if (not motion_settings.NATURAL_BIMANUAL or
                                        alternate_thread_pose(proposed_push, cl, g, near, n, arm2) is None):
                                    continue
                        found = (g, y_abs, pt, Rw, cl, clr, m2, l2, clear2, cost, arm2)
                        if motion_settings.NATURAL_PLAN:
                            break
                if found is not None:
                    goal, yaw, point, R, closure, clearance, miss, lean, arm_clear, far, arm = found
                elif not home_ok:
                    options.append((True, 999.0, 0.0, 99.0, n, yaw_rel, 0.0, None, arm_clear, 0.0, grasp_shift, tilt, 0.))
                    continue
            push_yaw = wrap180(stick_yaw - (yaw_of(chan) - yaw))
            if (not motion_settings.NATURAL_PLAN and not PUSH_YAW_RANGE[0] <= push_yaw <= PUSH_YAW_RANGE[1]) or clearance < clear_min:
                continue
            worst = abs(lean)
            ok = grasp_search.natural_pose(miss, lean)
            grasp_ok = ok
            thread_turn_deg = 0.0
            thread_roll_deg = 0.0
            near = thread_lean_range(h)
            if ok and motion_settings.NATURAL_PLAN:
                ok, thread_lean, _, thread_roll_deg = thread_fit(push_yaw, closure, n, arm, goal)
                worst = max(worst, thread_lean)
            elif ok:
                R_push = grasp_search.pinch_rotation(pinch, closure, yaw_rotation(push_yaw) @ [1.0, 0.0, 0.0])
                above = np.array([0.0, 0.0, 0.016])
                for s_at in (tip_end + 0.045, back + 0.08):
                    miss, lean = probe(h, side, centre + axis * s_at + above, R_push, closure)
                    worst = max(worst, abs(lean))
                    near = thread_lean_range(h)
                    ok = ok and grasp_search.natural_pose(miss, lean, near)
            if motion_settings.NATURAL_BIMANUAL and grasp_ok and not ok:
                alternate = alternate_thread_pose(push_yaw, closure, goal, near, n, arm)
                if alternate is not None:
                    thread_turn_deg, push_yaw, thread_lean = alternate
                    worst, ok = max(worst, thread_lean), True
            options.append((not ok, 0.0 if far is None else far, -round(clearance, 3), worst, n, yaw, push_yaw,
                            goal, arm_clear, thread_turn_deg, grasp_shift, tilt, thread_roll_deg))  # fmt: skip
            if motion_settings.NATURAL_PLAN and ok:
                break
        if motion_settings.NATURAL_PLAN and any(not option[0] for option in options):
            break
    if motion_settings.NATURAL_PLAN:
        diagnostics = dict(kind=kind, candidates=candidates, searched_candidates=searched_candidates, clear_min_m=clear_min,
                           thread_poses=len(thread_fits),
                           feasible_thread_poses=sum(v[0] for v in thread_fits.values()),
                           thread_probe_results=[dict(yaw_deg=key[0], closure=key[1], slot_m=key[2],
                                                      position_trials=thread_offset_trials.get(key, []),
                                                      roll_trials=thread_roll_trials.get(key, []),
                                                      fits=[dict(miss_mm=round(m * 1000, 3), lean_deg=round(lean, 2))
                                                            for m, lean in value[2]])
                                                 for key, value in list(thread_fits.items())[:24]],
                           options=len(options), feasible_options=sum(not o[0] for o in options),
                           pick_probes=pick_probe_count, best_pick_reach=best_pick_reach,
                           best_reachable_clearance=best_reachable_clearance,
                           stance_candidates=stance_diagnostics, native_grasp_rejections=native_rejections,
                           thread_route_rejections=thread_route_rejections,
                           native_rejection_examples=list(native_rejection_examples.values()),
                           approach_reach_rejections=approach_reach_rejections,
                           approach_reach_examples=approach_reach_examples,
                           station_push_skips=station_skips if station else None)
        getattr(h, "fruit_plan_diagnostics", []).append(diagnostics)
    if not options:
        raise sk.SkillError(f"no pinch of a {kind} that the hand can turn onto the stick")
    options.sort(key=lambda o: o[:4])
    bad, far_cost, _, _, piece, pick_yaw, push_yaw, far_goal, arm_clear, thread_turn_deg, grasp_shift, pick_tilt, thread_roll_deg = options[0]
    step_first = far_goal is not None
    if bad:
        raise sk.SkillError(f"no natural pinch of a {kind} reaches and turns onto the stick (best: {piece} at "
                            f"{pick_yaw:+.0f} deg)")  # fmt: skip
    info = dict(
        item=piece,
        kind=kind,
        skewer=skewer,
        hand=side,
        before=before,
        moving=[skewer, *before],
        pick_yaw_deg=pick_yaw,
        push_yaw_deg=round(push_yaw, 1),
        thread_turn_deg=thread_turn_deg,
        thread_roll_deg=thread_roll_deg,
        pinch_shift=grasp_shift,
        grasp_tilt_deg=pick_tilt,
        source=source,
        thread_local=local_thread,
        thread_station=station_info() if station else None,
        grasp_fixes=motion_settings.GRASP_FIXES,
        pinch_pad_above_m=pad_above,
        start_stance=start_stance.tolist(),
        side_step=bool(step_first),
        thread_lean_limit_deg=thread_lean_range(h)[1],
        arm_clear_m=None if not math.isfinite(arm_clear) else round(float(arm_clear), 3),
        far_stance=None if far_goal is None else dict(turn_deg=round(math.degrees(float(far_goal[2] -
                                                      h.natural.home[2])), 1),
                                                      step_m=round(float(np.linalg.norm(far_goal[:2] -
                                                                   np.asarray(h.natural.home[:2]))), 3)),
    )  # fmt: skip
    if native_screen is not None:
        grasp_point, grasp_rotation, grasp_closure, _, _ = choose(piece, pick_yaw, grasp_shift, pick_tilt)
        info["planned_grasp_point_world"] = grasp_point.tolist()
        info["planned_grasp_rotation_world"] = grasp_rotation.tolist()
        info["grasp_native_min_required_gap_mm"] = 3.0
    phases = pick_plans.top_pick(scene, piece, side, info, pad_above=pad_above, yaws=(pick_yaw,), absolute=True,
                      pinch_shift=grasp_shift, fruit_tilt_deg=pick_tilt,
                      clear_of=lambda hh: [skewer, *scene.on(skewer)],
                      lift_to=lambda hh: max(scene.worktop_z() + hold_above() + 0.02,
                                             scene.top(lift_over) + 0.10), name=f"the {kind}")  # fmt: skip
    if motion_settings.NATURAL_PLAN:
        phases = [phase for phase in phases if phase["kind"] != "stance"]
    phases[0:0] = lift_off_rest(scene, side, "lift the hand off the table")
    if step_first:
        lift_m = {}

        def lift_skewer(hh):
            here = hh.frame.world_point(hh.body.pinch(held[1]))
            if parking:
                lift_m.setdefault("v", park_w.copy())
                info["skewer_parked"] = lift_m["v"].tolist()
                return here + lift_m["v"]
            rise = STEP_LIFT_M
            if motion_settings.POSE:
                tops = [scene.top(n) for n in PERSON_SKEWERS if n != skewer and scene_queries.in_holder(scene, n) is not None]
                rise = max([rise, *[t + HOLDER_CLEAR_M - here[2] for t in tops]])
            lift_m.setdefault("m", rise)
            return here + np.array([0.0, 0.0, lift_m["m"]])

        def lower_skewer(hh):
            """Back down by the lift once he has turned back (the lift is for the turns and the reach; until
            then the whole line-up and push ran with the skewer hand at his shoulder, and the serve after it)."""
            if parking:
                return hh.frame.world_point(hh.body.pinch(held[1])) - lift_m.get("v", park_w)
            return hh.frame.world_point(hh.body.pinch(held[1])) - np.array([0.0, 0.0, lift_m.get("m", STEP_LIFT_M)])

        low = (LOW_REACH or motion_settings.NATURAL_SELF_CLEARANCE) and not parking and low_ok.get(
            (piece, pick_yaw, tuple(np.round(far_goal, 4))), False)
        info["low_reach"] = bool(low)

        def lower():
            return [dict(kind="steps", name="lower the skewer again", steps=[goto(lower_skewer, lambda hh: held[1])]),
                    settle(held[1], timeout=1.0)]  # fmt: skip

        def lift():
            return [dict(kind="steps", name="lift the skewer before turning",
                         steps=[goto(lift_skewer, lambda hh: held[1])]), settle(held[1], timeout=1.0)]  # fmt: skip

        phases = [p for p in phases if p["kind"] != "stance"]
        up = next(i for i, p in enumerate(phases) if p.get("name", "").endswith("straight up")) + 1
        if local_thread:
            phases[up:up] = [] if low else lower()
        else:
            carry_in = ([dict(kind="steps", name="bring the fruit in before stepping back",
                              steps=[goto(lambda hh: station_carry_point(hh, scene, side), lambda hh: side)]),
                         settle(side, tol=.01, timeout=1.)] if station else [])
            local_clear = (local_station_clearance(scene, h, skewer, far_goal)
                           if station and STATION_LOCAL else None)
            info["station_local_clearance_m"] = None if local_clear is None else round(local_clear, 4)
            info["station_local"] = bool(local_clear is not None and local_clear >= STATION_LOCAL_CLEAR_M)
            if info["station_local"]:
                phases[up:up] = [] if low else lower()
            else:
                phases[up:up] = (
                    (lift() if low else [])
                    + carry_in
                    + forced_stance_phases(
                        scene, lambda hh: np.asarray(hh.natural.home, float).copy(), side, "turn back to your board"
                    )
                    + lower()
                )
        phases[0:0] = [*lift_off_rest(scene, side, "lift the hand off the table before turning"), *lift(),
                       *forced_stance_phases(scene, lambda hh: far_goal, side, "turn toward the bowl"),
                       *(lower() if low else [])]  # fmt: skip
    elif motion_settings.WALK and source == "bowl":
        sside = held[1]
        pinch_now = h.frame.world_point(h.body.pinch(sside))
        if parking or (not GUARDED_SKEWER_CLEARANCE
                       and float(np.linalg.norm(scene.centre(piece)[:2] - pinch_now[:2])) < AWAY_NEAR_M):
            home_yaw = float(h.natural.home[2])
            fwd_w = h.frame.world_rotation(Rotation.from_euler("z", home_yaw).as_matrix())[:, 0]
            fwd_w = np.r_[fwd_w[:2], 0.0] / max(float(np.linalg.norm(fwd_w[:2])), 1e-9)
            left_w = np.array([-fwd_w[1], fwd_w[0], 0.0])
            shift = (-AWAY_SHIFT_M[0] * fwd_w + (AWAY_SHIFT_M[1] if sside == "l" else -AWAY_SHIFT_M[1]) * left_w
                     + np.array([0.0, 0.0, AWAY_SHIFT_M[2]]))  # fmt: skip
            if parking:
                shift = park_w.copy()
                info["skewer_parked"] = shift.tolist()
            info["skewer_away"] = True

            kept = {}

            def skewer_to(hh, sign):
                kept.setdefault("R", hh.frame.world_rotation(hh.natural.bowl_grasps[sside][0]))
                grasp_search.set_grasp(hh, sside, kept["R"], hh.natural.bowl_grasps[sside][1])
                return hh.frame.world_point(hh.body.pinch(sside)) + sign * shift

            def away(name, sign):
                return [dict(kind="steps", name=name, steps=[goto(lambda hh: skewer_to(hh, sign), lambda hh: sside)]),
                        settle(sside, timeout=1.0)]  # fmt: skip

            up = next(i for i, p in enumerate(phases) if p.get("name", "").endswith("straight up")) + 1
            phases[up:up] = away("the skewer back in front of you", -1.0)
            phases[0:0] = (
                (lift_off_rest(scene, side, "clear the free hand before moving the skewer")
                 if motion_settings.NATURAL_REACH else [])
                + ([dict(kind="steps", name="keep the free hand in front of the body",
                         steps=[goto(pick_plans.ready_point(scene, side, skewer, ahead_m=.30), lambda hh: side)]),
                    settle(side, tol=.006, timeout=.8)] if motion_settings.NATURAL_SELF_CLEARANCE and not parking else [])
                + away("hold the skewer out of the way", 1.0)
            )
    if APPROACH_ROUTE_SEARCH:
        up = next(i for i, p in enumerate(phases) if p.get("name", "").endswith("straight up")) + 1
        phases[up:up] = [
            dict(kind="steps", name="restore the skewer after reaching",
                 steps=[goto(lambda hh: getattr(hh, "fruit_approach_restore", None), lambda hh: held[1])]),
            settle(held[1], tol=.006, timeout=1.),
            dict(kind="call", fn=lambda hh: setattr(hh, "fruit_approach_restore", None)),
        ]
    state = {}

    def hand_target_for(hh, piece_goal):
        """The commanded pinch that brings the piece's channel centre to ``piece_goal`` (the measured offset between
        the commanded pinch and the piece, so the drives' steady error is taken out)."""
        commanded = hh.frame.world_point(hh.body.pinch(side))
        return commanded + (np.asarray(piece_goal) - scene.plug_pose(piece)[0])

    def goal(gap):
        centre, axis, tip_end, _ = scene.stick(skewer)
        return centre + axis * (tip_end + scene.half_len(piece) + gap)

    def turn_and_bring(hh):
        """One move (its length from the travel, so the wrist turns smoothly on the way): turn the piece's channel
        along the stick and bring it LINE_UP_M in front of the tip. The piece's offset from the pinch turns with the
        hand; the drives' steady error (commanded - measured pinch) is kept."""
        detour = state.get("thread_tip_detour")
        if detour is not None:
            grasp_search.set_grasp(hh, side, detour["rotation"], hh.natural.bowl_grasps[side][1])
            return detour["points"][1].copy()
        R_was = grasp_search.actual_wrist(hh, side)
        thread_stance = np.asarray(hh.natural.stance(), float)
        info["thread_stance"] = thread_stance.tolist()
        turn_hint = math.degrees(float(thread_stance[2] - start_stance[2])) if local_thread else 0.0
        R, turn_deg = turn_to_stick(scene, hh, side, piece, skewer, wrap180(push_yaw + turn_hint), thread_roll_deg)
        grasp_search.set_grasp(hh, side, R, hh.natural.bowl_grasps[side][1])
        measured = grasp_search.measured_pinch(hh, side)
        turn_R = (R @ R_was.T) if motion_settings.POSE else yaw_rotation(turn_deg)
        offset = turn_R @ (scene.plug_pose(piece)[0] - measured)
        commanded = hh.frame.world_point(hh.body.pinch(side))
        target = goal(LINE_UP_M) - offset + (commanded - measured)
        if THREAD_VIA_HIGH or THREAD_ADAPTIVE_HEIGHT:
            target[2] += state.get("thread_height", THREAD_LIFT_M if THREAD_VIA_HIGH else 0.)
        return target

    def align_skewer(hh):
        """The skewer hand turns the stick onto the piece's measured channel (a person tilts the skewer to meet the
        fruit), composed onto its measured wrist; its pinch on the handle stays where it is."""
        _, chan = scene.plug_pose(piece)
        _, axis, _, _ = scene.stick(skewer)
        tilt = tilt_between(chan, axis)
        state.setdefault("trace", []).append(dict(align_tilt_deg=round(tilt, 1)))
        if tilt < TILT_TOL_DEG:
            return None
        target = chan if float(chan @ axis) > 0 else -chan
        fix = Rotation.align_vectors([target], [axis])[0].as_matrix()
        sside = held[1]
        grasp_search.set_grasp(hh, sside, fix @ grasp_search.actual_wrist(hh, sside), hh.natural.bowl_grasps[sside][1])
        return hh.frame.world_point(hh.body.pinch(sside))

    def bring(hh):
        return hand_target_for(hh, goal(LINE_UP_M))

    def ready_for_tip():
        centre, chan = scene.plug_pose(piece)
        _, axis, _, _ = scene.stick(skewer)
        gap = NEAR_M + float((centre - goal(NEAR_M)) @ axis)
        return (stick_coord(scene, skewer, centre)[1] < LINE_TOL_M
                and tilt_between(chan, axis) < TILT_TOL_DEG and .002 <= gap <= .030)

    def sight(gap):
        def step(hh):
            if NATURAL_FAST_ALIGN and gap == NEAR_M and ready_for_tip():
                return None
            centre, chan = scene.plug_pose(piece)
            _, axis, _, _ = scene.stick(skewer)
            err = goal(gap) - centre
            lateral = stick_coord(scene, skewer, centre)[1]
            state.setdefault("trace", []).append(dict(gap_mm=round(gap * 1000), lateral_mm=round(lateral * 1000, 2),
                                                      tilt_deg=round(tilt_between(chan, axis), 1)))  # fmt: skip
            if lateral < LINE_TOL_M and abs(float(err @ axis)) < 0.003:
                return None
            return hh.frame.world_point(hh.body.pinch(side)) + err * (0.6 if motion_settings.NATURAL_REACH and gap == NEAR_M else 1.0)

        return goto(alignment_target(scene, piece, skewer, step), lambda hh: side)

    def lined_up(hh):
        centre, chan = scene.plug_pose(piece)
        _, axis, _, _ = scene.stick(skewer)
        lateral = stick_coord(scene, skewer, centre)[1]
        tilt = tilt_between(chan, axis)
        info.update(lined_up_mm=round(lateral * 1000, 2), tilt_deg=round(tilt, 1), sight_trace=state.get("trace"),
                    paired_alignment_trace=state.get("paired_alignment"))
        if lateral > 0.003:
            raise sk.SkillError(f"could not line the {kind} up with the tip ({lateral * 1000:.1f} mm off)")

    def align_both_hands(hh):
        if scene.pierced_by(piece) == skewer:
            return None
        centre, _ = scene.plug_pose(piece)
        error = goal(NEAR_M) - centre
        distance = float(np.linalg.norm(error))
        state.setdefault("paired_alignment", []).append(dict(
            error_mm=round(distance * 1000, 3),
            lateral_mm=round(stick_coord(scene, skewer, centre)[1] * 1000, 3)))
        if distance < LINE_TOL_M:
            return None
        return paired_alignment_targets(hh, side, error, state.setdefault("paired_targets", {}))

    def bring_tip_to_piece(hh):
        """Share a small alignment correction between the two hands."""
        if NATURAL_FAST_ALIGN and ready_for_tip():
            return None
        centre, _ = scene.plug_pose(piece)
        err = centre - goal(NEAR_M)
        distance = float(np.linalg.norm(err))
        if distance < LINE_TOL_M:
            return None
        delta = err * min(0.6, 0.02 / max(distance, 1e-9))
        return hh.frame.world_point(hh.body.pinch(held[1])) + delta

    def push_step(hh):
        if scene.pierced_by(piece) == skewer:
            return None
        _, axis, _, _ = scene.stick(skewer)
        return hh.frame.world_point(hh.body.pinch(side)) - axis * PUSH_STEP_M

    def advance_tip(hh):
        if scene.pierced_by(piece) == skewer:
            return None
        if PIERCE_KEEP_WRISTS:
            capture_insertion_wrists(hh, side, state, info)
        centre, channel = scene.plug_pose(piece)
        rod_centre, axis, tip_end, _ = scene.stick(skewer)
        lateral = stick_coord(scene, skewer, centre)[1]
        correction = -lateral_fix(hh)
        norm = float(np.linalg.norm(correction))
        correction *= min(.6, .003 / max(norm, 1e-9))
        advance = .006 if lateral < .0015 else 0.0
        touch = scene.rule.touch.get((scene.piece_index(piece), scene.k_of(skewer)))
        state.setdefault("pierce_trace", []).append(dict(
            lateral_mm=round(lateral * 1000, 2), advance_mm=advance * 1000,
            axial_gap_mm=round(1000 * (float((centre - rod_centre) @ axis) - tip_end - scene.half_len(piece)), 3),
            tilt_deg=round(tilt_between(channel, axis), 2),
            first_touch_mm=None if touch is None else round(1000 * touch, 3)))
        return hh.frame.world_point(hh.body.pinch(held[1])) + axis * advance + correction

    def advance_both_hands(hh):
        target = advance_tip(hh)
        info["paired_pierce"] = True
        return paired_tip_targets(hh, side, target, state.get("paired_targets"))

    def withdraw_tip(hh):
        if scene.pierced_by(piece) == skewer:
            return None
        centre, axis, tip_end, _ = scene.stick(skewer)
        gap = float((scene.plug_pose(piece)[0] - centre) @ axis) - tip_end - scene.half_len(piece)
        retreat_gap = .03 if PREALIGN_WRISTS and PIERCE_KEEP_WRISTS else .012
        distance = min(.04, max(0., retreat_gap - gap))
        return hh.frame.world_point(hh.body.pinch(held[1])) - axis * distance if distance > .001 else None

    def check_withdrawal(hh):
        centre, axis, tip_end, _ = scene.stick(skewer)
        gap = float((scene.plug_pose(piece)[0] - centre) @ axis) - tip_end - scene.half_len(piece)
        info.setdefault("pierce_retry_separation_mm", []).append(round(gap * 1000, 3))
        if gap < .006:
            raise sk.SkillError("could not withdraw the tip far enough for a fresh insertion attempt")
        state.pop("paired_targets", None)
        state.pop("pierce_wrist_frames", None)

    def prepare_wrists(hh):
        if scene.pierced_by(piece) == skewer:
            return None
        centre, axis, tip, _ = scene.stick(skewer)
        gap = float((scene.plug_pose(piece)[0] - centre) @ axis) - tip - scene.half_len(piece)
        info.setdefault("prealign_air_gaps_mm", []).append(round(gap * 1000, 3))
        if gap < .012:
            raise sk.SkillError("not enough air gap to settle insertion wrists before approaching the tip")
        return insertion_wrist_preparation(hh, side, state, info)

    def wrist_preparation():
        if not (PREALIGN_WRISTS and PIERCE_KEEP_WRISTS):
            return []
        return [dict(kind="steps", name="settle wrists before approaching the tip",
                     steps=[prepare_wrists]),
                wait(.35, "let insertion wrists settle")]

    def pierced(hh):
        info["pierced"] = scene.pierced_by(piece) == skewer
        if motion_settings.NATURAL_PLAN:
            info["pierce_trace"] = state.get("pierce_trace", [])
        if not info["pierced"]:
            if PIERCE_RETRY and state.get("pierce_retries", 0) < 2:
                state["pierce_retries"] = state.get("pierce_retries", 0) + 1
                info["pierce_retries"] = state["pierce_retries"]
                retry = [dict(kind="steps", name="withdraw the tip before retrying",
                              steps=[goto(withdraw_tip, skewer_side)] * 2),
                         wait(.2, "let the tip separate"), dict(kind="call", fn=check_withdrawal)]
                retry += wrist_preparation()
                for _ in range(8):
                    retry += [dict(kind="steps", name="align both hands at the tip", steps=[align_both_hands]),
                              wait(.35, "let both hands settle")]
                retry += [dict(kind="call", fn=lined_up),
                          dict(kind="steps", name="push it onto the tip",
                               steps=[advance_both_hands if PAIRED_PIERCE else goto(advance_tip, skewer_side)] * 12),
                          wait(.1, "check the pierce"), dict(kind="call", fn=pierced)]
                hh.queue[:0] = retry
                return
            raise sk.SkillError(f"the {kind} did not go onto the tip (not pierced)")

    def lateral_fix(hh):
        """The piece's measured offset from the stick line, across the stick (to take out: the ring has 1.1 mm of
        play; a hand drifting further presses the ring into the stick)."""
        centre, axis, _, _ = scene.stick(skewer)
        rel = scene.plug_pose(piece)[0] - centre
        across = rel - (rel @ axis) * axis
        return -across

    def seated(hh):
        if not SEATED_RELEASE:
            return False
        if state.get("seated"):
            return True
        observation = seating_observation(scene, skewer, piece, grasp_search.measured_pinch(hh, held[1]))
        if observation["ready"]:
            state["seated"] = True
            info["seated_release"] = observation
        return bool(state.get("seated"))

    def loading_wait(seconds, name):
        if SEATED_RELEASE:
            return dict(kind="hold", name=name, until=lambda hh: bool(state.get("seated")), timeout=seconds)
        return wait(seconds, name)

    def centre_skewer_under_piece(hh):
        """Correct the held stick too when the fruit arm reaches its limit."""
        if seated(hh) or scene.pierced_by(piece) != skewer:
            return None
        correction = -lateral_fix(hh)
        distance = float(np.linalg.norm(correction))
        state.setdefault("rod_centre", []).append(round(distance * 1000, 3))
        if distance < .0007:
            return None
        correction *= min(.6, .003 / distance)
        return hh.frame.world_point(hh.body.pinch(held[1])) + correction

    def centre_both_hands(hh):
        info["paired_centre"] = True
        return paired_tip_targets(hh, side, centre_skewer_under_piece(hh))

    def push_on(hh):
        if seated(hh):
            return None
        _, axis, _, _ = scene.stick(skewer)
        s_now, lateral = stick_coord(scene, skewer, scene.plug_pose(piece)[0])
        left = s_now - pick_plans.slot_centre(scene, skewer, piece, grasp_search.measured_pinch(hh, held[1]))
        state.setdefault("push", []).append(dict(left_mm=round(left * 1000, 1), lateral_mm=round(lateral * 1000, 2)))
        if left < 0.004:
            return None
        step = PUSH_ON_STEP_M if left > PUSH_FINE_ZONE_M + PUSH_ON_STEP_M else min(PUSH_ON_STEP_M, PUSH_FINE_STEP_M)
        if left > PUSH_FINE_ZONE_M:
            step = min(step, left - PUSH_FINE_ZONE_M + PUSH_FINE_STEP_M)
        return hh.frame.world_point(hh.body.pinch(side)) - axis * min(left, step) + lateral_fix(hh)

    def centre_on_stick(hh):
        if seated(hh):
            return None
        lateral = stick_coord(scene, skewer, scene.plug_pose(piece)[0])[1]
        state.setdefault("push", []).append(dict(centre_mm=round(lateral * 1000, 2)))
        if lateral < 0.0007:
            return None
        return hh.frame.world_point(hh.body.pinch(side)) + lateral_fix(hh)

    def release(hh):
        if motion_settings.NATURAL_REACH:
            hh.natural.release_deltas = {side: RELEASE_OPEN_DELTA}
            info["release_open_delta"] = RELEASE_OPEN_DELTA
        return sk.grip(lambda h2: side, 1.0)(hh)

    skewer_side = lambda hh: held[1]  # noqa: E731
    align_skewer = alignment_target(scene, piece, skewer, align_skewer)
    bring = alignment_target(scene, piece, skewer, bring)
    bring_tip_to_piece = alignment_target(scene, piece, skewer, bring_tip_to_piece)
    if motion_settings.NATURAL_SELF_CLEARANCE and not station:
        def forward_for_threading(hh):
            forward = hh.frame.world_rotation(hh.body.T[:3, :3])[:, 0].copy()
            forward[2] = 0.
            forward /= max(float(np.linalg.norm(forward)), 1e-9)
            state["thread_offset"] = motion_settings.THREAD_FORWARD_M * forward
            if motion_settings.THREAD_FORWARD_M == 0. and not THREAD_POSITION_SEARCH:
                info["thread_forward_m"] = 0.
                return None
            from cooke.tasks.fruit_skewer.grasp_clearance import PinchClearance

            here = hh.frame.world_point(hh.body.pinch(held[1]))
            rotation, closure = hh.natural.bowl_grasps[held[1]]
            query = PinchClearance(scene, hh, side)
            if THREAD_POSITION_SEARCH and not thread_turn_deg:
                candidates = thread_position_offsets(forward, extended=THREAD_POSITION_EXTENDED)
                stance = np.asarray(hh.natural.stance(), float)
                hint = math.degrees(float(stance[2] - start_stance[2])) if local_thread else 0.
                R, _ = turn_to_stick(scene, hh, side, piece, skewer, wrap180(push_yaw + hint), thread_roll_deg)
                measured = grasp_search.measured_pinch(hh, side)
                fruit_offset = R @ grasp_search.actual_wrist(hh, side).T @ (scene.plug_pose(piece)[0] - measured)
                bias = hh.frame.world_point(hh.body.pinch(side)) - measured
                c, a, end, _ = scene.stick(skewer)
                endpoints = (end + scene.half_len(piece) + LINE_UP_M,
                             pick_plans.slot_centre(scene, skewer, piece, grasp_search.measured_pinch(hh, held[1])))
                original = hh.body.engaged[held[1]]
                trials, feasible = [], []
                try:
                    for shift in candidates:
                        hh.body.engaged[held[1]] = hh.frame.point(here + shift)
                        checks = []
                        valid = True
                        for at in endpoints:
                            arm = {}
                            miss, lean = grasp_search.ik_probe(hh, side, c + at * a + shift - fruit_offset + bias,
                                                  R, hh.natural.bowl_grasps[side][1], arm_out=arm,
                                                  orientation_weight=SKEWER_ORIENTATION)
                            turn_error = math.degrees(Rotation.from_matrix(arm["wrist_rotation"] @ R.T).magnitude())
                            gap = query.carried_body_gap([skewer, *scene.on(skewer)], arm["joints"],
                                                         carried_transform=(np.eye(3), shift))
                            checks.append(dict(miss_mm=round(miss * 1000, 3), lean_deg=round(lean, 3),
                                               wrist_error_deg=round(turn_error, 3), body_gap_mm=round(gap * 1000, 3)))
                            valid = (valid and grasp_search.natural_pose(miss, lean, near) and turn_error < thread_wrist_tolerance()
                                     and arm.get("peer_miss", math.inf) < .004 and gap >= .001)
                        trial = dict(offset_m=shift.tolist(), valid=bool(valid), endpoints=checks)
                        trials.append(trial)
                        if valid:
                            score = max(abs(v["lean_deg"]) + v["miss_mm"] + v["wrist_error_deg"] for v in checks)
                            feasible.append((score + 10 * float(np.linalg.norm(shift)), shift, trial))
                finally:
                    hh.body.engaged[held[1]] = original
                if THREAD_POSITION_EXTENDED and THREAD_ADAPTIVE_HEIGHT:
                    selected = select_clear_shift(feasible, lambda shift: preview_shifted_transfer(
                        hh, scene, side, held, here + shift,
                        c + endpoints[0] * a + shift - fruit_offset + bias, R))
                    feasible = [selected] if selected is not None else []
                info["thread_position_trials"] = trials
                if feasible:
                    state["thread_offset"] = min(feasible, key=lambda item: item[0])[1]
                info["thread_selected_offset_m"] = state["thread_offset"].tolist()
            gaps = []
            for fraction in (.5, 1.):
                arm = {}
                grasp_search.ik_probe(hh, held[1], here + fraction * state["thread_offset"],
                         hh.frame.world_rotation(rotation), closure, arm_out=arm,
                         orientation_weight=SKEWER_ORIENTATION)
                turn = arm["wrist_rotation"] @ grasp_search.actual_wrist(hh, held[1]).T
                shift = arm["pinch"] - turn @ grasp_search.measured_pinch(hh, held[1])
                gaps.append(query.carried_body_gap([skewer, *scene.on(skewer)], arm["joints"],
                                                   carried_transform=(turn, shift)))
            info["thread_forward_body_gap_mm"] = round(min(gaps) * 1000, 3)
            reachable = True
            if THREAD_REACH_CHECK and min(gaps) >= .001:
                stance = np.asarray(hh.natural.stance(), float)
                hint = math.degrees(float(stance[2] - start_stance[2])) if local_thread else 0.
                right_rotation, _ = turn_to_stick(scene, hh, side, piece, skewer, wrap180(push_yaw + hint), thread_roll_deg)
                measured = grasp_search.measured_pinch(hh, side)
                offset = right_rotation @ grasp_search.actual_wrist(hh, side).T @ (scene.plug_pose(piece)[0] - measured)
                bias = hh.frame.world_point(hh.body.pinch(side)) - measured
                centre, axis, tip_end, _ = scene.stick(skewer)
                endpoints = (tip_end + scene.half_len(piece) + LINE_UP_M,
                             pick_plans.slot_centre(scene, skewer, piece, grasp_search.measured_pinch(hh, held[1])))
                original = hh.body.engaged[held[1]]
                checks = []
                commands = []
                try:
                    hh.body.engaged[held[1]] = hh.frame.point(here + state["thread_offset"])
                    for at in endpoints:
                        arm = {}
                        command = centre + at * axis + state["thread_offset"] - offset + bias
                        commands.append(command)
                        miss, lean = grasp_search.ik_probe(
                            hh, side, command,
                            right_rotation, hh.natural.bowl_grasps[side][1],
                            arm_out=arm, orientation_weight=SKEWER_ORIENTATION)
                        gap = query.carried_body_gap([skewer, *scene.on(skewer)], arm["joints"],
                                                     carried_transform=(np.eye(3), state["thread_offset"]))
                        checks.append(dict(miss_mm=round(1000 * miss, 3), lean_deg=round(lean, 3),
                                           body_gap_mm=round(1000 * gap, 3)))
                        reachable = reachable and grasp_search.natural_pose(miss, lean, near) and gap >= .001
                finally:
                    hh.body.engaged[held[1]] = original
                info["thread_forward_reach_checks"] = checks
                if reachable and TRAJECTORY_GUARD and not THREAD_VIA_HIGH and hh.hold_stance:
                    saved = hh.body.save()
                    grasps = dict(hh.natural.bowl_grasps)
                    pending, phase = hh.natural.pending, hh.phase_name
                    try:
                        hh.phase_name = "preview forward transfer"
                        def move_to(which, point):
                            target = dict(zip(("x", "y", "z"), hh.frame.point(point)))
                            return hh._move({which: target}, hh.objects_h())[0]

                        first = move_to(held[1], here + state["thread_offset"])
                        staged = THREAD_POSITION_EXTENDED and THREAD_ADAPTIVE_HEIGHT
                        if staged:
                            frames = first
                        else:
                            grasp_search.set_grasp(hh, side, right_rotation, hh.natural.bowl_grasps[side][1])
                            second = move_to(side, commands[0]) if first is not None else None
                            frames = [*first, *second] if second is not None else None
                        reachable = frames is not None
                        if reachable:
                            check = query.trajectory_gap(frames, hh.body.names,
                                                         [skewer, *scene.on(skewer)], held[1],
                                                         check_carried_environment=staged)
                            info["thread_forward_trajectory"] = check
                            info["thread_forward_staged_preview"] = staged
                            reachable = check["gap_mm"] >= 1.
                    finally:
                        hh.body.restore(saved)
                        hh.natural.bowl_grasps = grasps
                        hh.natural.pending, hh.phase_name = pending, phase
            if min(gaps) < .001 or not reachable:
                state["thread_offset"] = np.zeros(3)
                info["thread_forward_m"] = 0.
                return None
            info["thread_forward_m"] = float(state["thread_offset"] @ forward)
            info["thread_offset_m"] = state["thread_offset"].tolist()
            return here + state["thread_offset"]

        phases += [dict(kind="steps", name="make room in front of the body for threading",
                        steps=[goto(forward_for_threading, skewer_side)]),
                   settle(held[1], tol=.006, timeout=.8)]
    if thread_turn_deg:
        def turn_held_stick(hh):
            if station:
                state["station_grasp"] = (hh.natural.bowl_grasps[held[1]][0].copy(), hh.natural.bowl_grasps[held[1]][1],
                                          hh.frame.world_point(hh.body.pinch(held[1])).copy())
                info["station_turn_deg"] = thread_turn_deg
            grasp_search.set_grasp(hh, held[1], yaw_rotation(thread_turn_deg) @ grasp_search.actual_wrist(hh, held[1]),
                      hh.natural.bowl_grasps[held[1]][1])
            return hh.frame.world_point(hh.body.pinch(held[1]))

        if TRAJECTORY_GUARD and not TURN_ROUTE_SEARCH:
            phases += [dict(kind="steps", name="clear the fruit hand before turning the skewer",
                            steps=[goto(lambda hh: hh.frame.world_point(hh.body.pinch(side)) + np.array([0., 0., .06]),
                                        lambda hh: side)]), settle(side, tol=.006, timeout=1.)]
        phases += [dict(kind="steps", name="turn the skewer toward the fruit",
                        steps=[goto(turn_held_stick, skewer_side)]), settle(held[1], tol=.004, timeout=1.)]
    if THREAD_ADAPTIVE_HEIGHT:
        def select_thread_height(hh):
            """Preview short routes from the reached pose before moving either arm."""
            from cooke.tasks.fruit_skewer.grasp_clearance import PinchClearance

            query = PinchClearance(scene, hh, side)
            here = hh.frame.world_point(hh.body.pinch(side))
            measured = grasp_search.measured_pinch(hh, side)
            stance = np.asarray(hh.natural.stance(), float)
            hint = math.degrees(float(stance[2] - start_stance[2])) if local_thread else 0.
            R, _ = turn_to_stick(scene, hh, side, piece, skewer, wrap180(push_yaw + hint), thread_roll_deg)
            offset = R @ grasp_search.actual_wrist(hh, side).T @ (scene.plug_pose(piece)[0] - measured)
            target = goal(LINE_UP_M) - offset + (here - measured)
            forward = hh.frame.world_rotation(hh.body.T[:3, :3])[:, 0].copy()
            forward[2] = 0.
            forward /= max(float(np.linalg.norm(forward)), 1e-9)
            saved = hh.body.save()
            base = hh.body.T.copy()
            grasps = dict(hh.natural.bowl_grasps)
            pending, phase = hh.natural.pending, hh.phase_name
            previous_preview = getattr(hh, "fruit_previewing", False)
            runtime = {name: (hasattr(hh.natural, name), getattr(hh.natural, name, None))
                       for name in ("refused", "loose")}

            def restore_preview():
                hh.body.T = base.copy()
                hh.body.ik.set_base(base)
                hh.body.restore(deepcopy(saved))
                hh.natural.bowl_grasps = dict(grasps)
                hh.natural.pending = pending
                for name, (existed, value) in runtime.items():
                    if existed:
                        setattr(hh.natural, name, value)
                    else:
                        vars(hh.natural).pop(name, None)

            diagnostics = []
            selected = None
            try:
                hh.fruit_previewing = True
                for height in (0., .03, .06):
                    restore_preview()
                    frames = []
                    failure = None

                    def preview(point, name, rotation=None):
                        hh.phase_name = name
                        if rotation is not None:
                            grasp_search.set_grasp(hh, side, rotation, grasps[side][1])
                        command = dict(zip(("x", "y", "z"), hh.frame.point(point)))
                        segment, _, error = hh._move({side: command}, hh.objects_h())
                        if segment is not None:
                            frames.extend(segment)
                        return error if segment is None else None

                    if height:
                        failure = preview(here - THREAD_RETREAT_M * forward + [0., 0., height],
                                          "raise the fruit before crossing the stick")
                    if failure is None:
                        failure = preview(target + [0., 0., height], "turn it and bring it to the tip", R)
                    if failure is None and height:
                        failure = preview(target, "lower the fruit to the threading tip")
                    miss = float(np.linalg.norm(hh.frame.world_point(hh.body.pinch(side)) - target))
                    check = (query.trajectory_gap(frames, hh.body.names, [skewer, *scene.on(skewer)], held[1])
                             if failure is None else {})
                    diagnostics.append(dict(height_m=height, error=failure, miss_mm=round(miss * 1000, 3), **check))
                    if failure is None and miss < .004 and check["gap_mm"] >= 1.:
                        selected = height
                        break
            finally:
                restore_preview()
                hh.phase_name = phase
                hh.fruit_previewing = previous_preview
            info["thread_route_trials"] = diagnostics
            if selected is None and THREAD_TIP_DETOUR:
                detour, trials = preview_thread_tip_detour(hh, scene, side, held, target, R)
                info["thread_tip_detour_trials"] = trials
                if detour is not None:
                    state["thread_tip_detour"] = detour
                    state["thread_height"] = 0.
                    info["thread_tip_detour_points"] = [point.tolist() for point in detour["points"]]
                    return
            if selected is None:
                suffix = " or around the tip" if THREAD_TIP_DETOUR else ""
                raise sk.SkillError("no clear, reachable transfer at 0, 3 or 6 cm extra height" + suffix)
            state["thread_height"] = selected
            info["thread_via_high_m"] = selected

        phases += [dict(kind="call", name="choose a clear threading route", fn=select_thread_height)]
    if THREAD_VIA_HIGH or THREAD_ADAPTIVE_HEIGHT:
        info["thread_via_high_m"] = THREAD_LIFT_M
        info["thread_retreat_m"] = THREAD_RETREAT_M

        def lift_before_thread(hh):
            detour = state.get("thread_tip_detour")
            if detour is not None:
                for hand, rotation in detour["measured_rotations"].items():
                    grasp_search.set_grasp(hh, hand, rotation, hh.natural.bowl_grasps[hand][1])
                return detour["points"][0].copy()
            height = state.get("thread_height", THREAD_LIFT_M if THREAD_VIA_HIGH else 0.)
            if height == 0.:
                return None
            forward = hh.frame.world_rotation(hh.body.T[:3, :3])[:, 0].copy()
            forward[2] = 0.
            forward /= max(float(np.linalg.norm(forward)), 1e-9)
            return (hh.frame.world_point(hh.body.pinch(side)) - THREAD_RETREAT_M * forward
                    + np.array([0., 0., height]))

        phases += [dict(kind="steps", name="raise the fruit before crossing the stick",
                        steps=[goto(lift_before_thread, lambda hh: side)]), settle(side, tol=.006, timeout=1.)]
    if station:
        def over_station(hh):
            """Carry the fruit (wrist unchanged) to just above its line-up point at the station first; the wrist
            then turns onto the stick over a short, local move (a long combined turn-and-carry from the bowl or the
            pulled-in carry pose could end in an unreachable arm branch)."""
            measured = grasp_search.measured_pinch(hh, side)
            commanded = hh.frame.world_point(hh.body.pinch(side))
            target = goal(LINE_UP_M) - (scene.plug_pose(piece)[0] - measured) + (commanded - measured)
            return target + np.array([0.0, 0.0, STATION_OVER_M])

        phases += [dict(kind="steps", name="carry it over to the station", steps=[goto(over_station, lambda hh: side)]),
                   settle(side, tol=.008, timeout=1.)]
    phases += [
        dict(kind="steps", name="turn it and bring it to the tip", steps=[goto(turn_and_bring, lambda hh: side)]),
        settle(side, tol=0.006, timeout=1.0),
    ]
    if THREAD_VIA_HIGH or THREAD_ADAPTIVE_HEIGHT:
        def finish_thread_transfer(hh):
            detour = state.get("thread_tip_detour")
            if detour is not None:
                return detour["points"][2].copy()
            if state.get("thread_height", THREAD_LIFT_M if THREAD_VIA_HIGH else 0.):
                return hand_target_for(hh, goal(LINE_UP_M))
            return None

        phases += [dict(kind="steps", name="lower the fruit to the threading tip",
                        steps=[goto(finish_thread_transfer, lambda hh: side)]),
                   settle(side, tol=.006, timeout=1.)]
    phases += [
        dict(kind="steps", name="tilt the skewer to meet it", steps=[goto(align_skewer, skewer_side)]),
        settle(held[1], tol=0.006, timeout=0.8),
        dict(kind="steps", name="tilt the skewer to meet it", steps=[goto(align_skewer, skewer_side)]),
        settle(held[1], tol=0.006, timeout=0.8),
        dict(kind="steps", name="bring it in front of the tip", steps=[goto(bring, lambda hh: side)]),
        settle(side, tol=0.004, timeout=1.0),
    ]
    for k in range(MAX_SIGHTS):
        gap = LINE_UP_M if k < MAX_SIGHTS // 2 else NEAR_M
        phases += [dict(kind="steps", name=f"sight along the stick ({gap * 1000:.0f} mm out)", steps=[sight(gap)]),
                   wait(0.35, "let the hand settle")]  # fmt: skip
        if k == MAX_SIGHTS // 2 - 1:
            phases += [dict(kind="steps", name="tilt the skewer to meet it",
                            steps=[goto(align_skewer, skewer_side)]), wait(0.35, "let the hand settle")]  # fmt: skip
            phases += wrist_preparation()
    if motion_settings.NATURAL_REACH:
        def aligned(hh):
            if NATURAL_FAST_ALIGN and ready_for_tip():
                return True
            centre, _ = scene.plug_pose(piece)
            return float(np.linalg.norm(centre - goal(NEAR_M))) < LINE_TOL_M

        def alignment_wait():
            return (dict(kind="hold", name="let both hands settle", until=aligned, timeout=0.5)
                    if NATURAL_PACE else wait(0.5, "let both hands settle"))

        for _ in range(8):
            if PAIRED_ALIGNMENT:
                phases += [dict(kind="steps", name="align both hands at the tip", steps=[align_both_hands]),
                           alignment_wait()]
            else:
                phases += [dict(kind="steps", name="bring the tip to the fruit",
                                steps=[goto(bring_tip_to_piece, skewer_side)]),
                           alignment_wait(),
                           dict(kind="steps", name="fine alignment at the tip", steps=[sight(NEAR_M)]),
                           alignment_wait()]
    phases += [
        dict(kind="call", fn=lined_up),
        *([wait(POSE_LINE_UP_PAUSE_S, "lined up: a short pause")] if motion_settings.POSE else []),
        dict(kind="steps", name="push it onto the tip",
             steps=([advance_both_hands if PAIRED_PIERCE else goto(advance_tip, skewer_side)] * 12 if motion_settings.NATURAL_PLAN
                    else [goto(push_step, lambda hh: side)] * 4)),
        wait(0.1, "check the pierce"),
        dict(kind="call", fn=pierced),
    ]
    if ASSIST_THREAD_FINGERS:
        phases += [dict(kind="frames", name="make room with fingers after piercing",
                        sync=False, plan=lambda hh: assisted_thread_fingers(scene, hh, side, piece, skewer, info)),
                   wait(.2, "let assisted fingers settle")]
    for _ in range(PUSH_ON_STEPS):
        phases += [dict(kind="steps", name="push it down the stick", steps=[goto(push_on, lambda hh: side)]),
                   loading_wait(0.15, "push it down the stick")]  # fmt: skip
        if motion_settings.NATURAL_SELF_CLEARANCE:
            phases += [dict(kind="steps", name="keep the skewer centred through the fruit",
                            steps=[centre_both_hands if PAIRED_CENTRE else goto(centre_skewer_under_piece, skewer_side)]),
                       loading_wait(.15, "let both hands settle")]
    for _ in range(3):
        phases += [dict(kind="steps", name="centre it on the stick", steps=[goto(centre_on_stick, lambda hh: side)]),
                   loading_wait(0.25, "centre it on the stick")]  # fmt: skip
        if motion_settings.NATURAL_SELF_CLEARANCE:
            phases += [dict(kind="steps", name="keep the skewer centred through the fruit",
                            steps=[centre_both_hands if PAIRED_CENTRE else goto(centre_skewer_under_piece, skewer_side)]),
                       loading_wait(.25, "let both hands settle")]
    phases += [
        dict(kind="call", fn=lambda hh: info.update(
            push_trace=state.get("push"), rod_centre_trace=state.get("rod_centre"),
            release_alignment_mm=round(stick_coord(scene, skewer, scene.plug_pose(piece)[0])[1] * 1000, 3))),
        dict(kind="steps", name="let go and lift the hand", steps=[release, sk.up(lambda hh: side, 0.06)]),
        *([dict(kind="call", fn=lambda hh: prepare_empty_return(scene, hh, side, skewer, info))]
          if motion_settings.RETURN_WRIST_RESET else []),
        dict(
            kind="steps", name="hand back beside you", steps=[goto(pick_plans.ready_point(scene, side, skewer), lambda hh: side)]
        ),
    ]
    if station and thread_turn_deg:
        def back_to_station(hh):
            saved = state.get("station_grasp")
            if saved is None:
                return None
            hh.natural.bowl_grasps[held[1]] = (saved[0], saved[1])
            info["station_returned"] = True
            return saved[2]

        phases += [dict(kind="steps", name="turn the skewer back to the station",
                        steps=[goto(back_to_station, skewer_side)]), settle(held[1], tol=.006, timeout=1.)]
    if motion_settings.NATURAL_SELF_CLEARANCE and not station:
        def return_thread_offset(hh):
            info["thread_forward_returned"] = True
            if np.linalg.norm(state["thread_offset"]) < 1e-9:
                return None
            return hh.frame.world_point(hh.body.pinch(held[1])) - state["thread_offset"]

        phases += [dict(kind="steps", name="bring the loaded skewer back to its waiting position",
                        steps=[goto(return_thread_offset, skewer_side)]),
                   settle(held[1], tol=.006, timeout=.8)]
    phases += rest_steps(scene, side, skewer)
    phases += [wait(0.5, "watch it stay on")]
    return phases, info
