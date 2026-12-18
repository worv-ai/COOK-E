from __future__ import annotations

import itertools
import math
from copy import deepcopy
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from cooke.human import human_skills as sk

from cooke.tasks.fruit_skewer import motion_settings
from cooke.tasks.fruit_skewer.motion_settings import (
    BOARD, CARRIED_NOT_CLUTTER, PERSON_SKEWERS, FIRST_GAP_M, FRUIT_GRASP_TILT_DEG, GRASP_YAWS,
    HANDLE_PAD_ABOVE_M, HOLDERS, HOLDER_AWAY_M, HOLDER_CLEAR_M, HOLDER_GRASP_ROLLS,
    HOLDER_HANDLE_BACK_M, HOLDER_HOVER_M, HOLDER_LIFT_M, HOLDER_STANCE_FINE, HOLDER_STANCE_SEARCH,
    HOLDER_STICK_YAW_DEG, HOLDER_WIDE, HOLDER_WIDE_ROLLS, HOLD_YAW_DEG, LINE_TOL_M, NATURAL_GRASP,
    NATURAL_PACE, PLATE, POSE_HOLD_PITCH_DEG, REST_ABOVE_M, REST_HAND_GAP_M, REST_INSET_M,
    REST_LATERALS_M, REST_LIFT_M, REST_PROP_CLEAR_M, REST_STICK_CLEAR_M, REST_TILT_DEG, SAUCER,
    SKEWER_HAND, SKEWER_ORIENTATION, STACK_GAP_M, TABLE_PICK_ABOVE_M, TABLE_PICK_FORWARDS,
    TABLE_PICK_FROM_BOARD_M, TABLE_PICK_LIFT_M, TABLE_PICK_MAX_LEAN_DEG, TABLE_PICK_MAX_TILT_DEG,
    TRANSIT_ABOVE_ITEM_M, TRAVEL_CLEAR_M, V2_GRASP_IN_SKEWER, V2_PINCH_IN_SKEWER,
)
from cooke.tasks.fruit_skewer import grasp_search
from cooke.tasks.fruit_skewer.grasp_search import (
    held_level_ok, hold_above, hold_at, holder_stance, robot_carried, rolled_thread_frame,
    segment_distance, stance_relative_point, station_grip_gap_m, station_info, station_pose,
    station_tip_margin_m, wrap180, yaw_of, yaw_rotation,
)
from cooke.tasks.fruit_skewer import scene_queries
from cooke.tasks.fruit_skewer.scene_queries import (
    FruitScene, handle_grab_local, other, station_bowl_relaxation, stick_coord,
)


def goto(point_world, side, gripper=None):
    """sk.to_point, except that a ``point_world`` returning None skips the step (nothing to do: already there)."""

    def step(h):
        p = point_world(h)
        if p is None:
            return None
        return sk.to_point(lambda hh: p, side, gripper)(h)

    return step


def alignment_target(scene, piece, skewer, target):
    """Stop pre-insertion corrections once the physical pierce rule engages.

    Seeking the positive air gap again can pull an already threaded piece off
    the tip. If the piece comes free, measured alignment resumes as usual.
    Final alignment, insertion and retention checks remain unchanged.
    """
    def point(h):
        if motion_settings.NATURAL_PLAN and scene.pierced_by(piece) == skewer:
            return None
        return target(h)

    return point


def settle(side: str, tol: float = 0.012, timeout: float = 0.8, name: str = "let the hand settle"):
    def caught_up(h):
        return np.linalg.norm(grasp_search.measured_pinch(h, side) - h.frame.world_point(h.body.pinch(side))) < tol

    return dict(kind="hold", name=name, until=caught_up, timeout=timeout)


def wait(seconds: float, name: str = "wait"):
    return dict(kind="hold", name=name, until=lambda h: False, timeout=seconds)


def fruit_transit_height(scene: FruitScene, item: str, proposed: float) -> float:
    """The low fruit route stays below the idle YAM jaw in the v4k scene.

    Keep at least 7 cm above the fruit, and leave tall-object/holder pickups
    alone. Complete-path actor clearance is checked by the diagnostic runner;
    this waypoint policy is not a general collision-free path planner.
    """
    if not motion_settings.NATURAL_LOW_TRANSIT or item not in scene.pieces:
        return proposed
    return min(proposed, max(scene.worktop_z() + motion_settings.TRANSIT_ABOVE_TABLE_M, scene.top(item) + TRANSIT_ABOVE_ITEM_M))


def top_pick(scene: FruitScene, item: str, side: str, info: dict, *, pad_above: float, geoms=None, yaws=GRASP_YAWS,
             absolute=False, grab_local=None, lift_to=None, clear_of=(), hover_m: float = 0.12,
             rise_straight: bool = False, name: str = "pinch", grasp_rotation=None, pinch_shift=None,
             fruit_tilt_deg=None) -> list[dict]:  # fmt: skip
    """canapeteam's bowl pick (bowl_skill_motion.bowl_pick) for one item: one stance, base still, raise toward it,
    directly above, align on the measured pinch, straight down, thumb/index pinch, straight up. ``grab_local``: the
    grab point in the item's body frame (default: the chosen pinch point)."""
    state = {}

    def prepare(h):
        h.force_side, h.hold_stance, h.straight_reach = side, True, True
        point, R, closure, clearance, yaw = grasp_search.choose_pinch(scene, h, side, item, pad_above, geoms, yaws, absolute,
                                                       pinch_shift=pinch_shift, fruit_tilt_deg=fruit_tilt_deg)
        if grab_local is not None:
            b = scene.body(item)
            point = scene.data.xpos[b] + scene.data.xmat[b].reshape(3, 3) @ grab_local(scene)
        if grasp_rotation is not None:
            R = grasp_rotation(h)
        state["grasp"] = (R, closure)
        h.smooth_grasp_motion = motion_settings.PALM_APPROACH
        h.slow_approach = motion_settings.PALM_APPROACH
        h.natural_motion_pace = NATURAL_PACE and item in scene.pieces
        h.precision_reach = False
        if motion_settings.PALM_APPROACH:
            forward = h.frame.world_rotation(h.body.T[:3, :3])[:, 0]
            palm = grasp_search.pinch_rotation(h.natural.index_pinches[side], closure, forward)
            grasp_search.set_grasp(h, side, palm, closure)
            here = h.body.pinch(side)
            edge = h.table[1]
            retreat = 0.0
            if here[2] < h.table[0] + 0.06 and here[1] < edge + 0.14:
                retreat = min(0.15, max(0.06, edge + 0.14 - here[1]))
                stance = np.asarray(h.natural.stance(), float)
                goal = stance.copy()
                goal[:2] -= retreat * np.array([math.cos(stance[2]), math.sin(stance[2])])
                if not h.natural.stance_ok(goal):
                    raise sk.SkillError("no clear backward step for the palm-down lift")
                h.queue[:0] = forced_stance_phases(scene, lambda hh: goal, side, "step back to clear the table")
            info.update(palm_approach=True, approach_step_back_m=round(retreat, 3))
        else:
            grasp_search.set_grasp(h, side, R, closure)
        b = scene.body(item)
        local = scene.data.xmat[b].reshape(3, 3).T @ (point - scene.data.xpos[b])
        h.grab_points[item] = lambda: scene.data.xpos[b] + scene.data.xmat[b].reshape(3, 3) @ local
        carried = robot_carried(scene) if CARRIED_NOT_CLUTTER else set()
        near = [scene.top(n) for n in scene.items if n != item and scene.in_play(n) and n not in carried
                and np.linalg.norm(scene.centre(n)[:2] - point[:2]) < 0.25
                and not (n in scene.skewers and np.linalg.norm(scene.centre(n)[:2] - point[:2]) > 0.10
                         and scene_queries.in_holder(scene, n) is not None)]  # fmt: skip
        state["height"] = max([scene.top(item), *near]) + hover_m
        for n in clear_of(h) if callable(clear_of) else clear_of:
            state["height"] = max(state["height"], scene.top(n) + TRAVEL_CLEAR_M)
        state["height"] = fruit_transit_height(scene, item, state["height"])
        info.update(grasp_clearance_m=round(float(clearance), 4), grasp_yaw_deg=yaw, hand=side)
        if NATURAL_GRASP and item in scene.pieces:
            info["grasp_tilt_deg"] = FRUIT_GRASP_TILT_DEG if fruit_tilt_deg is None else fruit_tilt_deg
        info.update(hover_above_table_m=round(state["height"] - scene.worktop_z(), 4),
                    hover_above_item_m=round(state["height"] - scene.top(item), 4))

    def hover(h):
        p = h.grab_points[item]().copy()
        p[2] = state["height"]
        return p

    def align_over(h):
        p = h.frame.world_point(h.body.pinch(side))
        correction = h.grab_points[item]()[:2] - grasp_search.measured_pinch(h, side)[:2]
        p[:2] += np.clip(correction, -0.04, 0.04)
        return p

    def raise_toward(h):
        here = h.body.pinch(side)
        target = h.frame.point(hover(h))
        if motion_settings.PALM_APPROACH and here[2] < h.table[0] + 0.08:
            target[1] = max(h.table[1] + 0.14, here[1] - 0.08)
            target[0] = here[0]
            target[2] = h.table[0] + 0.10
            return {side: dict(x=float(target[0]), y=float(target[1]), z=float(target[2]))}
        if rise_straight:
            return {side: dict(x=float(here[0]), y=float(here[1]), z=float(target[2]))}
        return sk.by_hand_from_labels(h.natural._rise("left" if side == "l" else "right", here, target, target[2]))

    def down(h):
        h.precision_reach = True
        if motion_settings.NATURAL_SELF_CLEARANCE and item in scene.pieces:
            from cooke.tasks.fruit_skewer.grasp_clearance import PinchClearance

            query = PinchClearance(scene, h, side)
            original = tuple(info.get("pinch_shift") or (0., 0.))
            shifts = sorted(itertools.product((0., -.006, .006), repeat=2),
                            key=lambda s: np.linalg.norm(np.asarray(s) - original))
            carried = [n for n in h.attached if n in scene.skewers]
            carried += [p for n in carried for p in scene.on(n)]
            checks = []
            yaw_trials = [tuple(yaws)]
            if motion_settings.DESCENT_SEARCH:
                yaw_trials += [tuple(yaw + delta for yaw in yaws) for delta in (-5., 5., -10., 10., -15., 15.)]
            for trial_yaws, shift in itertools.product(yaw_trials, shifts):
                point, rotation, closure, _, selected_yaw = grasp_search.choose_pinch(
                    scene, h, side, item, pad_above, geoms, trial_yaws, absolute, pinch_shift=shift,
                    fruit_tilt_deg=fruit_tilt_deg)
                command = grasp_search.tracked_target(h, side, point)
                arm = {}
                miss, lean = grasp_search.ik_probe(h, side, command, rotation, max(0., closure - .08),
                                     arm_out=arm, orientation_weight=SKEWER_ORIENTATION)
                gap = min(query.gap(item, at, arm["wrist_rotation"], c, arm_joints=arm["joints"],
                                    heights=(0., .01), **station_bowl_relaxation(scene, cap=.001))
                          for at in (point, arm["pinch"])
                          for c in (closure, max(0., closure - .08)))
                body_gap = query.carried_body_gap(carried, arm["joints"])
                checks.append(dict(shift=list(shift), yaw_deg=selected_yaw, gap_mm=round(1000 * gap, 3),
                                   body_gap_mm=round(1000 * body_gap, 3), miss_mm=round(1000 * miss, 3)))
                if gap >= .001 and body_gap >= .001 and miss < .004:
                    b = scene.body(item)
                    local = scene.data.xmat[b].reshape(3, 3).T @ (point - scene.data.xpos[b])
                    h.grab_points[item] = lambda: scene.data.xpos[b] + scene.data.xmat[b].reshape(3, 3) @ local
                    state["grasp"] = rotation, closure
                    grasp_search.set_grasp(h, side, rotation, closure)
                    info["execution_pinch_shift"] = list(shift)
                    info["execution_grasp_yaw_deg"] = selected_yaw
                    info["descent_probe"] = dict(pinch_world=arm["pinch"].tolist(),
                                                  wrist_rotation_world=arm["wrist_rotation"].tolist(),
                                                  required_gap_mm=1., checks=checks)
                    return command
            info["descent_probe"] = dict(checks=checks)
            raise sk.SkillError("no reachable, collision-clear final descent from the reached hover pose")
        return grasp_search.tracked_target(h, side, h.grab_points[item]())

    def held(h):
        h.slow_approach = False
        h.precision_reach = False
        if item not in h.attached:
            raise sk.SkillError(f"the {'left' if side == 'l' else 'right'} hand closed but did not hold {item}")

    def up_to(h):
        here = h.frame.world_point(h.body.pinch(side))
        height = lift_to(h) if lift_to is not None else state["height"]
        height = fruit_transit_height(scene, item, height)
        info["pickup_lift_above_table_m"] = round(float(height - scene.worktop_z()), 4)
        return np.r_[here[:2], height]

    def approach_hover(h):
        if motion_settings.PALM_APPROACH:
            grasp_search.set_grasp(h, side, *state["grasp"])
        return hover(h)

    return [
        dict(kind="stance", point=lambda h: scene.centre(item), side=lambda h: side, max_step=sk.SKILL_MAX_STEP),
        dict(kind="call", fn=prepare),
        dict(kind="steps", name=f"{name}: raise toward it", steps=[raise_toward]),
        dict(kind="steps", name=f"{name}: directly above", steps=[goto(approach_hover, lambda h: side, gripper=1.0)]),
        settle(side),
        dict(kind="steps", name=f"{name}: align above", steps=[goto(align_over, lambda h: side) for _ in range(2)]),
        dict(kind="steps", name=f"{name}: straight down", steps=[goto(down, lambda h: side)]),
        settle(side, tol=0.006),
        dict(kind="steps", name=f"{name}: thumb and index pinch", steps=[sk.grip(lambda h: side, 0.0)]),
        dict(kind="call", fn=held),
        dict(kind="steps", name=f"{name}: straight up", steps=[goto(up_to, lambda h: side)]),
    ]  # fmt: skip


def forced_stance_phases(scene: FruitScene, goal_fn, side: str, name: str) -> list[dict]:
    """A stance phase to the stance ``goal_fn(h)`` (the skill's own; careful while he holds a skewer)."""
    return [dict(kind="call", fn=lambda h: setattr(h, "forced_stance", goal_fn(h))),
            dict(kind="stance", point=lambda h: scene.worktop_z() * 0 + h.frame.world_point(h.body.pinch(side)),
                 side=lambda h: side, max_step=0.25, name=name)]  # fmt: skip


def home_point(scene: FruitScene, h, side: str) -> np.ndarray:
    """A world point straight in front of ``side``'s shoulder at the home stance: a stance phase toward it steps him
    back home (plan_stance: "the home stance serves this reach")."""
    from cooke.human import natural_human as nh

    home = np.asarray(h.natural.home, float)
    fwd = np.array([math.cos(home[2]), math.sin(home[2])])
    left = np.array([-fwd[1], fwd[0]])
    shoulder = nh.SHOULDER_X if side == "l" else -nh.SHOULDER_X
    xy = home[:2] + 0.30 * fwd + shoulder * left
    return h.frame.world_point(np.r_[xy, h.frame.point(np.r_[0.0, 0.0, scene.worktop_z() + 0.12])[2]])


def step_back_home(scene: FruitScene, side: str) -> list[dict]:
    """A small step back to the home stance when he stepped out (nothing when he is home)."""
    return [dict(kind="stance", point=lambda h: home_point(scene, h, side), side=lambda h: side,
                 max_step=sk.SKILL_MAX_STEP, walk=True)]  # fmt: skip


def ready_point(scene: FruitScene, side: str, skewer: str | None = None, *, ahead_m: float | None = None):
    """A free hand's waiting point beside his hip over the worktop (relative to where he stands now), as high as the
    held skewer, and of the candidates the one farthest from the held stick (after a side step the skewer moves with
    him; a fixed point once put the hand on the stick's tip)."""

    def point(h):
        here = h.frame.world_point(h.body.pinch(side))
        base = h.data.xpos[h.model.body("base").id]
        z = max(here[2], scene.worktop_z() + hold_above())
        sign = -1.0 if side == "r" else 1.0
        forwards = (0.24, 0.30) if ahead_m is None else (ahead_m,)
        cands = [np.r_[base[0] + dx, base[1] + sign * dy, z] for dx in forwards for dy in (0.20, 0.26, 0.32)]
        if motion_settings.NATURAL_PLAN:
            forward = h.frame.world_rotation(h.body.T[:3, :3])[:, 0].copy()
            forward[2] = 0.0
            forward /= max(float(np.linalg.norm(forward)), 1e-9)
            left = np.cross([0., 0., 1.], forward)
            cands = [np.r_[(base + dx * forward + sign * dy * left)[:2], z]
                     for dx in forwards for dy in (.20, .26, .32)]
        if skewer is None:
            return cands[1]
        centre, axis, tip_end, back = scene.stick(skewer)
        a, b = centre + axis * back, centre + axis * tip_end
        return max(cands, key=lambda c: segment_distance(c, a, b))

    return point


def prepare_empty_return(scene, h, side, skewer, info):
    """Aim the released hand toward its waiting point, preserving the loaded hand."""
    if h.body.held[side] is not None:
        raise sk.SkillError("cannot change the return wrist while fruit is still held")
    point = ready_point(scene, side, skewer)(h)
    closure = float(h.body.closure[side])
    rotation = grasp_search.pinch_rotation(h.natural.index_pinches[side], closure,
                              grasp_search.heading(h, side, point), REST_TILT_DEG)
    grasp_search.set_grasp(h, side, rotation, closure)
    info["return_wrist_reset"] = True


def withdraw_steps(scene: FruitScene, side: str) -> list[dict]:
    """The empty hand goes up and back to a waiting point in front of his hip, behind his board, before it relaxes
    (the default return path from the plate dipped over the board and hooked a skewer's handle there)."""

    def up_more(h):
        here = h.frame.world_point(h.body.pinch(side))
        return np.r_[here[:2], max(here[2], scene.worktop_z() + 0.14)]

    def waiting(h):
        base = h.data.xpos[h.model.body("base").id]
        lo, _ = scene.box(BOARD)
        sign = 1.0 if side == "l" else -1.0
        return np.r_[min(base[0] + 0.18, lo[0] - 0.05), base[1] + sign * 0.26, scene.worktop_z() + 0.12]

    return [dict(kind="steps", name="hand back beside you", steps=[goto(up_more, lambda h: side),
                                                                  goto(waiting, lambda h: side)])]  # fmt: skip


def rest_point(scene: FruitScene, h, side: str, skewer: str | None = None) -> np.ndarray:
    """Where the free hand comes down to rest on the worktop (world; REST_ABOVE_M above it): REST_INSET_M in from the
    edge in front of him, beside his hip (REST_LATERALS_M, the nearest that serves), clear of the props on the table
    by REST_PROP_CLEAR_M and, seen from above, of the held stick by REST_STICK_CLEAR_M (else the candidate farthest
    from it)."""
    body = h.body
    top, edge = body.table
    left = body.T[:3, 1]
    sign = 1.0 if side == "l" else -1.0
    worktop = scene.worktop_z()
    boxes = []
    for n in [*scene.items, BOARD, PLATE, *((SAUCER,) if scene.has_saucer() else ())]:
        if n == skewer or scene.body(n) < 0 or (n in scene.items and not scene.in_play(n)):
            continue
        lo, hi = scene.box(n)
        boxes.append((lo[:2] - REST_PROP_CLEAR_M, hi[:2] + REST_PROP_CLEAR_M))
    stick = None
    if skewer is not None:
        centre, axis, tip_end, back = scene.stick(skewer)
        stick = (centre + axis * back, centre + axis * tip_end)
    best = None
    for lateral in REST_LATERALS_M:
        p_h = body.T[:3, 3] + left * sign * lateral
        p = h.frame.world_point(np.array([p_h[0], edge - REST_INSET_M, top]))
        p[2] = worktop + REST_ABOVE_M
        on_prop = any(np.all(p[:2] > lo) and np.all(p[:2] < hi) for lo, hi in boxes)
        clear = math.inf if stick is None else segment_distance(p[:2], stick[0][:2], stick[1][:2])
        if not on_prop and clear >= REST_STICK_CLEAR_M:
            return p
        if best is None or (not on_prop, clear) > best[0]:
            best = ((not on_prop, clear), p)
    return best[1]


def rest_steps(scene: FruitScene, side: str, skewer: str | None = None) -> list[dict]:
    """The free hand rests on the worktop beside his hip while the other hand holds the skewer, palm down and
    nearly flat, its lowest point REST_HAND_GAP_M above the worktop (lightly, not pressing), the elbow by his side.
    Before, it waited at chest height over the worktop (ready_point), palm down with the elbow out, through the rest
    of the skill and the next ones (~20 s of a serve). It stays engaged there (both hands are solved together, so the
    held skewer keeps the joint-speed cap of a two-hand move); the next reach rises straight up from the worktop."""
    state = {}

    def prepare(h):
        p = rest_point(scene, h, side, skewer)
        state["p"] = p
        nat = h.natural
        nat.prepare_bowl_hand(side)
        stored = nat.bowl_grasps.get(side, (None, h.body.closure[side]))[1]
        R = grasp_search.pinch_rotation(nat.index_pinches[side], float(h.body.closure[side]), grasp_search.heading(h, side, p), REST_TILT_DEG)
        grasp_search.set_grasp(h, side, R, stored)

    def over(h):
        return state["p"]

    def down(h):
        from cooke.kitchen.props import geom_points

        here = h.frame.world_point(h.body.pinch(side))
        low = float(geom_points(scene.model, scene.data, h.hand_geoms[side])[:, 2].min())
        gap = REST_HAND_GAP_M + (.005 if motion_settings.NATURAL_SELF_CLEARANCE else 0.)
        drop = low - (scene.worktop_z() + gap)
        if abs(drop) < 0.004:
            return None
        return here - np.array([0.0, 0.0, float(np.clip(drop, -0.03, 0.10))])

    return [
        dict(kind="call", fn=prepare),
        dict(kind="steps", name="rest the hand on the table", steps=[goto(over, lambda h: side)]),
        settle(side, tol=0.008, timeout=0.8),
        dict(kind="steps", name="rest the hand on the table", steps=[goto(down, lambda h: side)]),
        settle(side, tol=0.006, timeout=0.6),
        dict(kind="steps", name="rest the hand on the table", steps=[goto(down, lambda h: side)]),
    ]


def lift_off_rest(scene: FruitScene, side: str, name: str) -> list[dict]:
    """Clear the free hand before walking; keep the later planned stance intact."""

    def prepare(h):
        if not motion_settings.NATURAL_REACH or h.body.held[side] is not None or h.body.engaged[side] is not None:
            return
        here = h.body.pinch(side)
        if here[2] >= h.table[0] + .08:
            return
        retreat = min(.15, max(0., h.table[1] + .14 - here[1]))
        if retreat > .001:
            stance = np.asarray(h.natural.stance(), float)
            goal = stance.copy()
            goal[:2] -= retreat * np.array([math.cos(stance[2]), math.sin(stance[2])])
            if not h.natural.stance_ok(goal):
                raise sk.SkillError("no clear backward step before lifting the free hand")
            h.queue[:0] = forced_stance_phases(scene, lambda hh: goal, side, "step back before lifting the free hand")
        closure = h.natural.bowl_grasps.get(side, (None, h.body.closure[side]))[1]
        forward = h.frame.world_rotation(h.body.T[:3, :3])[:, 0]
        grasp_search.set_grasp(h, side, grasp_search.pinch_rotation(h.natural.index_pinches[side], closure, forward), closure)
        h.smooth_grasp_motion, h.slow_approach = True, True

    def up(h):
        here = h.frame.world_point(h.body.pinch(side))
        top = scene.worktop_z() + (max(REST_LIFT_M, .10) if motion_settings.NATURAL_REACH else REST_LIFT_M)
        if ((h.body.engaged[side] is None and not motion_settings.NATURAL_REACH)
                or h.body.held[side] is not None or here[2] > top - .02):
            return None
        return np.r_[here[:2], top]

    return [*([dict(kind="call", fn=prepare)] if motion_settings.NATURAL_REACH else []),
            dict(kind="steps", name=name, steps=[goto(up, lambda h: side)])]


def holder_grasp_variants(rolls):
    """Move the physical pinch back along the paddle, preserving its hand frame."""
    pinch = V2_PINCH_IN_SKEWER - np.array([motion_settings.HOLDER_HANDLE_RETREAT_M, 0., 0.])
    return [(Rotation.from_euler("x", r, degrees=True).as_matrix() @ V2_GRASP_IN_SKEWER,
             Rotation.from_euler("x", r, degrees=True).as_matrix() @ pinch, r) for r in rolls]


def level_hold_phases(scene: FruitScene, skewer: str, side: str, info: dict, grasp_roll: float) -> list[dict]:
    """The end of a skewer pick, the stick already lifted clear: up over the other paddles, turned level, down to his
    hold (the threading station with THREAD_STATION) and, with NATURAL_REACH, back to his home stance. Moved out of
    plan_pick_skewer_holder unchanged so the table pick (TABLE_PICK) ends the same way."""

    def roll_x(deg):
        return Rotation.from_euler("x", deg, degrees=True).as_matrix()

    turn = {}

    def plan_turn(hh):
        """The wrist rotation and pinch point that leave the stick exactly where the flat pick leaves it (v2's hold,
        measured: the stick level along HOLDER_STICK_YAW_DEG, the paddle flat, its middle HOLDER_HANDLE_BACK_M behind
        his usual pinch point), so every later skill sees the stick it was tuned for. The grasp is fixed in the hand,
        so the wrist turns with it: R_hand = R_stick_target R_stick_now^T R_hand_now. Of the paddle face up or down,
        the one his body holds with the least lean."""
        closure = hh.natural.bowl_grasps[side][1]
        R_now = (grasp_search.actual_wrist(hh, side) if motion_settings.PALM_APPROACH
                 else hh.frame.world_rotation(hh.natural.bowl_grasps[side][0]))
        b = scene.body(skewer)
        R_sk = scene.data.xmat[b].reshape(3, 3).copy()
        c, _, _, _, _ = scene.handle(skewer)
        pinch_in_sk = R_sk.T @ (grasp_search.measured_pinch(hh, side) - c)
        stick_yaw = station_pose()[3] if motion_settings.THREAD_STATION else HOLDER_STICK_YAW_DEG
        d = np.array([math.cos(math.radians(stick_yaw)), math.sin(math.radians(stick_yaw)), 0.0])
        if motion_settings.THREAD_STATION:
            sx, sy, s_up, _, _ = station_pose()
            handle_at = np.r_[sx, sy, scene.worktop_z() + s_up] - d * HOLDER_HANDLE_BACK_M - [0, 0, 0.0075]
            info["thread_station"] = station_info()
        else:
            handle_at = np.r_[hold_at(), scene.worktop_z() + hold_above()] - d * HOLDER_HANDLE_BACK_M - [0, 0, 0.0075]
        if motion_settings.NATURAL_REACH:
            handle_at = stance_relative_point(hh, handle_at)
        z = np.array([0.0, 0.0, 1.0])
        R_target = np.stack([d, np.cross(z, d), z], axis=1) @ roll_x(-grasp_roll)
        if motion_settings.POSE:
            n_h = np.cross(z, d)
            pitch = station_pose()[4] if motion_settings.THREAD_STATION else POSE_HOLD_PITCH_DEG
            R_target = Rotation.from_rotvec(-math.radians(pitch) * n_h / np.linalg.norm(n_h)).as_matrix() \
                @ R_target
        R = R_target @ R_sk.T @ R_now
        point = handle_at + R_target @ pinch_in_sk
        miss, lean = grasp_search.ik_probe(hh, side, point, R, closure)
        turn.update(R0=R_now, R=R, closure=closure, point=point)
        info.update(hold_probe_miss_mm=round(miss * 1000, 1), hold_probe_lean_deg=round(lean, 1),
                    hold_pitch_target_deg=POSE_HOLD_PITCH_DEG if motion_settings.POSE else 0.)

    def clear_above(hh):
        """Up over its own side of the cup until the hand is HOLDER_CLEAR_M over the other paddles' tops: the stick
        is then turned level up there, above them (a skewer turned at the cup's height swept the paddle that leans
        toward him in a run)."""
        tops = [scene.top(n) for n in PERSON_SKEWERS if n != skewer and scene_queries.in_holder(scene, n) is not None]
        p = hh.frame.world_point(hh.body.pinch(side)).copy()
        turn["high"] = np.r_[p[:2], max([p[2], *[t + HOLDER_CLEAR_M for t in tops]])]
        return turn["high"]

    def turned(frac):
        def target(hh):
            from scipy.spatial.transform import Slerp

            R = Slerp([0.0, 1.0], Rotation.from_matrix([turn["R0"], turn["R"]]))(frac).as_matrix()
            grasp_search.set_grasp(hh, side, R, turn["closure"])
            return turn["high"]

        return target

    def toward_hold(frac):
        """Over to above his hold at the height it turned at, then down (the hand stays above the other paddles
        until it is clear of the cup)."""

        def target(hh):
            over = np.r_[turn["point"][:2], turn["high"][2]]
            return (1 - frac) * turn["high"] + frac * over if frac <= 1.0 else turn["point"]

        return target

    phases = [
        dict(kind="steps", name="the handle: up, clear of the other skewers", steps=[goto(clear_above, lambda hh: side)]),
        dict(kind="call", fn=plan_turn),
        dict(kind="steps", name="turn it level up there",
             steps=[goto(turned(f), lambda hh: side) for f in (0.35, 0.7, 1.0)]),
        dict(kind="steps", name="bring it down in front of you",
             steps=[goto(toward_hold(f), lambda hh: side) for f in (0.5, 1.0, 2.0)]),
        settle(side, timeout=1.0),
    ]  # fmt: skip
    if motion_settings.THREAD_STATION and motion_settings.NATURAL_REACH:
        phases += [*forced_stance_phases(scene, lambda hh: np.asarray(hh.natural.home, float).copy(), side,
                                         "step back to your board with the skewer"),
                   settle(side, timeout=1.0)]
    return phases


def plan_pick_skewer_holder(scene: FruitScene, h, skewer: str) -> tuple[list[dict], dict]:
    """v3: take a skewer out of his holder as a pencil from a cup. The left hand comes over the paddle from above,
    pinches it just below its top end (thumb and index on its two faces, never thumb-down), draws it up along its own
    line (it stands through a hole in the holder's insert) until the tip is clear, then brings it in front of him and turns the wrist so the stick lies level across his
    front (tip toward his right and a little toward him, as after the flat pick). The stick's direction and the
    wrist's roll about it are chosen by his body's solver: the least turn he holds upright."""
    side = SKEWER_HAND
    info = dict(item=skewer, hand=side, source=scene_queries.in_holder(scene, skewer))
    paddle = [scene.rule.skewers[scene.k_of(skewer)].handle]

    def roll_x(deg):
        return Rotation.from_euler("x", deg, degrees=True).as_matrix()

    wide_rolls = HOLDER_WIDE and motion_settings.NATURAL_REACH and HOLDER_STANCE_SEARCH
    rolls = (HOLDER_WIDE_ROLLS if wide_rolls else (0.0,)) if motion_settings.NATURAL_REACH else HOLDER_GRASP_ROLLS
    variants = holder_grasp_variants(rolls)
    b = scene.body(skewer)
    c0, _, _, _, _ = scene.handle(skewer)
    R_sk0 = scene.data.xmat[b].reshape(3, 3).copy()
    best = None
    h.natural.prepare_bowl_hand(side)
    closure0 = h.natural.index_pinches[side].closure_for(2 * float(scene.model.geom_size[paddle[0], 2]) + 0.003)
    probes = {}
    for k_var, (R_rel, p_rel, roll) in enumerate(variants):
        miss, lean = probes[k_var] = grasp_search.ik_probe(h, side, c0 + R_sk0 @ p_rel, R_sk0 @ R_rel, closure0)
        cost = abs(lean) + 0.1 * min(abs(roll), abs(180.0 - abs(roll))) + 1000.0 * max(0.0, miss - 0.004)
        if best is None or cost < best[0]:
            best = (cost, k_var, miss, lean)
    wide = None
    if motion_settings.NATURAL_REACH and HOLDER_STANCE_SEARCH and HOLDER_WIDE:
        lift_axis = -scene.stick(skewer)[1]
        order = sorted(range(len(variants)), key=lambda k: abs(variants[k][2]))
        for k in order:
            R_k, p_k, _ = variants[k]
            goal, trials = holder_stance(scene, h, side, c0 + R_sk0 @ p_k, R_sk0 @ R_k, closure0, lift_axis)
            wide = (k, goal, (wide[2] if wide else []) + [dict(roll_deg=variants[k][2], trials=trials)])
            if goal is not False:
                break
        if wide[1] is False and HOLDER_STANCE_FINE:
            for k in order:
                R_k, p_k, _ = variants[k]
                goal, trials = holder_stance(scene, h, side, c0 + R_sk0 @ p_k, R_sk0 @ R_k, closure0, lift_axis,
                                             fine=True)  # fmt: skip
                wide = (k, goal, wide[2] + [dict(roll_deg=variants[k][2], fine=True, trials=trials)])
                if goal is not False:
                    break
        best = (best[0], wide[0], *probes[wide[0]])
    R_rel, p_rel, grasp_roll = variants[best[1]]
    info.update(grasp_roll_deg=grasp_roll, grasp_probe_lean_deg=round(best[3], 1),
                grasp_probe_miss_mm=round(best[2] * 1000, 1),
                handle_retreat_m=motion_settings.HOLDER_HANDLE_RETREAT_M)  # fmt: skip

    def grab_local(sc):
        c, _, _, _, _ = sc.handle(skewer)
        R_sk = sc.data.xmat[b].reshape(3, 3)
        return R_sk.T @ (c + R_sk @ p_rel - sc.data.xpos[b])

    def grasp_rotation(hh):
        return scene.data.xmat[b].reshape(3, 3) @ R_rel

    phases = top_pick(scene, skewer, side, info, pad_above=HANDLE_PAD_ABOVE_M, geoms=paddle, grab_local=grab_local,
                      grasp_rotation=grasp_rotation, hover_m=HOLDER_HOVER_M, name="the handle")  # fmt: skip
    if motion_settings.NATURAL_REACH and HOLDER_STANCE_SEARCH:
        lift_axis = -scene.stick(skewer)[1]
        if wide is not None:
            goal, trials = wide[1], wide[2]
        else:
            goal, trials = holder_stance(scene, h, side, c0 + R_sk0 @ p_rel, R_sk0 @ R_rel, closure0, lift_axis)
        info["holder_stance_trials"] = trials
        if goal is False:
            raise sk.SkillError(f"no natural stance reaches {skewer} in the holder")
        if goal is None:
            phases = [ph for ph in phases if ph["kind"] != "stance"]
            info["natural_holder_stance"] = None
        else:
            phases[:1] = forced_stance_phases(scene, lambda hh: goal, side, "step toward the holder")
            info["natural_holder_stance"] = goal.tolist()
    elif motion_settings.NATURAL_REACH:
        goal = grasp_search.stance_goal(h, 0.0, 0.4)
        if not h.natural.stance_ok(goal):
            raise sk.SkillError("no clear stance beside the skewer holder")
        phases[:1] = forced_stance_phases(scene, lambda hh: goal, side, "step beside the holder")
        info["natural_holder_stance"] = goal.tolist()
    lift = {}

    def drawn_up(frac):
        """Out along the stick's own line (it stands through a hole in the holder's insert), not straight up."""

        def target(hh):
            if "from" not in lift:
                _, axis, _, _ = scene.stick(skewer)
                lift.update(start=hh.frame.world_point(hh.body.pinch(side)), up=-axis)
                lift["from"] = True
            return lift["start"] + lift["up"] * HOLDER_LIFT_M * frac

        return target

    def away(hh):
        """Then out over its own side of the cup (the way its paddle leaned) and a little higher before it turns: the
        other skewers stand 15 cm above the insert, and a low tip swung across the cup knocked them (v3 first try)."""
        out = np.r_[lift["up"][:2], 0.0]
        out /= max(np.linalg.norm(out), 1e-9)
        return lift["start"] + lift["up"] * HOLDER_LIFT_M + out * HOLDER_AWAY_M + np.array([0.0, 0.0, 0.05])

    up = next(i for i, ph in enumerate(phases) if ph.get("name", "").endswith("straight up"))
    phases[up : up + 1] = [
        dict(kind="steps", name="the handle: draw it up out of the holder, along the stick",
             steps=[goto(drawn_up(f), lambda hh: side) for f in (0.35, 0.7, 1.0)]),
        dict(kind="steps", name="the handle: away from the holder", steps=[goto(away, lambda hh: side)]),
    ]  # fmt: skip
    phases += level_hold_phases(scene, skewer, side, info, grasp_roll)
    return phases, info


def holder_lean_reason(scene: FruitScene, skewer: str) -> str:
    """'' or why ``skewer`` standing in a holder is not picked from it (HOLDER_MAX_LEAN_DEG)."""
    if motion_settings.HOLDER_MAX_LEAN_DEG is None:
        return ""
    lean = 90.0 - scene.level_deg(skewer)
    return f"{skewer} has tipped over in the holder ({lean:.0f} deg)" if lean > motion_settings.HOLDER_MAX_LEAN_DEG else ""


def table_skewer_reason(scene: FruitScene, skewer: str) -> str:
    """'' if ``skewer`` lies empty and flat on the table near his side (TABLE_PICK), else why not."""
    if not motion_settings.TABLE_PICK:
        return "table picks are off"
    if scene.on(skewer):
        return f"{skewer} is not empty"
    if scene_queries.in_holder(scene, skewer) is not None and scene.level_deg(skewer) > TABLE_PICK_MAX_TILT_DEG:
        return f"{skewer} is standing in the holder"
    if scene.inside_xy(skewer, PLATE):
        return f"{skewer} is not lying on the table"
    if scene.body("board_robot") >= 0 and scene.inside_xy(skewer, "board_robot"):
        return f"{skewer} lies on the robot's board"
    c = scene.centre(skewer)
    if scene.level_deg(skewer) > TABLE_PICK_MAX_TILT_DEG or c[2] > scene.worktop_z() + TABLE_PICK_ABOVE_M:
        return f"{skewer} is not lying flat on the table"
    if np.linalg.norm(c[:2] - scene.centre(BOARD)[:2]) > TABLE_PICK_FROM_BOARD_M:
        return f"{skewer} lies on the table out of reach"
    return ""


def plan_pick_skewer_table(scene: FruitScene, h, skewer: str) -> tuple[list[dict], dict]:
    """TABLE_PICK: pick an empty skewer lying on the table by its paddle with the flat pick's grasp in the skewer's frame
    (V2_GRASP_IN_SKEWER, paddle face up, or turned 180 deg about the stick for face down), as the holder pick does, so
    the levelled stick sits in his hand as after any other pick; step toward it if needed (holder_stance), lift it
    clear of the plate's skewers, then level it at his hold and step back home (level_hold_phases). The first try,
    with the generic top pinch (fingers along his reach), left the stick 56 deg off level and swept the plate."""
    why = table_skewer_reason(scene, skewer)
    if why:
        raise sk.SkillError(why)
    if not (motion_settings.NATURAL_REACH and HOLDER_STANCE_SEARCH):
        raise sk.SkillError("table picks need the natural reach and stance search")
    side = SKEWER_HAND
    info = dict(item=skewer, hand=side, source="table")
    paddle = [scene.rule.skewers[scene.k_of(skewer)].handle]
    b = scene.body(skewer)
    c0, _, _, _, _ = scene.handle(skewer)
    R_sk0 = scene.data.xmat[b].reshape(3, 3).copy()
    h.natural.prepare_bowl_hand(side)
    closure0 = h.natural.index_pinches[side].closure_for(2 * float(scene.model.geom_size[paddle[0], 2]) + 0.003)
    tried, chosen = [], None
    for R_rel, p_rel, roll in holder_grasp_variants((0.0, 180.0)):
        goal, trials = holder_stance(scene, h, side, c0 + R_sk0 @ p_rel, R_sk0 @ R_rel, closure0,
                                     np.array([0.0, 0.0, 1.0]), TABLE_PICK_MAX_LEAN_DEG, TABLE_PICK_FORWARDS)  # fmt: skip
        tried.append(dict(roll_deg=roll, trials=trials))
        if goal is not False:
            chosen = (R_rel, p_rel, roll, goal)
            break
    info["table_stance_trials"] = tried
    if chosen is None:
        flat = [t for r in tried for t in r["trials"]]
        best = min(flat, key=lambda t: (t["worst_miss_mm"], t["max_lean_deg"]), default=None)
        raise sk.SkillError(f"{skewer} lies on the table out of reach" + (
            f" (closest: {best['worst_miss_mm']:.0f} mm short, {best['max_lean_deg']:.0f} deg lean)" if best else ""))
    R_rel, p_rel, roll, goal = chosen
    info["grasp_roll_deg"] = roll

    def grab_local(sc):
        c, _, _, _, _ = sc.handle(skewer)
        R_sk = sc.data.xmat[b].reshape(3, 3)
        return R_sk.T @ (c + R_sk @ p_rel - sc.data.xpos[b])

    def grasp_rotation(hh):
        return scene.data.xmat[b].reshape(3, 3) @ R_rel

    phases = top_pick(scene, skewer, side, info, pad_above=HANDLE_PAD_ABOVE_M, geoms=paddle, grab_local=grab_local,
                      grasp_rotation=grasp_rotation, lift_to=lambda hh: scene.worktop_z() + TABLE_PICK_LIFT_M,
                      name="the handle")  # fmt: skip
    if goal is None:
        phases = [ph for ph in phases if ph["kind"] != "stance"]
        info["table_stance"] = None
    else:
        phases[:1] = forced_stance_phases(scene, lambda hh: goal, side, "step toward the skewer")
        info["table_stance"] = goal.tolist()
    phases += level_hold_phases(scene, skewer, side, info, roll)
    return phases, info


def plan_pick_skewer(scene: FruitScene, h, skewer: str) -> tuple[list[dict], dict]:
    if scene_queries.held_skewer(scene, h) is not None:
        raise sk.SkillError(f"you already hold {scene_queries.held_skewer(scene, h)[0]}")
    if not scene.on(skewer) and scene_queries.in_holder(scene, skewer) in (HOLDERS["person"], HOLDERS["shared"]):
        if motion_settings.TABLE_PICK and not table_skewer_reason(scene, skewer):
            return plan_pick_skewer_table(scene, h, skewer)
        why = holder_lean_reason(scene, skewer)
        if why:
            raise sk.SkillError(why)
        return plan_pick_skewer_holder(scene, h, skewer)
    if motion_settings.TABLE_PICK and not scene.on(skewer) and not scene.inside_xy(skewer, BOARD, margin=0.05):
        return plan_pick_skewer_table(scene, h, skewer)
    if scene.on(skewer) or not scene.inside_xy(skewer, BOARD, margin=0.05):
        raise sk.SkillError(f"{skewer} is not lying empty on your board or standing in your holder")
    side = SKEWER_HAND
    info = dict(item=skewer, hand=side)

    def grab_local(sc):
        return handle_grab_local(sc, skewer)

    paddle = [scene.rule.skewers[scene.k_of(skewer)].handle]
    phases = top_pick(scene, skewer, side, info, pad_above=HANDLE_PAD_ABOVE_M, geoms=paddle, yaws=(0.0,),
                      grab_local=grab_local, lift_to=lambda hh: scene.worktop_z() + 0.10, name="the handle")  # fmt: skip

    def slide_out(hh):
        """2 cm out along the stick toward the handle end (over the board's edge) before lifting: a tucked finger
        just beyond the edge hooked under the board on a straight lift and flipped it."""
        _, axis, _, _ = scene.stick(skewer)
        return hh.frame.world_point(hh.body.pinch(side)) - axis * 0.02 + np.array([0.0, 0.0, 0.003])

    lift = next(i for i, p in enumerate(phases) if p.get("name", "").endswith("straight up"))
    phases[lift:lift] = [
        dict(kind="steps", name="slide it out over the edge", steps=[goto(slide_out, lambda hh: side)])
    ]

    def hold_point(hh):
        closure = hh.natural.bowl_grasps[side][1]
        R = grasp_search.pinch_rotation(hh.natural.index_pinches[side], closure, yaw_rotation(HOLD_YAW_DEG) @ [1.0, 0.0, 0.0])
        grasp_search.set_grasp(hh, side, R, closure)
        return np.r_[hold_at(), scene.worktop_z() + hold_above()]

    phases += [
        dict(kind="steps", name="hold it level in front of you", steps=[goto(hold_point, lambda hh: side)]),
        settle(side, timeout=1.0),
    ]
    return phases, info


def check_pick_skewer(scene: FruitScene, h, info: dict) -> tuple[bool, str]:
    skewer = info["item"]
    held = scene_queries.held_skewer(scene, h)
    if held is None or held[0] != skewer:
        return False, f"{skewer} is not held"
    level = scene.level_deg(skewer)
    c = scene.centre(skewer)
    base = scene.data.xpos[scene.model.body("base").id]
    up = c[2] - scene.worktop_z()
    front = 0.12 < c[0] - base[0] < 0.55 and abs(c[1] - base[1]) < 0.30 and up > 0.08
    ok = held_level_ok(scene, skewer) and front
    return ok, f"{skewer} held in the {'left' if held[1] == 'l' else 'right'} hand, {level:.0f} deg from level, " + (
        "in front of you" if front else f"not in front of you (centre {np.round(c, 3).tolist()})"
    )


def slot_centre(scene: FruitScene, skewer: str, piece: str, grip=None) -> float:
    """Axial coordinate where ``piece``'s centre stops: FIRST_GAP_M from the paddle (or from the person's skewer hand,
    ``grip`` its pinch in world, when he holds the bare stick), or STACK_GAP_M short of the piece nearest the tip
    already on the stick."""
    _, _, _, back = scene.stick(skewer)
    _, _, half_h, _, _ = scene.handle(skewer)
    near = back + 2 * half_h + FIRST_GAP_M
    if grip is not None:
        extra = motion_settings.GRIP_EXTRA_CLEARANCE_M if motion_settings.NATURAL_SELF_CLEARANCE else 0.
        near = max(near, stick_coord(scene, skewer, grip)[0] + station_grip_gap_m() + extra)
    stack_gap = STACK_GAP_M + (.015 if motion_settings.NATURAL_SELF_CLEARANCE else 0.)
    if motion_settings.TIP_CAPACITY_GAP and motion_settings.NATURAL_SELF_CLEARANCE:
        largest = max(scene.half_len(name) for name in scene.pieces)
        budget = (scene.stick(skewer)[2] - station_tip_margin_m() - near - 8 * largest) / 3
        stack_gap = min(stack_gap, max(STACK_GAP_M, budget))
    for other_piece in scene.on(skewer):
        if other_piece == piece:
            continue
        s, _ = stick_coord(scene, skewer, scene.plug_pose(other_piece)[0])
        gap = stack_gap
        if motion_settings.TIP_CAPACITY_GAP and motion_settings.NATURAL_SELF_CLEARANCE:
            available = (scene.stick(skewer)[2] - station_tip_margin_m() - 2 * scene.half_len(piece)
                         - s - scene.half_len(other_piece))
            gap = min(gap, max(STACK_GAP_M, available))
        near = max(near, s + scene.half_len(other_piece) + gap)
    return near + scene.half_len(piece)


def seating_observation(scene, skewer, piece, grip):
    """Measured release readiness; this does not change the physical success rule."""
    axial, lateral = stick_coord(scene, skewer, scene.plug_pose(piece)[0])
    remaining = axial - slot_centre(scene, skewer, piece, grip)
    tip_margin = scene.stick(skewer)[2] - axial - scene.half_len(piece)
    ready = (scene.pierced_by(piece) == skewer and -.004 <= remaining < .004
             and lateral < LINE_TOL_M and tip_margin >= 0.)
    return dict(ready=bool(ready), remaining_mm=round(remaining * 1000, 3),
                lateral_mm=round(lateral * 1000, 3), tip_margin_mm=round(tip_margin * 1000, 3))


def assisted_thread_fingers(scene, h, side, piece, skewer, info):
    """After physical piercing, reshape fingers while the existing carry holds fruit.

    Select a closure by native hand/prop distances along the proposed axial push.
    Play a guarded finger-only transition; no attachment, prop or mask changes.
    """
    if (scene.pierced_by(piece) != skewer or piece not in h.attached
            or skewer not in h.attached
            or scene.robot_touched().intersection([skewer, piece, *scene.on(skewer)])):
        return []
    from cooke.tasks.fruit_skewer.person_assistance import HumanAxialSupport

    contact_query = getattr(h, "finger_assistance_contacts", None)
    if contact_query is None:
        contact_query = h.finger_assistance_contacts = HumanAxialSupport()
    if contact_query.robot_contacts(scene).intersection([skewer, piece, *scene.on(skewer)]):
        return []
    from cooke.tasks.fruit_skewer.grasp_clearance import PinchClearance

    query = PinchClearance(scene, h, side)
    body = h.body
    start = float(body.closure[side])
    rotation = grasp_search.actual_wrist(h, side)
    pinch = h.natural.index_pinches[side]
    local = pinch.at(start)[0]
    point = grasp_search.measured_pinch(h, side)
    centre, axis, _, _ = scene.stick(skewer)
    axial = float((scene.plug_pose(piece)[0] - centre) @ axis)
    travel = min(0., slot_centre(scene, skewer, piece, grasp_search.measured_pinch(h, other(side))) - axial)
    trials = []
    for closure in dict.fromkeys([start, *[float(np.clip(start+d, .05, .95))
                                          for d in (-.15, .15, -.3, .3)]]):
        at = point + rotation @ (pinch.at(closure)[0] - local)
        gap = min(query.gap(piece, at + fraction * travel * axis, rotation, closure,
                            heights=(0.,)) for fraction in (0., .25, .5, .75, 1.))
        trials.append(dict(closure=closure, gap_mm=gap*1000))
    info["assisted_finger_trials"] = trials
    candidates = sorted(trials, key=lambda t: (-t["gap_mm"], abs(t["closure"]-start)))
    saved = body.save()
    for trial in candidates:
        target = trial["closure"]
        if abs(target-start) < 1e-6:
            break
        if trial["gap_mm"] < 1.:
            continue
        body.restore(deepcopy(saved))
        frames = []
        for fraction in np.linspace(0., 1., 41)[1:]:
            u = fraction*fraction*(3.-2.*fraction)
            body.closure[side] = start + u*(target-start)
            body.ik.set_fingers(side, h.natural.finger_pose(side))
            mujoco.mj_kinematics(body.ik.m, body.ik.d)
            frames.append(body.joints())
        check = query.trajectory_gap(frames, body.names, [skewer, *scene.on(skewer)], other(side),
                                     allow_hand_contact=[skewer])
        trial["transition"] = check
        if check["gap_mm"] < 1.:
            continue
        body.engaged[side] = body.pinch(side).copy()
        old_rotation, _ = h.natural.bowl_grasps[side]
        h.natural.bowl_grasps[side] = (old_rotation, target)
        h.natural._set_pending([h.natural.stance()] * len(frames), None, frames)
        info["assisted_finger_closure"] = dict(before=start, after=target)
        return frames
    body.restore(saved)
    return []


def thread_wrist_rotation(R_now, opposition, chan, axis, want_yaw):
    """Carry a grasped channel onto the stick using execution's yaw/tilt rule."""
    opp = R_now @ opposition
    base = wrap180(yaw_of(axis) - yaw_of(chan))
    turn = min(
        (base + n * 180.0 for n in (-1, 0, 1)), key=lambda t: abs((yaw_of(opp) + t - want_yaw + 180.0) % 360.0 - 180.0)
    )
    R = yaw_rotation(turn) @ R_now
    if motion_settings.POSE:
        c = yaw_rotation(turn) @ chan
        target = axis if float(c @ axis) > 0 else -axis
        R = Rotation.align_vectors([target], [c])[0].as_matrix() @ R
    return R, turn


def turn_to_stick(scene: FruitScene, h, side: str, piece: str, skewer: str, want_yaw: float,
                  roll_deg: float = 0.) -> np.ndarray:
    """Turn the measured wrist so the held fruit channel lies along the stick."""
    _, chan = scene.plug_pose(piece)
    _, axis, _, _ = scene.stick(skewer)
    R_now = grasp_search.actual_wrist(h, side)
    opposition = h.natural.index_pinches[side].at(h.natural.bowl_grasps[side][1])[1]
    rotation, yaw = thread_wrist_rotation(R_now, opposition, chan, axis, want_yaw)
    return rolled_thread_frame(rotation, np.zeros(3), axis, roll_deg)[0], yaw
