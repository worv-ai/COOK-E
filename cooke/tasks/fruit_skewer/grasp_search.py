from __future__ import annotations

import itertools
import math
import os
from contextlib import contextmanager
from copy import deepcopy
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from cooke.human import human_skills as sk

from cooke.tasks.fruit_skewer import motion_settings
from cooke.tasks.fruit_skewer.motion_settings import (
    PERSON_SKEWERS, FINE_FORWARDS, FINE_LATERALS, FRUIT_GRASP_TILT_DEG, GRASP_YAWS, GRIP_GAP_M, HOLDERS,
    HOLDER_LIFT_M, HOLDER_PROBE_HOME, HOLDER_STANCE_FORWARDS, HOLDER_STANCE_LATERALS,
    HOLDER_STANCE_MAX_LEAN, HOLDER_WIDE, HOLD_ABOVE_M, HOLD_AT, KINDS, LEAN_RANGE, LEGACY_MAX_SPEED,
    LEGACY_MIN_STEP_S, LEVEL_DEG, NATURAL_GRASP, NATURAL_REACH_FALLBACK, NEAR_LEAN_RANGE, PAD_ABOVE_M,
    PINCH_TILT_DEG, PLATE, POSE_HOLD_ABOVE_M, POSE_HOLD_AT, POSE_RELAXED_NEAR_LEAN_DEG,
    POSE_SHOULDER_ROLL_DEG, POSE_WRIST_PITCH_DEG, PREFIX, PRE_AUDIT_EDGE_GAP_M, PRE_AUDIT_FOOTPRINT,
    PRE_AUDIT_KEPT_MAX_M, PUSH_YAW_RANGE, SKEWER_HAND, STATION_CARRY_LEFT_M, STATION_CARRY_MAX_FWD_M,
    STATION_LOCAL, STATION_POSE_DEFAULT, STATION_PUSH_WINDOW_DEFAULT, STEP_LIFT_M, THREAD_RETREAT_M,
    WALK_FAR_LEAN_MAX_DEG, WALK_FA_MODE, WALK_HAND_IN_M, WALK_HOME_M, WALK_MAX_LAT_M, WALK_MAX_TURN,
    WALK_MIN_M, WALK_TURN_GAIN, _pose_assistance,
)
from cooke.tasks.fruit_skewer import scene_queries
from cooke.tasks.fruit_skewer.scene_queries import FruitScene, other, station_bowl_gap_m, stick_coord


class pace_scope:
    """Without FRUIT_PERSON_LIVE_PACE: natural_human's old stance pace while the fruit person plans; restored after."""

    def __enter__(self):
        from cooke.human import natural_human as nh

        self.saved = None
        if not motion_settings.LIVE_PACE:
            self.saved = nh.MAX_SPEED, nh.MIN_STEP_S
            nh.MAX_SPEED, nh.MIN_STEP_S = LEGACY_MAX_SPEED, LEGACY_MIN_STEP_S
        return self

    def __exit__(self, *exc):
        if self.saved is not None:
            from cooke.human import natural_human as nh

            nh.MAX_SPEED, nh.MIN_STEP_S = self.saved
        return False


def tracked_target(h, side: str, point) -> np.ndarray:
    """The world arm target for a grasp or descent: the absolute point, or (ABSOLUTE_GOALS off) the point plus the
    hand's current tracking error. An actuator target only, no state writes."""
    if motion_settings.ABSOLUTE_GOALS:
        return np.asarray(point, float).copy()
    planned = h.frame.world_point(h.body.pinch(side))
    return np.asarray(point) + planned - h.measured_pinch(side)


def stiffen_arms(model, stiffness: float) -> None:
    """Scale the GR1's arm position drives (kp x stiffness, kv x sqrt: the damping ratio kept), as the launcher's
    scripted control already stiffens the waist (gr1_mobile_base.stiffen_waist, x8). The stock arm drives (kp 300)
    lag their targets by centimetres when the trunk leans for a reach, and a skewer held in the other hand then swung
    its pieces off. Only the human proxy's arms; the robot's drives are untouched."""
    from cooke.human.human_retarget import ARM

    if stiffness == 1.0:
        return
    for side in "lr":
        for j in ARM:
            a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_{j}")
            if a < 0:
                continue
            model.actuator_gainprm[a, 0] *= stiffness
            model.actuator_biasprm[a, 1] *= stiffness
            model.actuator_biasprm[a, 2] *= math.sqrt(stiffness)


def _floats(text, count, default):
    try:
        values = tuple(float(v) for v in str(text).split(","))
    except ValueError:
        return default
    return values if len(values) == count else default


def station_pose():
    """(x, y, up, stick_yaw_deg, pitch_deg) of the threading station (FRUIT_PERSON_STATION_POSE overrides)."""
    return _floats(os.environ.get("FRUIT_PERSON_STATION_POSE", ""), 5, STATION_POSE_DEFAULT)


def held_level_ok(scene, skewer: str) -> bool:
    """The held stick is at its intended tilt: within LEVEL_DEG of level, or of the station pitch (LEVEL_FROM_STATION)."""
    target = station_pose()[4] if motion_settings.LEVEL_FROM_STATION and motion_settings.THREAD_STATION else 0.0
    return abs(scene.level_deg(skewer) - abs(target)) < LEVEL_DEG


def station_push_window():
    return _floats(os.environ.get("FRUIT_PERSON_STATION_PUSH_WINDOW", ""), 2, STATION_PUSH_WINDOW_DEFAULT)


def station_push_ok(push_yaw: float) -> bool:
    """A planned push yaw (deg, any wrap) is inside the station's natural window."""
    lo, hi = station_push_window()
    p = (float(push_yaw) + 90.0) % 180.0 - 90.0
    return lo <= p <= hi or lo <= p + 180.0 <= hi or lo <= p - 180.0 <= hi


def station_turn_max() -> float:
    """Largest yaw (deg) the holding hand may turn the stick at the station to meet a fruit (0: fixed station)."""
    try:
        return float(np.clip(float(os.environ.get("FRUIT_PERSON_STATION_TURN_MAX_DEG", "0")), 0., 45.))
    except ValueError:
        return 0.


def station_turns() -> tuple:
    limit = station_turn_max()
    return (0., *(t for t in (-15., 15., -30., 30., -45., 45.) if abs(t) <= limit + 1e-9))


def station_push_ok_any(push_yaw: float) -> bool:
    """The push yaw is natural at the station itself or after one of the allowed small stick turns."""
    return any(station_push_ok(push_yaw + turn) for turn in station_turns())


def station_plan_budget_s() -> float:
    return float(os.environ.get("FRUIT_PERSON_STATION_PLAN_BUDGET_S", "240") or 0)


def station_park() -> tuple | None:
    """(back, left, up) metres the holding hand parks the skewer at while the other hand picks (station mode;
    FRUIT_PERSON_STATION_PARK, empty/unset: no parking, the existing lift/away rules apply)."""
    text = os.environ.get("FRUIT_PERSON_STATION_PARK", "")
    if not text:
        return None
    values = _floats(text, 3, None)
    return None if values is None else tuple(float(np.clip(v, -.15, .15)) for v in values)


def park_vector(h) -> np.ndarray:
    """The station park offset in world coordinates for his home facing (zero when parking is off)."""
    park = station_park()
    if park is None:
        return np.zeros(3)
    home_yaw = float(h.natural.home[2])
    fwd = h.frame.world_rotation(Rotation.from_euler("z", home_yaw).as_matrix())[:, 0]
    fwd = np.r_[fwd[:2], 0.0] / max(float(np.linalg.norm(fwd[:2])), 1e-9)
    left = np.array([-fwd[1], fwd[0], 0.0])
    return -park[0] * fwd + park[1] * left + np.array([0.0, 0.0, park[2]])


def station_carry_point(h, scene, side: str = "r") -> np.ndarray:
    """Station mode: before stepping back home after a far pick, pull the fruit hand in (forward distance capped,
    sideways into the band in front of his right chest, height kept), relative to his CURRENT stance, so the step
    does not sweep an outstretched hand across the holder, other bowls or the robot (v4 olive/pineapple runs)."""
    here = h.frame.world_point(h.body.pinch(side))
    p = h.frame.point(here)
    stance = np.asarray(h.natural.stance(), float)
    yaw = float(stance[2])
    fwd = np.array([math.cos(yaw), math.sin(yaw)])
    left = np.array([-fwd[1], fwd[0]])
    rel = p[:2] - stance[:2]
    f = min(float(rel @ fwd), STATION_CARRY_MAX_FWD_M)
    lat = float(np.clip(float(rel @ left), *STATION_CARRY_LEFT_M))
    xy = stance[:2] + f * fwd + lat * left
    return h.frame.world_point(np.r_[xy, p[2]])


def station_grip_gap_m() -> float:
    """Room left between the holding hand and the first piece (GRIP_GAP_M; station mode may set a shallower fill
    start with FRUIT_PERSON_STATION_GRIP_GAP_M so the 4th piece ends farther from the tip)."""
    text = os.environ.get("FRUIT_PERSON_STATION_GRIP_GAP_M", "") if motion_settings.THREAD_STATION else ""
    try:
        return float(np.clip(float(text), .015, GRIP_GAP_M)) if text else GRIP_GAP_M
    except ValueError:
        return GRIP_GAP_M


def station_tip_margin_m() -> float:
    """Shaft left free beyond the 4th piece's outer face (capacity spacing; .002 unchanged by default)."""
    text = os.environ.get("FRUIT_PERSON_STATION_TIP_MARGIN_M", "") if motion_settings.THREAD_STATION else ""
    try:
        return float(np.clip(float(text), .002, .05)) if text else .002
    except ValueError:
        return .002


def holder_stance(scene, h, side, point, rotation, closure, lift_axis, max_lean=None, forwards=None, fine=False):
    """Smallest stance (no step first) from which the holder grasp and its first draw-up point are reachable in a
    natural pose, the skewer's paddle then in front of his left shoulder (the fixed 0.4 m sidestep
    overshot the holder by ~27 cm). Returns (goal or None for no step, diagnostics). HOLDER_WIDE: laterals on both
    sides, from his current stance when he is away from home."""
    home = np.asarray(h.natural.home, float)
    anchor, laterals = home, HOLDER_STANCE_LATERALS
    if HOLDER_WIDE:
        now = np.asarray(h.natural.stance(), float)
        anchor = home if h.natural.near_home(now) else now
        laterals = sorted({v for x in HOLDER_STANCE_LATERALS for v in (x, -x)}, key=lambda v: (abs(v), -v))
    if fine:
        laterals, forwards = FINE_LATERALS, FINE_FORWARDS
    fwd = np.array([math.cos(anchor[2]), math.sin(anchor[2])])
    left = np.array([-fwd[1], fwd[0]])
    trials = []
    for forward in HOLDER_STANCE_FORWARDS if forwards is None else forwards:
        for lateral in laterals:
            goal = stance_goal(h, 0.0, lateral) if anchor is home else np.r_[anchor[:2] + lateral * left, anchor[2:]]
            goal = np.r_[goal[:2] + forward * fwd, goal[2:]]
            at_home = lateral == 0.0 and forward == 0.0 and anchor is home
            if at_home and HOLDER_PROBE_HOME:
                now_s = np.asarray(h.natural.stance(), float)
                if (np.linalg.norm(now_s[:2] - home[:2]) > 0.005
                        or abs(math.remainder(now_s[2] - home[2], 2 * math.pi)) > math.radians(2)):  # fmt: skip
                    at_home, goal = False, home.copy()
            if not at_home and not h.natural.stance_ok(goal):
                continue
            ok = True
            worst, leans = 0.0, []
            for target in (point, point + lift_axis * HOLDER_LIFT_M * 0.35):
                p2, R2 = (target, rotation) if at_home else probe_from(h, side, target, rotation, goal)
                miss, lean = ik_probe(h, side, p2, R2, closure)
                worst = max(worst, miss)
                leans.append(lean)
                ok = ok and natural_pose(miss, lean)
                cap = HOLDER_STANCE_MAX_LEAN if max_lean is None else max_lean
                if cap is not None:
                    ok = ok and lean <= cap
            trials.append(dict(lateral_m=lateral, forward_m=forward, ok=bool(ok), worst_miss_mm=round(worst * 1000, 2),
                               max_lean_deg=round(max(leans), 1), **({"fine": True} if fine else {})))
            if ok:
                return (None if at_home else goal), trials
    return False, trials


def local_station_clearance(scene, h, skewer, goal) -> float:
    """Least distance (m) from the held stick and its pieces, carried to stance ``goal`` at the same body-relative
    pose, to the bowls, loose fruit, holder and its skewers, plate and robot (sampled points vs geometry boxes)."""
    centre, axis, tip, back = scene.stick(skewer)
    points = [centre + axis * t for t in np.linspace(back, tip, 25)]
    points += [scene.plug_pose(n)[0] for n in scene.on(skewer)]
    moved = np.asarray([point_after_stance(h, p, goal) for p in points])
    boxes = []
    names = [f"bowl_{k}" for k in KINDS if scene.body(f"bowl_{k}") >= 0]
    names += [n for n in scene.pieces if scene.in_bowl(n)]
    names += [n for n in ("holder_shared", PLATE) if scene.body(n) >= 0]
    names += [n for n in scene.skewers if n != skewer and scene_queries.in_holder(scene, n) is not None]
    for n in names:
        boxes.append(scene.box(n))
    m, d = scene.model, scene.data
    for g in range(m.ngeom):
        if (m.geom(g).name or "").startswith("yam_") and (m.geom_contype[g] or m.geom_conaffinity[g]):
            r = d.geom_xmat[g].reshape(3, 3)
            half = np.abs(r) @ m.geom_aabb[g, 3:]
            c = d.geom_xpos[g] + r @ m.geom_aabb[g, :3]
            boxes.append((c - half, c + half))
    best = math.inf
    for lo, hi in boxes:
        gap = np.linalg.norm(np.maximum(np.maximum(lo - moved, moved - hi), 0.0), axis=1)
        best = min(best, float(gap.min()))
    return best


def station_info():
    x, y, up, yaw, pitch = station_pose()
    return dict(mode="fixed_chest_station_v1", handle_xy_home=[x, y], above_worktop_m=up, stick_yaw_deg=yaw,
                tip_up_deg=pitch, push_window_deg=list(station_push_window()), max_stick_turn_deg=station_turn_max(),
                plan_budget_s=station_plan_budget_s(), bowl_gap_required_mm=round(station_bowl_gap_m() * 1000, 3),
                park_back_left_up_m=station_park(), grip_gap_m=station_grip_gap_m(), local_station=STATION_LOCAL,
                tip_margin_m=station_tip_margin_m())


def pose_assistance_active():
    active = _pose_assistance.get()
    return motion_settings.ASSIST_POSE if active is None else active


def thread_wrist_tolerance():
    return 8. if pose_assistance_active() else 5.


@contextmanager
def assisted_pose_scope(h):
    active = motion_settings.ASSIST_POSE or (motion_settings.ASSIST_POSE_FALLBACK and getattr(h, "assisted_pose_fallback", False))
    token = _pose_assistance.set(active)
    try:
        yield
    finally:
        _pose_assistance.reset(token)


def reach_assistance(result: str, info: dict, holding: list) -> dict | None:
    """His assistance row for an out-of-reach failure (None for any other failure). The serve that finds no plate spot
    clear of the partner asks the partner to clear the plate."""
    text = str(result).lower()
    if "serving spot" in text and "clear of" in text:
        return dict(reason="plate_blocked", target="plate", holding=holding,
                    request="Ask your partner to move its arm or the items off the serving plate so you can serve.",
                    retry_when="The plate area clears.")
    if not any(k in text for k in ("unreachable", "out of reach", "grasp rejected", "actual hand is")):
        return None
    target = info.get("on" if holding else "item") or info.get("item")
    from cooke.tasks.fruit_skewer.live_person import plain_name

    label = (plain_name(target) or "the item").removeprefix("a ").removeprefix("the ")
    return dict(reason="approach_plan_failed", target_description=label, target=target, holding=holding,
                explanation="The attempted hand approach could not be planned. The object may be reachable "
                            "through another approach.",
                request=("Ask your partner to bring the destination within your reach or help place the held item."
                         if holding else f"Ask your partner to bring the {label} closer to your side of the table."),
                retry_when="The target position or available access changes.")  # fmt: skip


def robot_carried(scene) -> set:
    """Items the robot's jaw lifts now (fruit_skewer.state's ``held_robot``) and the pieces on a skewer it lifts."""
    from cooke.tasks.fruit_skewer.state import LIFTED_M

    out = set()
    for n in scene.robot_pinched():
        if scene.body(n) >= 0 and float(scene.box(n)[0][2]) > scene.worktop_z() + LIFTED_M:
            out.add(n)
            if n in scene.skewers:
                out.update(scene.on(n))
    return out


def let_go_seated(h) -> list[dict]:
    """The let-go a done task still owes (the retry's return_empty_hands): with the attach a seated piece leaves
    h.attached at capture, so after an unreachable push the hand still pinched it and every later SkewerPiece could not
    start, "the right hand is not free" (communication-off latency-aware seed 8: kiwi on skewer_5 at 733.9 s,
    then 122 waits to his turn cap). Opens each hand that holds nothing attached and lets the welds release the piece."""
    welds = getattr(h, "stick_welds", None)
    phases = []
    for side in "lr":
        piece = h.body.held[side] if h.body is not None else None
        if piece is None or any(v[0] == side for v in h.attached.values()):
            continue

        def let_go(hh, side=side, piece=piece):
            hh.pending_restore[(side, piece)] = float(hh.data.time) + 1.0
            if welds is not None:
                welds.release(piece)

        phases += [dict(kind="steps", name="let go", steps=[sk.grip(lambda _, s=side: s, 1.0)]),
                   dict(kind="call", fn=let_go, name="clear of it")]  # fmt: skip
    return phases


def release_required(what: str) -> dict:
    """The extra fields of a 'wait for the robot to let go' hold (his required release hold), {} when off."""
    if not motion_settings.RELEASE_REQUIRED:
        return {}
    return dict(required=True, timeout_error=f"robot release timeout: {what} is still held",
                activity="wait", wait_reason="waiting_for_robot_release")


def pre_audit_stance_rule(nat) -> None:
    """Give this NaturalMotion the earlier stance rule (its stance_ok and its forward room), on this instance
    only: the footprint against the static fixtures (the worktop slab not among them) and the worktop-edge gap
    (natural_human.EDGE_GAP then, which the fruit person's close stance and walk still set), the home stance's own overlaps
    allowed."""
    from cooke.human import natural_human as nh

    if getattr(nat, "pre_audit_stance", False):
        return
    nat.pre_audit_stance = True
    model, data, frame = nat.d.model, nat.d.data, nat.d.frame
    gr1 = set(nat.sh._subtree(model, model.body("base").id).tolist())
    root = model.body("base").id
    while model.body_parentid[root] != 0:
        root = model.body_parentid[root]
    gr1 |= set(nat.sh._subtree(model, root).tolist())
    boxes = []
    for g in range(model.ngeom):
        b = int(model.geom_bodyid[g])
        if b in gr1 or model.body_dofnum[b] > 0 or (b == 0 and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        if not (model.geom_contype[g] or model.geom_conaffinity[g]) or model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        R = data.geom_xmat[g].reshape(3, 3)
        c = frame.point(data.geom_xpos[g] + R @ model.geom_aabb[g][:3])
        hh = np.abs(frame.R) @ (np.abs(R) @ model.geom_aabb[g][3:])
        lo, hi = c - hh, c + hh
        if hi[2] < 0.05 or lo[2] > 1.0 or np.linalg.norm(c[:2] - nat.home[:2]) > 1.5:
            continue
        boxes.append((lo, hi))

    def violations(stance, first_only=False) -> dict:
        """What the rule refuses at ``stance``: {"edge": metres nearer the worktop than the edge gap allows, box
        index: metres the footprint reaches into that box}; empty: allowed. ``first_only``: stop at the first."""
        out = {}
        gap = getattr(nh, "EDGE_GAP", PRE_AUDIT_EDGE_GAP_M)
        edge = min(nat.d.table[1] + gap, float(nat.home[1])) - float(stance[1])
        if edge > 1e-6:
            out["edge"] = float(edge)
            if first_only:
                return out
        c, yaw = np.asarray(stance[:2], float), float(stance[2])
        fwd = np.array([math.cos(yaw), math.sin(yaw)])
        left = np.array([-fwd[1], fwd[0]])
        corners = [c + a * PRE_AUDIT_FOOTPRINT[0] * fwd + b * PRE_AUDIT_FOOTPRINT[1] * left for a in (-1, 1) for b in (-1, 1)]
        lo, hi = np.min(corners, axis=0), np.max(corners, axis=0)
        hc = nat.home[:2]
        hlo = hc - np.array([PRE_AUDIT_FOOTPRINT[1], PRE_AUDIT_FOOTPRINT[0]])
        hhi = hc + np.array([PRE_AUDIT_FOOTPRINT[1], PRE_AUDIT_FOOTPRINT[0]])
        for i, (blo, bhi) in enumerate(boxes):
            if lo[0] < bhi[0] and hi[0] > blo[0] and lo[1] < bhi[1] and hi[1] > blo[1]:
                if hlo[0] < bhi[0] and hhi[0] > blo[0] and hlo[1] < bhi[1] and hhi[1] > blo[1]:
                    continue
                out[i] = float(min(hi[0] - blo[0], bhi[0] - lo[0], hi[1] - blo[1], bhi[1] - lo[1]))
                if first_only:
                    return out
        return out

    def stance_ok(stance, pitch=None, *, detail=None) -> bool:
        kept = nat.pre_audit_kept
        found = violations(stance, first_only=kept is None and detail is None)
        if detail is not None and found:
            detail.update(rule="pre_audit", violations_m={str(k): round(v, 6) for k, v in found.items()})
        if kept is None:
            return not found
        return all(depth <= kept.get(k, 0.0) + 1e-9 for k, depth in found.items())

    @contextmanager
    def margin_kept():
        """natural_human.NaturalMotion.margin_kept for this rule (it wraps every move and stance step). A start the
        rule refuses keeps, for the length of that move, what it measures there: every refused term (the edge gap,
        each fixture box's overlap) may stay or shrink, none may grow, and nothing new may be entered. Paid H-R run
        (Argon latency-free talk seed 7): his walk for the orange piece (31-33 s) turned him 6 deg and stepped
        him to the forward limit, the turned footprint planned under 1 mm clear of the worktop's two top boxes; about
        1 mm of tracking overshoot left it 0.1-0.85 mm inside them, and every move from there was refused at its first
        waypoint (211 posture_collision at waypoint 0; ServeSkewer_3 failed 30 times at its first phase, 47-419 s). A start the rule
        allows changes nothing; so does one deeper than PRE_AUDIT_KEPT_MAX_M inside."""
        if nat.pre_audit_kept is not None:
            yield
            return
        start = nat.stance()
        found = violations(start)
        if not found or max(found.values()) > PRE_AUDIT_KEPT_MAX_M:
            yield
            return
        nat.pre_audit_kept = found
        nat.d._emit("stance_margin_kept", rule="pre_audit", stance=start.tolist(),
                    violations_m={str(k): round(v, 6) for k, v in found.items()})  # fmt: skip
        try:
            yield
        finally:
            nat.pre_audit_kept = None

    def forward_room(origin=None) -> float:
        gap = getattr(nh, "EDGE_GAP", PRE_AUDIT_EDGE_GAP_M)
        return max(0.0, float(nat.home[1] - nat.d.table[1]) - gap - 0.005)

    nat.stance_ok, nat.forward_room = stance_ok, forward_room
    nat.pre_audit_kept, nat.pre_audit_violations, nat.margin_kept = None, violations, margin_kept


def walk_stance(h, target_h, side: str, snap: bool = True, turn_deg: float | None = None):
    """The stance (H x, y, yaw) a walk along the table goes to before ``side`` reaches ``target_h`` (H), or None to
    stay (cooke_sandwich_skills.walk_stance): the working shoulder over the target's sideways position
    (WALK_HAND_IN_M inside it), at most WALK_MAX_LAT_M from his spot, forward only as natural_human's edge rule allows
    (his hips stay EDGE_GAP behind the worktop edge), turned toward a target beyond the range (or ``turn_deg`` toward
    it); a stance that hits a fixture is pulled back toward the current one."""
    from cooke.human import natural_human as nh

    nat = h.natural
    home, current = np.asarray(nat.home, float), np.asarray(nat.stance(), float)
    fwd = np.array([math.cos(home[2]), math.sin(home[2])])
    left = np.array([-fwd[1], fwd[0]])
    rel = np.asarray(target_h[:2], float) - home[:2]
    ahead, lateral = float(rel @ fwd), float(rel @ left)
    cur = current[:2] - home[:2]
    cur_ahead, cur_lat = float(cur @ fwd), float(cur @ left)
    shoulder = nh.SHOULDER_X if side == "l" else -nh.SHOULDER_X
    want = lateral - (shoulder - math.copysign(WALK_HAND_IN_M, shoulder))
    if snap and abs(want) < WALK_HOME_M:
        want = 0.0
    new_lat = float(np.clip(want, -WALK_MAX_LAT_M, WALK_MAX_LAT_M))
    if abs(new_lat - cur_lat) < WALK_MIN_M:
        new_lat = cur_lat
    edge_ahead = float(home[1] - nat.d.table[1])
    room = max(0.0, edge_ahead - getattr(nh, "EDGE_GAP", PRE_AUDIT_EDGE_GAP_M) - 0.005)
    reach = math.hypot(ahead, lateral - (new_lat + shoulder))
    new_ahead = float(np.clip(reach - nh.COMFORT_REACH, 0.0, room)) if reach > nh.COMFORT_REACH else 0.0
    if abs(new_ahead - cur_ahead) < nh.MIN_CHANGE:
        new_ahead = cur_ahead
    beyond = lateral - (new_lat + shoulder - math.copysign(WALK_HAND_IN_M, shoulder))
    if turn_deg is None:
        yaw = float(np.clip(WALK_TURN_GAIN * math.atan2(beyond, max(ahead - new_ahead, 0.05)), -WALK_MAX_TURN,
                            WALK_MAX_TURN))  # fmt: skip
        if abs(beyond) < 0.05:
            yaw = 0.0
    else:
        yaw = math.radians(turn_deg) * math.copysign(1.0, lateral) if turn_deg else 0.0
    for _ in range(5):
        stance = np.array([*(home[:2] + new_ahead * fwd + new_lat * left), home[2] + yaw, *home[3:]])
        if nat.stance_ok(stance):
            break
        new_ahead, new_lat, yaw = min(new_ahead, cur_ahead), cur_lat + (new_lat - cur_lat) / 2, yaw / 2
    else:
        return None
    if np.linalg.norm(stance[:2] - current[:2]) < nh.MIN_CHANGE and abs(stance[2] - current[2]) < nh.MIN_TURN:
        return None
    return stance


def stance_reach_distance(stance, target_h, side: str) -> float:
    """Horizontal shoulder-to-target distance for ordering read-only IK probes."""
    from cooke.human.natural_human import SHOULDER_X

    left = np.array([-math.sin(stance[2]), math.cos(stance[2])])
    shoulder = np.asarray(stance[:2]) + left * (SHOULDER_X if side == "l" else -SHOULDER_X)
    return float(np.linalg.norm(np.asarray(target_h[:2]) - shoulder))


def walk_phases(phases: list[dict]) -> list[dict]:
    """WALK: each ``walk`` stance phase becomes a walk along the table: a call phase just before it (run when the
    queue reaches it, so the walk is planned from where he then stands) sets the stance as the skill's forced stance
    (careful_step), or drops the stance phase when he already stands where the walk would take him."""
    out = []
    for ph in phases:
        if ph.get("kind") == "stance" and ph.get("walk"):

            def plan_walk(h, ph=ph):
                goal = walk_stance(h, h.frame.point(ph["point"](h)), ph["side"](h), ph.get("snap", True))
                if goal is None:
                    if h.queue and h.queue[0].get("walk"):
                        h.queue.pop(0)
                    return
                h.forced_stance = goal

            out.append(dict(kind="call", fn=plan_walk, name="walk along the table"))
        out.append(ph)
    return out


def carry_grasps_through_turn(natural, start_yaw):
    """Keep each wrist's body-relative target when a step turns the body."""
    turn = Rotation.from_euler("z", float(natural.stance()[2] - start_yaw)).as_matrix()
    natural.bowl_grasps = {side: (turn @ rotation, closure)
                           for side, (rotation, closure) in natural.bowl_grasps.items()}


class _Pose:
    """POSE: natural_human's arm caps tightened for the duration of a fruit person call (elbows down, a straighter
    wrist); natural_human is shared with the sandwich person, so the caps are restored after each call. ``h.pose_relaxed``
    (set by FruitSkills.start for one skill): a reach he cannot make with his elbow down is made as before."""

    def __init__(self, h=None):
        self.h = h

    def __enter__(self):
        from cooke.human import natural_human as nh

        self.saved = dict(nh.CAP_DEG)
        self.saved_neutral = dict(nh.REACH_NEUTRAL_DEG)
        self.saved_range = nh.cap_range
        self.saved_edge_gap = getattr(nh, "EDGE_GAP", PRE_AUDIT_EDGE_GAP_M)
        if motion_settings.NATURAL_CLOSE_STANCE:
            nh.EDGE_GAP = motion_settings.CLOSE_STANCE_GAP_M
        self.saved_limits = None
        if motion_settings.PALM_APPROACH and self.h is not None and self.h.body is not None:
            ik = self.h.body.ik
            self.saved_limits = ik._limits
            original_limits = ik._limits

            def upright_limits(names):
                lo, hi = original_limits(names)
                bounds = {"torso_waist_pitch": (-8.0, 26.0),
                          "torso_waist_roll": (-15.0, 15.0),
                          "torso_waist_yaw": (-35.0, 35.0),
                          "l_shoulder_roll": (0.0, 40.0),
                          "r_shoulder_roll": (-40.0, 0.0),
                          **{f"{s}_wrist_pitch": (-35.0, 35.0) for s in "lr"},
                          **{f"{s}_wrist_roll": (-20.0, 20.0) for s in "lr"}}
                if NATURAL_REACH_FALLBACK and getattr(self.h, "pose_relaxed", False):
                    working = other(SKEWER_HAND)
                    bounds[f"{working}_shoulder_roll"] = (0., 55.) if working == "l" else (-55., 0.)
                    bounds[f"{working}_wrist_roll"] = (-30., 30.)
                for i, name in enumerate(names):
                    if name in bounds:
                        a, b = np.radians(bounds[name])
                        lo[i], hi[i] = max(lo[i], a), min(hi[i], b)
                return lo, hi

            ik._limits = upright_limits
        if motion_settings.POSE and not getattr(self.h, "pose_relaxed", False):
            nh.CAP_DEG["shoulder_roll"] = POSE_SHOULDER_ROLL_DEG
            nh.CAP_DEG["wrist_pitch"] = POSE_WRIST_PITCH_DEG
            original, saved = self.saved_range, self.saved

            def cap_range(name):
                """The arm that holds the skewer (SKEWER_HAND) keeps natural_human's caps: capped like the picking
                arm, its hold moved and the stick swept the skewers standing in his holder (17:05)."""
                if not name.startswith(SKEWER_HAND + "_"):
                    return original(name)
                tightened = dict(nh.CAP_DEG)
                nh.CAP_DEG.clear()
                nh.CAP_DEG.update(saved)
                try:
                    return original(name)
                finally:
                    nh.CAP_DEG.clear()
                    nh.CAP_DEG.update(tightened)

            nh.cap_range = cap_range

    def __exit__(self, *exc):
        from cooke.human import natural_human as nh

        nh.CAP_DEG.clear()
        nh.CAP_DEG.update(self.saved)
        nh.REACH_NEUTRAL_DEG.clear()
        nh.REACH_NEUTRAL_DEG.update(self.saved_neutral)
        nh.cap_range = self.saved_range
        nh.EDGE_GAP = self.saved_edge_gap
        if self.saved_limits is not None:
            self.h.body.ik._limits = self.saved_limits
        return False


def hold_at() -> np.ndarray:
    return np.asarray(POSE_HOLD_AT if motion_settings.POSE else HOLD_AT, float)


def hold_above() -> float:
    return POSE_HOLD_ABOVE_M if motion_settings.POSE else HOLD_ABOVE_M


def stance_relative_point(h, point_world):
    """A home-relative working point translated/turned with the person's stance."""
    home = np.asarray(h.natural.home, float)
    current = np.asarray(h.natural.stance(), float)
    p = h.frame.point(np.asarray(point_world, float))
    angle = float(current[2] - home[2])
    c, s = math.cos(angle), math.sin(angle)
    p[:2] = current[:2] + np.array([[c, -s], [s, c]]) @ (p[:2] - home[:2])
    return h.frame.world_point(p)


def hybrid_transit(h, by_hand):
    """Experimental faster empty-hand travel; contact and loaded moves stay precise."""
    phase = getattr(h, "phase_name", "")
    travel = phase.endswith((": raise toward it", ": directly above")) or phase == "hand back beside you"
    return (motion_settings.HYBRID_PACE and travel and bool(by_hand)
            and getattr(h, "natural_motion_pace", False)
            and not getattr(h, "precision_reach", False)
            and all(h.body.held[side] is None for side in by_hand))


def paired_alignment_targets(h, side, error, previous=None):
    """Share measured corrections, retaining bounded targets across imperfect IK solves."""
    error = np.asarray(error, float)
    delta = error * min(.3, .006 / max(float(np.linalg.norm(error)), 1e-9))
    targets = {}
    for hand, sign in ((side, 1.), (other(side), -1.)):
        reached = h.frame.world_point(h.body.pinch(hand))
        start = reached if previous is None else previous.get(hand, reached)
        correction = np.asarray(start) + sign * delta - reached
        correction *= min(1., .012 / max(float(np.linalg.norm(correction)), 1e-9))
        target = reached + correction
        if previous is not None:
            previous[hand] = target.copy()
        targets[hand] = dict(zip(("x", "y", "z"), h.frame.point(target)))
    return targets


def paired_tip_targets(h, fruit_side, tip_target, previous=None):
    """Keep the fruit arm leading, with its last alignment demand, during piercing."""
    if tip_target is None:
        return None
    fruit_target = (previous or {}).get(fruit_side)
    if fruit_target is None:
        engaged = h.body.engaged[fruit_side]
        fruit_target = h.frame.world_point(h.body.pinch(fruit_side) if engaged is None else engaged)
    return {hand: dict(zip(("x", "y", "z"), h.frame.point(point)))
            for hand, point in ((fruit_side, fruit_target), (other(fruit_side), tip_target))}


def capture_insertion_wrists(h, fruit_side, state, info):
    """Hold reached wrist targets once per attempt, without changing live joints."""
    if "pierce_wrist_frames" in state:
        return
    state["pierce_wrist_frames"] = {hand: actual_wrist(h, hand).copy()
                                     for hand in (fruit_side, other(fruit_side))}
    for hand, rotation in state["pierce_wrist_frames"].items():
        set_grasp(h, hand, rotation, h.natural.bowl_grasps[hand][1])
    info["pierce_keep_measured_wrists"] = True


def insertion_wrist_preparation(h, fruit_side, state, info):
    """Apply the insertion wrist targets while the fruit is still clear of the tip."""
    capture_insertion_wrists(h, fruit_side, state, info)
    info["prealigned_wrists"] = True
    points = {hand: h.frame.world_point(h.body.pinch(hand)) for hand in (fruit_side, other(fruit_side))}
    return paired_tip_targets(h, fruit_side, points[other(fruit_side)], points)


def thread_position_offsets(forward, *, extended=False):
    """The same bounded holding-hand translations in planning and execution."""
    forward = np.asarray(forward, float).copy()
    forward[2] = 0.
    forward /= max(float(np.linalg.norm(forward)), 1e-9)
    lateral = np.cross([0., 0., 1.], forward)
    offsets = [np.zeros(3), motion_settings.THREAD_FORWARD_M * forward,
            *[a * forward + b * lateral + np.array([0., 0., z])
              for a, b, z in ((-.025, 0., 0.), (0., -.03, 0.), (0., .03, 0.),
                              (0., 0., .025), (-.025, -.03, 0.), (-.025, .03, 0.))]]
    if extended:
        offsets += [a * forward + b * lateral for a, b in
                    ((-.05, 0.), (-.05, -.03), (-.05, .03),
                     (-.025, -.06), (-.025, .06), (-.05, -.06), (-.05, .06),
                     (0., -.06), (0., .06))]
    return offsets


def select_clear_shift(candidates, preview):
    """Return the lowest-score clear shift without previewing worse candidates."""
    for _, _, trial in candidates:
        trial.update(endpoint_valid=True, route_checked=False, valid=None)
    for score, shift, trial in sorted(candidates, key=lambda candidate: candidate[0]):
        valid, routes = preview(shift)
        trial.update(valid=bool(valid), route_checked=True, transfer_routes=routes)
        if valid:
            return score, shift, trial
    return None


def preview_shifted_transfer(h, scene, side, held, holding_target, fruit_target, rotation):
    """Screen a holding shift followed by each existing adaptive fruit route.

    All previews start from the same measured state. Joint endpoints alone can
    be reachable while the intervening fruit hand crosses the torso.
    """
    from cooke.tasks.fruit_skewer.grasp_clearance import PinchClearance

    query = PinchClearance(scene, h, side)
    saved, base = h.body.save(), h.body.T.copy()
    grasps = dict(h.natural.bowl_grasps)
    pending, phase = h.natural.pending, h.phase_name
    previewing = getattr(h, "fruit_previewing", False)
    runtime = {name: (hasattr(h.natural, name), getattr(h.natural, name, None))
               for name in ("refused", "loose")}
    diagnostics = []

    def restore():
        h.body.T = base.copy()
        h.body.ik.set_base(base)
        h.body.restore(deepcopy(saved))
        h.natural.bowl_grasps = dict(grasps)
        h.natural.pending = pending
        for name, (existed, value) in runtime.items():
            if existed:
                setattr(h.natural, name, value)
            else:
                vars(h.natural).pop(name, None)

    try:
        h.fruit_previewing = True
        for height in (0., .03, .06):
            restore()
            frames = []

            def move(which, point, name):
                h.phase_name = name
                target = dict(zip(("x", "y", "z"), h.frame.point(point)))
                segment, _, error = h._move({which: target}, h.objects_h())
                if segment is not None:
                    frames.extend(segment)
                return (error or "preview move unavailable") if segment is None else None

            error = move(held[1], holding_target, "preview forward transfer")
            if error is None and height:
                here = h.frame.world_point(h.body.pinch(side))
                forward = h.frame.world_rotation(h.body.T[:3, :3])[:, 0].copy()
                forward[2] = 0.
                forward /= max(float(np.linalg.norm(forward)), 1e-9)
                error = move(side, here - THREAD_RETREAT_M * forward + [0., 0., height],
                             "raise the fruit before crossing the stick")
            if error is None:
                set_grasp(h, side, rotation, grasps[side][1])
                error = move(side, fruit_target + [0., 0., height], "turn it and bring it to the tip")
            if error is None and height:
                error = move(side, fruit_target, "lower the fruit to the threading tip")
            miss = float(np.linalg.norm(h.frame.world_point(h.body.pinch(side)) - fruit_target))
            check = (query.trajectory_gap(frames, h.body.names, [held[0], *scene.on(held[0])], held[1],
                                           check_carried_environment=True) if error is None else {})
            valid = error is None and miss < .004 and check["gap_mm"] >= 1.
            diagnostics.append(dict(height_m=height, error=error, miss_mm=1000 * miss,
                                    valid=valid, **check))
            if valid:
                return True, diagnostics
        return False, diagnostics
    finally:
        restore()
        h.phase_name, h.fruit_previewing = phase, previewing


def probe_thread_offsets(h, scene, side, held, targets, rotation, closure, lean_range, query, probe,
                         *, offsets=None):
    """Check both insertion endpoints with a translated stick; restore the peer target."""
    peer = held[1]
    original = h.body.engaged[peer]
    here = h.frame.world_point(h.body.pinch(peer))
    forward = h.frame.world_rotation(h.body.T[:3, :3])[:, 0]
    trials, feasible = [], []
    try:
        for shift in (thread_position_offsets(forward) if offsets is None else offsets):
            h.body.engaged[peer] = h.frame.point(here + shift)
            fits, checks = [], []
            valid = True
            for target in targets:
                arm = {}
                miss, lean = probe(h, side, target + shift, rotation, closure,
                                   arm_out=arm, insertion_probe=True)
                fits.append((miss, lean))
                turn = math.degrees(Rotation.from_matrix(arm["wrist_rotation"] @ rotation.T).magnitude())
                gap = query.carried_body_gap([held[0], *scene.on(held[0])], arm["joints"],
                                             carried_transform=(np.eye(3), shift))
                valid = (valid and natural_pose(miss, lean, lean_range) and turn < thread_wrist_tolerance()
                         and arm.get("peer_miss", math.inf) < .004 and gap >= .001)
                checks.append(dict(miss_mm=round(miss * 1000, 3), lean_deg=round(lean, 3),
                                   wrist_error_deg=round(turn, 3), body_gap_mm=round(gap * 1000, 3),
                                   peer_miss_mm=(round(arm["peer_miss"] * 1000, 3)
                                                 if "peer_miss" in arm else None)))
            trials.append(dict(offset_m=shift.tolist(), valid=bool(valid), endpoints=checks))
            if valid:
                score = max(abs(c["lean_deg"]) + c["miss_mm"] + c["wrist_error_deg"] for c in checks)
                feasible.append((score + 10 * float(np.linalg.norm(shift)), shift, fits))
    finally:
        h.body.engaged[peer] = original
    return (min(feasible, key=lambda row: row[0]) if feasible else None), trials


def guarded_fruit_phase(h):
    phase = getattr(h, "phase_name", "")
    carrying_skewer = any(name.startswith("skewer_") for name in h.attached)
    approach = (carrying_skewer
                and phase.endswith((": raise toward it", ": directly above", ": align above")))
    returning = motion_settings.RETURN_WRIST_RESET and carrying_skewer and phase == "hand back beside you"
    return approach or returning or phase in (
        "turn it and bring it to the tip", "raise the fruit before crossing the stick",
        "lower the fruit to the threading tip", "turn the skewer toward the fruit",
        "align both hands at the tip", "clear the fruit hand before turning the skewer",
        "settle wrists before approaching the tip",
        "hold the skewer out of the way", "restore the skewer after reaching",
        "withdraw the tip before retrying")


def probe_rolled_thread_offsets(h, scene, side, held, centres, rotation, offset, axis,
                                closure, near, query, probe, roll_trials):
    """Compose the two best failed wrist rolls with the existing bounded shifts."""
    def score(trial):
        return max(max(e["miss_mm"] / 4., e["wrist_error_deg"] / 5.,
                       max(0., e["lean_deg"] - near[1]) + 1.)
                   for e in trial["endpoints"])

    combined = []
    for trial in sorted(roll_trials, key=score)[:2]:
        angle = trial["roll_deg"]
        rolled, rolled_offset = rolled_thread_frame(rotation, offset, axis, angle)
        selected, shifts = probe_thread_offsets(
            h, scene, side, held, [point - rolled_offset for point in centres],
            rolled, closure, near, query, probe)
        combined.append(dict(roll_deg=angle, position_trials=shifts, valid=selected is not None))
        if selected is not None:
            return (angle, rolled, rolled_offset, selected), combined
    near_fits = [(row["roll_deg"], trial) for row in combined for trial in row["position_trials"]
                 if all(e["miss_mm"] < 4. and near[0] < e["lean_deg"] < near[1]
                        and e["body_gap_mm"] >= 1. and e.get("peer_miss_mm") is not None
                        and e["peer_miss_mm"] < 4. and e["wrist_error_deg"] < 7.5
                        for e in trial["endpoints"])]
    if near_fits:
        angle, trial = min(near_fits, key=lambda row: max(e["wrist_error_deg"] for e in row[1]["endpoints"]))
        shift = np.asarray(trial["offset_m"], float)
        for delta in (-1.25, 1.25, -2.5, 2.5, -5., 5.):
            refined = angle + delta
            if not -45. <= refined <= 45.:
                continue
            rolled, rolled_offset = rolled_thread_frame(rotation, offset, axis, refined)
            selected, shifts = probe_thread_offsets(
                h, scene, side, held, [point - rolled_offset for point in centres],
                rolled, closure, near, query, probe, offsets=(shift,))
            combined.append(dict(roll_deg=refined, position_trials=shifts,
                                 refinement=True, valid=selected is not None))
            if selected is not None:
                return (refined, rolled, rolled_offset, selected), combined
    return None, combined


@contextmanager
def precise_thread_recovery(h, *, insertion_probe=False):
    """Precise threading, with separately enabled recovery for empty-hand approaches."""
    phase = getattr(h, "phase_name", "")
    thread_phase = (
        phase in ("make room in front of the body for threading", "preview forward transfer",
                  "turn it and bring it to the tip", "lower the fruit to the threading tip",
                  "tilt the skewer to meet it", "bring it in front of the tip",
                  "fine alignment at the tip", "push it down the stick",
                  "push it onto the tip", "withdraw the tip before retrying",
                  "align both hands at the tip",
                  "keep the skewer centred through the fruit", "centre it on the stick")
        or phase.startswith("sight along the stick"))
    approach = (motion_settings.ASSIST_APPROACH_IK and any(n.startswith("skewer_") for n in h.attached)
                and phase.endswith((": raise toward it", ": directly above", ": align above")))
    enabled = ((motion_settings.PRECISE_IK_RECOVERY and insertion_probe)
               or (not getattr(h, "fruit_planning", False)
                   and ((motion_settings.PRECISE_IK_RECOVERY and thread_phase) or approach)))
    if not enabled:
        yield
        return
    ik = h.body.ik
    keys = ("recover_error_m", "recover_improvement_m", "move_settle_error_m")
    saved = {key: getattr(ik, key, None) for key in keys}
    ik.recover_error_m, ik.recover_improvement_m = .003, .0001
    ik.move_settle_error_m = .003
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                delattr(ik, key)
            else:
                setattr(ik, key, value)


def preview_thread_tip_detour(h, scene, side, held, target, rotation):
    """Try going beyond the tip before approaching it; leave live state untouched."""
    from cooke.tasks.fruit_skewer.grasp_clearance import PinchClearance

    saved, base = h.body.save(), h.body.T.copy()
    grasps, pending = dict(h.natural.bowl_grasps), h.natural.pending
    phase, previous_preview = h.phase_name, getattr(h, "fruit_previewing", False)
    runtime = {name: (hasattr(h.natural, name), getattr(h.natural, name, None))
               for name in ("refused", "loose")}
    measured_rotations = {hand: actual_wrist(h, hand).copy() for hand in (side, held[1])}
    here = h.frame.world_point(h.body.pinch(side))
    forward = h.frame.world_rotation(base[:3, :3])[:, 0].copy()
    forward[2] = 0.
    forward /= max(np.linalg.norm(forward), 1e-9)
    axis = scene.stick(held[0])[1]
    query = PinchClearance(scene, h, side)
    diagnostics = []

    def restore():
        h.body.T = base.copy()
        h.body.ik.set_base(base)
        h.body.restore(deepcopy(saved))
        h.natural.bowl_grasps = dict(grasps)
        h.natural.pending = pending
        for name, (existed, value) in runtime.items():
            if existed:
                setattr(h.natural, name, value)
            else:
                vars(h.natural).pop(name, None)

    try:
        h.fruit_previewing = True
        for height, retreat, beyond in ((.03, .04, .08), (.06, .04, .08),
                                        (.03, .08, .08), (.06, .08, .08),
                                        (.03, .04, .12), (.06, .04, .12)):
            restore()
            for hand, R in measured_rotations.items():
                set_grasp(h, hand, R, grasps[hand][1])
            points = [here - retreat * forward + [0., 0., height],
                      target + beyond * axis + [0., 0., height], np.asarray(target).copy()]
            frames, previous_base, error = [], None, None
            misses = []
            for index, point in enumerate(points):
                h.phase_name = ("raise the fruit before crossing the stick", "turn it and bring it to the tip",
                                "lower the fruit to the threading tip")[index]
                if index == 1:
                    set_grasp(h, side, rotation, grasps[side][1])
                command = dict(zip(("x", "y", "z"), h.frame.point(point)))
                segment, events, error = h._move({side: command}, h.objects_h())
                route_base = h.natural.pending
                if segment is None or events:
                    error = error or "unexpected grasp event"
                    break
                if (route_base is None or np.ptp(route_base[0], axis=0).max() > 1e-4
                        or (previous_base is not None
                            and np.max(np.abs(previous_base - route_base[0][0])) > 1e-4)
                        or np.max(np.abs(h.body.T - base)) > 1e-4):
                    error = "detour changed the stance"
                    break
                previous_base = route_base[0][-1]
                miss = float(np.linalg.norm(h.frame.world_point(h.body.pinch(side)) - point))
                misses.append(round(miss * 1000, 3))
                if miss >= .004:
                    error = "detour waypoint outside reach tolerance"
                    break
                frames.extend(segment)
                error = None
            check = (query.trajectory_gap(frames, h.body.names, [held[0], *scene.on(held[0])], held[1],
                                          check_carried_environment=True) if error is None else {})
            diagnostics.append(dict(height_m=height, retreat_m=retreat, beyond_tip_m=beyond,
                                    waypoint_miss_mm=misses, error=error, **check))
            if error is None and check["gap_mm"] >= 1.:
                return dict(points=[p.copy() for p in points], rotation=rotation.copy(),
                            measured_rotations=measured_rotations), diagnostics
        return None, diagnostics
    finally:
        restore()
        h.phase_name = phase
        h.fruit_previewing = previous_preview


def pinch_rotation(pinch, closure: float, f_world, tilt_deg: float = PINCH_TILT_DEG) -> np.ndarray:
    """World wrist rotation of the thumb/index pinch (bowl_pinch.IndexPinch) whose thumb->index axis lies along the
    horizontal ``f_world`` (the fingers point that way, tilted down), the palm down and tilted back ``tilt_deg``
    (bowl_pinch.rank_grasps' frame)."""
    from cooke.human.human_retarget import _frame

    f = np.array([float(f_world[0]), float(f_world[1]), 0.0])
    f /= max(np.linalg.norm(f), 1e-9)
    t = math.radians(tilt_deg)
    palm_down = math.cos(t) * np.array([0.0, 0.0, -1.0]) - math.sin(t) * f
    _, opposition, _ = pinch.at(closure)
    return _frame(f, palm_down) @ _frame(opposition, np.array([-1.0, 0.0, 0.0])).T


def fruit_pinch_axis(f_world, tilt_deg: float) -> np.ndarray:
    """Thumb-to-index direction with a real downward pitch from horizontal."""
    f = np.array([float(f_world[0]), float(f_world[1]), 0.0])
    f /= max(np.linalg.norm(f), 1e-9)
    t = math.radians(tilt_deg)
    return math.cos(t) * f + math.sin(t) * np.array([0., 0., -1.])


def fruit_pinch_rotation(pinch, closure: float, f_world, tilt_deg: float) -> np.ndarray:
    """Pitch the whole pinch frame; orthogonalization must not erase the tilt."""
    from cooke.human.human_retarget import _frame

    axis = fruit_pinch_axis(f_world, tilt_deg)
    _, opposition, _ = pinch.at(closure)
    return _frame(axis, np.array([0., 0., -1.])) @ _frame(opposition, np.array([-1., 0., 0.])).T


def yaw_rotation(deg: float) -> np.ndarray:
    return Rotation.from_euler("z", deg, degrees=True).as_matrix()


def heading(h, side: str, point_world) -> np.ndarray:
    """World horizontal direction from the working shoulder to ``point_world``."""
    return h.frame.world_rotation(np.eye(3)) @ h.natural.reach_dir(side, h.frame.point(point_world))


def measured_pinch(h, side: str) -> np.ndarray:
    from cooke.human.bowl_skill_motion import measured_pinch as mp

    return mp(h, side)


def set_grasp(h, side: str, rotation_world: np.ndarray, closure: float) -> None:
    h.natural.bowl_grasps[side] = (h.frame.rotation(rotation_world), float(closure))


def ik_probe(h, side: str, point_w, R_w, closure: float, iters: int = 50, arm_out: dict | None = None, orientation_weight: float = 1.0,
             *, insertion_probe: bool = False
             ) -> tuple[float, float]:  # fmt: skip
    with precise_thread_recovery(h, insertion_probe=insertion_probe):
        return _ik_probe(h, side, point_w, R_w, closure, iters, arm_out, orientation_weight)


def _ik_probe(h, side: str, point_w, R_w, closure: float, iters: int = 50, arm_out: dict | None = None, orientation_weight: float = 1.0
             ) -> tuple[float, float]:  # fmt: skip
    """(miss m, trunk lean deg) of the body's solver asked for the ``side`` pinch at ``point_w`` with wrist
    ``R_w`` (scratch solves, the other engaged hand kept; bowl_pinch.select_grasp's static posture check). Nothing
    live is written. ``arm_out``: gets "forearm", the (elbow, wrist) world points of that arm in the solved pose."""
    from cooke.human import human_retarget as hr

    body, nat = h.body, h.natural
    saved, old_speed, old_grasps = body.save(), body.ik.max_step, dict(nat.bowl_grasps)
    old_o, old_p = hr.IK_ORIENTATION, hr.IK_POSITION
    try:
        body.ik.max_step, hr.IK_ORIENTATION, hr.IK_POSITION = 10.0, orientation_weight, 10.0
        body.ik.skill_lean_limit = sk.SKILL_MAX_LEAN_DEG
        nat.bowl_grasps[side] = (h.frame.rotation(R_w), closure)
        body.closure[side] = closure
        p = h.frame.point(point_w)
        stable = 0
        for _ in range(iters):
            previous = body.ik.d.qpos.copy() if motion_settings.NATURAL_REACH else None
            body.solve({side: p})
            if previous is not None:
                stable = stable + 1 if np.max(np.abs(body.ik.d.qpos - previous)) < 1e-7 else 0
                if stable >= 2:
                    break
        if arm_out is not None:
            pts = []
            for name in (f"{side}_lower_arm_pitch", f"{side}_hand_pitch"):
                x = body.ik.d.xpos[body.model.body(name).id]
                pts.append(h.frame.world_point(body.T[:3, :3] @ x + body.T[:3, 3]))
            arm_out["forearm"] = tuple(pts)
            arm_out["wrist_rotation"] = h.frame.world_rotation(body.hand_rotation(side))
            arm_out["pinch"] = h.frame.world_point(body.pinch(side))
            peer = other(side)
            if body.engaged[peer] is not None:
                arm_out["peer_miss"] = float(np.linalg.norm(body.pinch(peer) - body.engaged[peer]))
                if peer in nat.bowl_grasps:
                    arm_out["peer_turn_error_deg"] = math.degrees(Rotation.from_matrix(
                        body.hand_rotation(peer) @ nat.bowl_grasps[peer][0].T).magnitude())
            arm_out["joints"] = {name: float(body.ik.d.qpos[body.ik._qadr(name)])
                                 for name in [*hr.WAIST, *(f"{s}_{j}" for s in "lr" for j in hr.ARM)]}
        return float(np.linalg.norm(body.pinch(side) - p)), float(body.lean_deg())
    finally:
        nat.bowl_grasps = old_grasps
        hr.IK_ORIENTATION, hr.IK_POSITION = old_o, old_p
        body.ik.max_step = old_speed
        body.restore(saved)


def segments_distance(a0, a1, b0, b1, n: int = 48) -> float:
    """Closest distance between segments a0-a1 and b0-b1 (sampled; plenty for a forearm against a stick)."""
    a0, a1, b0, b1 = (np.asarray(v, float) for v in (a0, a1, b0, b1))
    u = np.linspace(0.0, 1.0, n)[:, None]
    pa = a0 + u * (a1 - a0)
    d = b1 - b0
    t = np.clip(((pa - b0) @ d) / max(float(d @ d), 1e-12), 0.0, 1.0)[:, None]
    return float(np.min(np.linalg.norm(pa - (b0 + t * d), axis=1)))


def forearm_clearance(scene: "FruitScene", skewer: str, forearm, lift: float = 0.0) -> float:
    """How far the forearm segment passes from the loaded part of ``skewer``'s stick (inf when nothing is on it);
    ``lift`` raises the stick first (the far path lifts the skewer before he turns)."""
    on = scene.on(skewer)
    if not on:
        return math.inf
    centre, axis, tip_end, back = scene.stick(skewer)
    up = np.array([0.0, 0.0, lift])
    s = [stick_coord(scene, skewer, scene.plug_pose(p)[0])[0] for p in on]
    a = centre + axis * (min(s) - 0.02) + up
    b = centre + axis * (max(s) + 0.02) + up
    return segments_distance(forearm[0], forearm[1], a, b)


def holder_clearance(scene: "FruitScene", forearm, held: str | None = None) -> float:
    """How far the forearm segment passes from the sticks standing in his holder (inf when none stands there)."""
    out = math.inf
    for n in PERSON_SKEWERS:
        if n == held or scene_queries.in_holder(scene, n) is None:
            continue
        centre, axis, tip_end, back = scene.stick(n)
        out = min(out, segments_distance(forearm[0], forearm[1], centre + axis * back, centre + axis * tip_end))
    return out


def thread_lean_range(h):
    """Keep upright insertion first; optionally use the existing pickup lean cap on fallback."""
    if not getattr(h, "pose_relaxed", False):
        return NEAR_LEAN_RANGE
    return (-8., WALK_FAR_LEAN_MAX_DEG if motion_settings.THREAD_LEAN_FALLBACK else POSE_RELAXED_NEAR_LEAN_DEG)


def low_reach_clearance(scene: "FruitScene", skewer: str, forearm) -> float:
    """forearm_clearance with the skewer at its hold height (not lifted); for an empty skewer, from the whole stick."""
    if scene.on(skewer):
        return forearm_clearance(scene, skewer, forearm, 0.0)
    centre, axis, tip_end, back = scene.stick(skewer)
    return segments_distance(forearm[0], forearm[1], centre + axis * back, centre + axis * tip_end)


def natural_pose(miss: float, lean: float, lean_range=LEAN_RANGE) -> bool:
    upper = max(lean_range[1], 26.1) if pose_assistance_active() else lean_range[1]
    return miss < 0.004 and lean_range[0] < lean < upper


def neighbour_boxes(scene: FruitScene, item: str, radius: float = 0.25, skip_bowls: bool = False):
    """World AABBs of every other collision geom of the scene's props near ``item`` (bowl_pinch.select_grasp).
    ``skip_bowls`` (station mode): only geoms whose body is itself a loose fruit piece are kept; in the v4k/v4l
    scenes the pieces' collision geoms sit on child bodies, so in practice no box is kept and the exact
    native-distance screen (PinchClearance, all props and the parked YAM grippers) decides alone. Prop AABBs are
    much larger than the geometry: a leaning skewer's box covers the space beside the holder, a ring segment's box
    the bowl's inside."""
    from cooke.kitchen.props import geom_points

    m, d = scene.model, scene.data
    c = scene.centre(item)
    mine = set(scene.geoms(item))
    lows, highs = [], []
    for g in range(m.ngeom):
        name = m.body(int(m.geom_bodyid[g])).name or ""
        if g in mine or not name.startswith(PREFIX) or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        if skip_bowls and name[len(PREFIX):] not in scene.pieces:
            continue
        if np.linalg.norm(d.geom_xpos[g] - c) - m.geom_rbound[g] > radius:
            continue
        p = geom_points(m, d, [g])
        lows.append(p.min(0))
        highs.append(p.max(0))
    return np.asarray(lows).reshape(-1, 3), np.asarray(highs).reshape(-1, 3)


def choose_pinch(
    scene: FruitScene, h, side: str, item: str, pad_above: float, geoms=None, yaws=GRASP_YAWS, absolute: bool = False,
    pinch_shift=None, _geometry=None, fruit_tilt_deg=None,
):
    """(point, rotation, closure, clearance, yaw) of the best top pinch of ``item`` (of its ``geoms``, default all):
    fingers along the reach heading turned by ``yaws``, the pads ``pad_above`` over its top and as far apart as the
    item is long along them (+3 mm), ranked by the clearance of the hand and its straight descent corridor to the
    neighbours (bowl_pinch.rank_grasps' rule, with this module's height and yaws)."""
    from cooke.human.bowl_pinch import signed_box_clearance
    from cooke.kitchen.props import geom_points

    h.natural.prepare_bowl_hand(side)
    pinch = h.natural.index_pinches[side]
    pts = (_geometry["points"] if _geometry is not None else
           geom_points(scene.model, scene.data, scene.geoms(item) if geoms is None else geoms))
    lo, hi = pts.min(0), pts.max(0)
    centre = (lo + hi) / 2
    head = np.array([1.0, 0.0, 0.0]) if absolute else heading(h, side, centre)
    lows, highs = _geometry["boxes"] if _geometry is not None else neighbour_boxes(scene, item)
    best = None
    tilt = FRUIT_GRASP_TILT_DEG if fruit_tilt_deg is None else fruit_tilt_deg
    for yaw in yaws:
        f = yaw_rotation(yaw) @ head
        fruit_grasp = NATURAL_GRASP and item in scene.pieces
        grip_axis = fruit_pinch_axis(f, tilt) if fruit_grasp else f
        closure = pinch.closure_for(float(np.ptp(pts @ grip_axis)) + 0.003)
        sample_cache = _geometry.setdefault("samples", {}) if _geometry is not None else {}
        if closure not in sample_cache:
            sample_cache[closure] = np.concatenate([pinch.samples(c) - pinch.at(c)[0]
                                                   for c in (closure, max(0.0, closure - 0.08))])
        samples = sample_cache[closure]
        R = (fruit_pinch_rotation(pinch, closure, f, tilt) if fruit_grasp
             else pinch_rotation(pinch, closure, f))
        shifts = (0.0, -.006, .006) if NATURAL_GRASP and item in scene.pieces else (0.0,)
        across = np.cross([0., 0., 1.], f)
        offsets = ((pinch_shift,) if pinch_shift is not None else
                   itertools.product(shifts, repeat=2) if motion_settings.NATURAL_GRASP_SEARCH else ((s, 0.) for s in shifts))
        for shift, cross_shift in offsets:
            point = np.r_[centre[:2], hi[2] + pad_above] + shift * f + cross_shift * across
            cloud = samples @ R.T + point
            clearance = signed_box_clearance(np.concatenate([cloud + [0, 0, dz] for dz in (0, 0.04, 0.10, 0.20)]),
                                             lows, highs)  # fmt: skip
            score = clearance - 0.0002 * abs(yaw) - .01 * math.hypot(shift, cross_shift)
            if best is None or score > best[0]:
                best = (score, point, R, closure, clearance, yaw)
    _, point, R, closure, clearance, yaw = best
    return point, R, closure, clearance, yaw


def diverse_grasp_choices(choices, clearances):
    """Try each wrist direction before spending the budget on nearby offsets."""
    groups = {}
    for choice in choices:
        group = (choice[0], choice[2]) if len(choice) == 3 else choice[0]
        groups.setdefault(group, []).append(choice)
    key = lambda choice: (-round(clearances[choice], 4), abs(choice[0]))
    for group in groups.values():
        group.sort(key=key)
    return [choice for depth in range(max(map(len, groups.values()), default=0))
            for choice in sorted((group[depth] for group in groups.values() if depth < len(group)), key=key)]


def stance_goal(h, turn_deg: float, lateral: float) -> np.ndarray:
    """A stance (H: x, y, yaw) turned ``turn_deg`` from home and stepped ``lateral`` m sideways (+: his left)."""
    home = np.asarray(h.natural.home, float)
    fwd = np.array([math.cos(home[2]), math.sin(home[2])])
    left = np.array([-fwd[1], fwd[0]])
    return np.r_[home[:2] + lateral * left, home[2] + math.radians(turn_deg), home[3:]]


def probe_from(h, side: str, point_w, R_w, goal):
    """(point, rotation) the CURRENT body must reach to stand for ``point_w`` / ``R_w`` reached from stance ``goal``."""
    s0 = np.asarray(h.natural.stance(), float)
    p_h = h.frame.point(point_w)
    c, s_ = math.cos(-goal[2]), math.sin(-goal[2])
    rel = np.array([[c, -s_], [s_, c]]) @ (p_h[:2] - goal[:2])
    c0, s0_ = math.cos(s0[2]), math.sin(s0[2])
    p0 = np.r_[s0[:2] + np.array([[c0, -s0_], [s0_, c0]]) @ rel, p_h[2]]
    turn = Rotation.from_euler("z", s0[2] - goal[2]).as_matrix()
    return h.frame.world_point(p0), h.frame.world_rotation(turn @ h.frame.rotation(R_w))


def toward_sign(h, point_w) -> float:
    """+1 when ``point_w`` lies to his left of his home stance, -1 to his right."""
    home = np.asarray(h.natural.home, float)
    fwd = np.array([math.cos(home[2]), math.sin(home[2])])
    left = np.array([-fwd[1], fwd[0]])
    return 1.0 if float((h.frame.point(point_w)[:2] - home[:2]) @ left) >= 0 else -1.0


def point_after_stance(h, point_w, goal) -> np.ndarray:
    """Move a body-relative point into the world at a planned stance.

    ``probe_from`` solves the future reach on the current body. Its resulting
    forearm must be moved back to the future stance before checking stationary
    world obstacles such as the holder. Heights are unchanged by planar steps.
    """
    start = np.asarray(h.natural.stance(), float)
    point = h.frame.point(np.asarray(point_w, float))
    angle = float(goal[2] - start[2])
    c, s = math.cos(angle), math.sin(angle)
    xy = np.asarray(goal[:2]) + np.array([[c, -s], [s, c]]) @ (point[:2] - start[:2])
    return h.frame.world_point(np.r_[xy, point[2]])


def segment_distance(p, a, b) -> float:
    ab = b - a
    t = float(np.clip((p - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def yaw_of(v) -> float:
    return math.degrees(math.atan2(float(v[1]), float(v[0])))


def wrap180(deg: float) -> float:
    """An angle in (-90, 90] modulo 180 (a channel or a stick line has no sign)."""
    return (deg + 90.0) % 180.0 - 90.0


def rolled_thread_frame(rotation, offset, axis, degrees):
    """Roll the held fruit around its aligned channel without losing alignment."""
    axis = np.asarray(axis, float)
    turn = Rotation.from_rotvec(math.radians(degrees) * axis / np.linalg.norm(axis)).as_matrix()
    return turn @ rotation, turn @ offset


def actual_wrist(h, side: str) -> np.ndarray:
    return h.data.xmat[h.hand_body[side]].reshape(3, 3).copy()


def tilt_between(chan, axis) -> float:
    return math.degrees(math.acos(min(1.0, abs(float(np.dot(chan, axis))))))


def pinch_on_stick(scene: FruitScene, h, side: str, piece: str, skewer: str):
    """(rotation, closure, yaw) of a top pinch of a piece on the held stick: the thumb->index axis as near across the
    stick as the hand's natural yaw range allows (the pads then stay off the neighbours along the stick)."""
    h.natural.prepare_bowl_hand(side)
    pinch = h.natural.index_pinches[side]
    _, axis, _, _ = scene.stick(skewer)
    across = wrap180(yaw_of(axis) + 90.0)
    from cooke.kitchen.props import geom_points

    pts = geom_points(scene.model, scene.data, scene.geoms(piece))
    lo, hi = pts.min(0), pts.max(0)
    point = np.r_[(lo[:2] + hi[:2]) / 2, hi[2] + PAD_ABOVE_M]
    yaws = sorted(np.arange(PUSH_YAW_RANGE[0], PUSH_YAW_RANGE[1] + 0.1, 7.5),
                  key=lambda y: abs(wrap180(y - across)))  # fmt: skip
    for yaw in yaws:
        f = yaw_rotation(yaw) @ [1.0, 0.0, 0.0]
        closure = pinch.closure_for(float(np.ptp(pts @ f)) + 0.003)
        R = pinch_rotation(pinch, closure, f)
        miss, lean = ik_probe(h, side, point, R, closure)
        if natural_pose(miss, lean, NEAR_LEAN_RANGE):
            return R, closure, float(yaw)
    raise sk.SkillError(f"no natural pinch of {piece} on the stick")


def walk_fore_aft(scene: "FruitScene") -> bool:
    if not motion_settings.WALK or WALK_FA_MODE == "0":
        return False
    return WALK_FA_MODE == "1" or scene.body(HOLDERS["shared"]) >= 0


def carried_stick_clearance(scene: "FruitScene", h, skewer: str, goal) -> float:
    """The loaded stick in his other hand, moved with his body from the current stance to ``goal`` (H x, y, yaw; the
    stick turns about his pelvis with the turn), against the skewers standing in the shared holder (segment distance,
    m); inf when nothing stands there."""
    standing = [n for n in scene.skewers if n != skewer and scene_queries.in_holder(scene, n) is not None]
    if not standing or skewer not in scene.skewers:
        return math.inf
    cur = np.asarray(h.natural.stance(), float)
    goal = np.asarray(goal, float)
    c0 = h.frame.world_point(np.r_[cur[:2], 0.0])[:2]
    c1 = h.frame.world_point(np.r_[goal[:2], 0.0])[:2]
    dyaw = float(goal[2] - cur[2])
    Rz = np.array([[math.cos(dyaw), -math.sin(dyaw)], [math.sin(dyaw), math.cos(dyaw)]])
    centre, axis, tip_end, back = scene.stick(skewer)
    ends = []
    for e in (centre + axis * back, centre + axis * tip_end):
        xy = c1 + Rz @ (e[:2] - c0)
        ends.append(np.r_[xy, e[2] + STEP_LIFT_M])
    best = math.inf
    for n in standing:
        c, a, te, bk = scene.stick(n)
        best = min(best, segments_distance(ends[0], ends[1], c + a * bk, c + a * te))
    return best
