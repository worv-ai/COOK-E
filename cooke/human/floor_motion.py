"""Supported floor pinches using the ordinary human motion and grasp phases."""

from copy import deepcopy
import math

import mujoco
import numpy as np

from .gr1_mobile_base import BASE_JOINTS, pelvis_lock
from .natural_human import COMFORT_REACH, SHOULDER_X, STANCE_MARGIN, min_jerk, step_frames


def floor_capable(human):
    """Only models with the supported height/hinge drives can attempt floor recovery."""
    return tuple(getattr(human, "base_names", ())) == BASE_JOINTS and pelvis_lock(human.model) is not None


def stance_candidates(human, point):
    """The bounded, object-relative stance set used by floor pickup planning."""
    initial = human.natural.stance()
    aheads = getattr(human, "floor_stance_aheads", (0.4, 0.5))
    laterals = getattr(human, "floor_stance_laterals", (2.1, 1.7, 2.5))
    farthest = float(getattr(human, "floor_stance_step_m", 0.35))
    candidates = []
    for turn in (0.0, math.pi / 2, -math.pi / 2, math.pi):
        yaw = initial[2] + turn
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        left = np.array([-forward[1], forward[0]])
        for side, sign in (("r", -1), ("l", 1)):
            for ahead in (a * COMFORT_REACH for a in aheads):
                for lateral in (x * SHOULDER_X for x in laterals):
                    goal = initial.copy()
                    goal[:2] = point[:2] - ahead * forward - sign * lateral * left
                    goal[2] = yaw
                    distance = float(np.linalg.norm(goal[:2] - initial[:2]))
                    if distance <= farthest:
                        candidates.append((distance + 0.03 * abs(turn), goal, side))
    return sorted(candidates, key=lambda row: row[0])


def source_supported(scene, human, item):
    """A supported actor also needs an admissible stance near this source."""
    if not floor_capable(human) or human.natural is None:
        return False
    point = human.frame.point(scene.centre(item))
    return any(human.natural.stance_ok(standing, 0.0) for _, standing, _ in stance_candidates(human, point))


def _walk(h, goal):
    natural = h.natural
    start = natural.stance()
    count = step_frames(float(np.linalg.norm(goal[:2] - start[:2])), float(goal[2] - start[2]), h.slowdown, h.play_dt)
    stances = start + min_jerk(count + 1)[1:, None] * (goal - start)
    legs = natural._legs(stances)
    frames = [h.body.joints().copy() for _ in stances]
    natural._check_path(stances, frames, legs, payload=True)
    natural.pending = (np.array([natural.base_q(s) for s in stances]), legs)
    natural.set_stance(goal)
    return frames


def _feet_at(h, stance):
    """Nominal foot anchors after the existing gait has completed this stance."""
    ik, natural = h.body.ik, h.natural
    saved = ik.d.qpos.copy()
    try:
        ik.d.qpos[[ik._qadr(n) for n in h.leg_names]] = natural.legs0
        mujoco.mj_kinematics(ik.m, ik.d)
        transform = natural.pelvis_transform(stance, 0.0)
        feet = {}
        for side in "lr":
            bid = ik.m.body(side + "_foot_roll").id
            position = transform[:3, :3] @ ik.d.xpos[bid] + transform[:3, 3]
            rotation = transform[:3, :3] @ ik.d.xmat[bid].reshape(3, 3)
            feet[side] = np.r_[position, math.atan2(rotation[1, 0], rotation[0, 0])]
        return feet
    finally:
        ik.d.qpos[:] = saved
        mujoco.mj_kinematics(ik.m, ik.d)


def _walk_phase(name, goal):
    expected = {}

    def plan(h):
        standing = goal(h) if callable(goal) else goal
        expected.update(stance=standing.copy(), feet=_feet_at(h, standing))
        h.hold_stance = True
        return _walk(h, standing)

    def arrival(h):
        base = h.model.body("base").id
        point = h.frame.point(h.data.xpos[base])
        rotation = h.frame.rotation(h.data.xmat[base].reshape(3, 3))
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        delta = yaw - expected["stance"][2]
        error = dict(
            position_m=float(np.linalg.norm(point - expected["stance"][[0, 1, 3]])),
            rotation_rad=abs(math.atan2(math.sin(delta), math.cos(delta))),
            feet_m=max(
                float(
                    np.linalg.norm(
                        h.frame.point(h.data.xpos[h.model.body(s + "_foot_roll").id]) - expected["feet"][s][:3]
                    )
                )
                for s in "lr"
            ),
        )
        return (
            error["position_m"] <= 0.005 and error["rotation_rad"] <= math.radians(3) and error["feet_m"] <= 0.005
        ), error

    return dict(kind="frames", name=name, plan=plan, arrival=arrival)


FLOOR_WALKS = 2
WALK_BACK_OFF_M = 0.25


def walk_goal(stance, point, stop: float) -> np.ndarray:
    """The stance ``stop`` m short of ``point`` (H, xy) on the way there from ``stance``, turned to face it (by the
    smaller turn, so the gait interpolates the yaw the short way round)."""
    stance = np.asarray(stance, float)
    to = np.asarray(point[:2], float) - stance[:2]
    off = float(np.linalg.norm(to))
    if off < 1e-6:
        return stance.copy()
    goal = stance.copy()
    goal[:2] = np.asarray(point[:2], float) - stop * to / off
    heading = math.atan2(to[1], to[0])
    goal[2] = stance[2] + math.atan2(math.sin(heading - stance[2]), math.cos(heading - stance[2]))
    return goal


def _choose(scene, h, item):
    """Bounded target-relative stance search; all IK writes stay in the private solver."""
    from .bowl_pinch import select_grasp
    from .bowl_skill_motion import bowl_pick

    natural, body = h.natural, h.body
    initial, transform, saved = natural.stance(), body.T.copy(), body.save()
    if abs(initial[3] - natural.home[3]) > 0.005 or abs(natural.pelvis_pitch()) > math.radians(3):
        raise ValueError("Floor stance search requires actual upright arrival first")
    fields = ("kind", "item", "upright", "width", "carried_grasps", "bowl_grasps")
    state = {name: deepcopy(getattr(natural, name)) for name in fields}
    pending, pending_support = natural.pending, deepcopy(natural.pending_support)
    fixtures = natural.fixtures
    natural.fixtures = [(np.asarray(lo) - STANCE_MARGIN, np.asarray(hi) + STANCE_MARGIN) for lo, hi in fixtures]
    old_lean, old_wrist = h.motion_lean_deg, h.motion_wrist_free
    point = h.frame.point(scene.centre(item))
    candidates = stance_candidates(h, point)
    rejected = []
    try:
        h.motion_lean_deg, h.motion_wrist_free = 69.0, True
        if not candidates:
            raise ValueError("No supported floor grasp: no standing pose within the supported walking range")
        for _, standing, side in candidates:
            body.restore(saved)
            natural.set_stance(standing, pitch=0.0)
            if not natural.stance_ok(standing, 0.0):
                rejected.append("standing pose intersects a fixture")
                continue
            feet = _feet_at(h, standing)
            crouched = standing.copy()
            crouched[3] = natural.home[3] - 0.30
            pitch = math.radians(30)
            try:
                natural.crouch_frames(crouched[3], pitch=pitch, feet=feet)
                legs = natural.pending[1][-1:]
                natural.prepare_bowl_hand(side)
                natural.classify(side, item)
                grasp = select_grasp(scene, item, h, side)
                if grasp.reach_error_m > 0.02:
                    rejected.append(f"{side} grasp miss {grasp.reach_error_m:.3f}m")
                    continue
                natural._check_path([crouched], [grasp.joints], legs, [pitch])
                pick = bowl_pick(scene, h, item, {}, hand=side, hold_stance=True)
                prepare_pick = next(p["fn"] for p in pick if p["kind"] == "call")
                approach = next(p["steps"][0] for p in pick if p.get("name") == "approach above the piece")

                def prepare_approach(driver):
                    driver.body.restore(saved)
                    driver.natural.set_stance(crouched, pitch=pitch)
                    driver.hold_base = driver.natural.base_q(crouched, pitch)
                    driver.hold_legs = legs[0].copy()
                    driver.body.ik.d.qpos[[driver.body.ik._qadr(n) for n in driver.leg_names]] = legs[0]
                    mujoco.mj_kinematics(driver.body.ik.m, driver.body.ik.d)
                    driver.target = driver.body.joints().copy()
                    driver.motion_lean_deg, driver.motion_wrist_free = 69.0, True
                    prepare_pick(driver)

                if not h.preview_reach(approach, prepare=prepare_approach):
                    rejected.append(f"{side} original approach path refused")
                    continue
                body.restore(saved)
                natural.set_stance(initial, pitch=0.0)
                _walk(h, standing)
                return dict(
                    stance=standing,
                    hand=side,
                    height=crouched[3],
                    pitch_deg=30.0,
                    reach_error_m=grasp.reach_error_m,
                    rejected=len(rejected),
                )
            except ValueError as exc:
                rejected.append(str(exc))
        raise ValueError("No supported floor grasp: " + "; ".join(rejected[-3:]))
    finally:
        natural.fixtures = fixtures
        natural.pending, natural.pending_support = pending, pending_support
        h.motion_lean_deg, h.motion_wrist_free = old_lean, old_wrist
        for name, value in state.items():
            setattr(natural, name, value)
        body.T = transform
        body.ik.set_base(transform)
        body.restore(saved)


def floor_upright_phases(human, item):
    """Resume a checked supported withdrawal before any ordinary held-item placement."""
    from cooke.human.human_skills import SkillError, SKILL_MISS_M, to_point

    natural = human.natural
    if natural is None or not floor_capable(human):
        return []
    if abs(natural.stance()[3] - natural.home[3]) <= 0.005 and abs(natural.pelvis_pitch()) <= math.radians(3):
        return []
    origin = natural.support_origin
    if origin is None or origin.get("item") != item or not origin.get("approach"):
        raise SkillError("Supported carrying recovery requires its recorded approach")
    expected = {}

    def prepare(h):
        h.hold_stance, h.straight_reach = True, True
        h.motion_lean_deg, h.motion_wrist_free = 69.0, True

    def clear_floor(h):
        if origin.get("cleared") or h.measured_pinch(h.holding(item))[2] >= origin["hover_height"] - SKILL_MISS_M:
            return None
        return to_point(
            lambda driver: np.r_[
                driver.frame.world_point(driver.body.pinch(driver.holding(item)))[:2], origin["hover_height"]
            ],
            lambda driver: driver.holding(item),
        )(h)

    def retreat(h):
        if item not in h.attached:
            raise ValueError("Floor recovery lost its grasp before the supported retreat")
        h.hold_stance = True
        h.motion_lean_deg, h.motion_wrist_free = 69.0, True
        if origin.get("cleared"):
            return []
        current_stance = h.natural.stance()
        if (
            np.linalg.norm(current_stance[[0, 1, 3]] - origin["stance"][[0, 1, 3]]) > 0.005
            or abs(h.natural.pelvis_pitch() - origin["pitch"]) > math.radians(3)
            or abs(
                math.atan2(
                    math.sin(current_stance[2] - origin["stance"][2]), math.cos(current_stance[2] - origin["stance"][2])
                )
            )
            > math.radians(3)
        ):
            raise ValueError("The supported stance changed; its old arm path must be replanned")
        frames = [q.copy() for q in reversed(origin["approach"])]
        fingers = [i for i, name in enumerate(h.body.names) if name.startswith(("rh_", "lh_"))]
        arm = [i for i in range(len(h.body.names)) if i not in fingers]
        current = h.body.joints().copy()
        nearest = int(np.argmin([np.linalg.norm(q[arm] - current[arm]) for q in frames]))
        frames = frames[nearest:]
        for q in frames:
            q[fingers] = h.target[fingers]
        count = max(2, int(math.ceil(np.max(np.abs(frames[0] - current)) / h.play_dt)))
        frames = [current + a * (frames[0] - current) for a in min_jerk(count + 1)[1:]] + frames
        stances = np.repeat(current_stance[None, :], len(frames), axis=0)
        h.natural._check_path(stances, frames, None, payload=True)
        h.natural.pending = (np.array([h.natural.base_q(s) for s in stances]), None)
        expected.update(arm=arm, joints=frames[-1][arm].copy())
        return frames

    def arrival(h):
        if origin.get("cleared"):
            return True, {}
        actual = np.array([h.data.qpos[h.model.joint(h.body.names[i]).qposadr[0]] for i in expected["arm"]])
        error = float(np.max(np.abs(actual - expected["joints"])))
        arrived = error <= math.radians(3)
        if arrived:
            origin["cleared"] = True
        return arrived, dict(joint_error_rad=error)

    def face_worktop(h):
        goal = h.natural.stance()
        goal[2] = origin["yaw"]
        return goal

    def finish(h):
        h.hold_stance = False
        h.motion_lean_deg, h.motion_wrist_free = origin["lean"], origin["wrist"]

    return [
        dict(kind="call", fn=prepare),
        dict(kind="steps", name="finish lifting the recovered ingredient", steps=[clear_floor]),
        dict(
            kind="hold",
            name="confirm floor clearance",
            activity="active_work",
            required=True,
            timeout=0.6,
            until=lambda h: origin.get("cleared")
            or h.measured_pinch(h.holding(item))[2] >= origin["hover_height"] - SKILL_MISS_M,
        ),
        dict(kind="frames", name="clear the floor with the held ingredient", plan=retreat, arrival=arrival),
        dict(
            kind="posture",
            name="stand with the recovered ingredient",
            height=lambda h: h.natural.home[3],
            pitch_deg=0.0,
            lean_deg=69.0,
            wrist_free=True,
        ),
        _walk_phase("face the work surface", face_worktop),
        dict(kind="call", fn=finish),
    ]


def floor_pick_phases(scene, human, item, info):
    """Pick a low flat ingredient, clear its approach, and finish upright holding it."""
    from .bowl_skill_motion import bowl_pick
    from cooke.human.human_skills import SkillError

    if not floor_capable(human):
        raise SkillError("This human model cannot perform supported floor recovery")
    route = {}

    def remember_approach(h, frames):
        h.natural.support_origin.update(
            approach=[q.copy() for q in frames],
            item=item,
            stance=h.natural.stance().copy(),
            pitch=h.natural.pelvis_pitch(),
            legs=h.hold_legs.copy(),
            cleared=False,
            hover_height=float(h.frame.world_point(h.body.pinch(info["hand"]))[2]),
        )

    def stand_with_item(h):
        h.queue[:0] = floor_upright_phases(h, item)

    def restore(h):
        h.hold_stance = False
        h.motion_lean_deg, h.motion_wrist_free = route["lean"], route["wrist"]

    def face_worktop(driver):
        goal = driver.natural.stance()
        goal[2] = route["yaw"]
        return goal

    def walk_first(h) -> list[dict] | None:
        """The walk to an object lying beyond the stance search (the driver's opt-in ``floor_walk_from_m``: farther
        than this from his feet; Kitchen Cleanup): a step straight back from the work surface first (turning on the
        spot a hand's width from the worktop swept the avatar's skin into it), then the walk to
        ``floor_stance_step_m`` short of the object, facing it; the stance search then steps beside it from there as
        for an object at his feet. A bottle that rolled 1.3 m behind him when the hovering hand touched it was out
        of reach for the rest of the episode (in a perturbed run); a person walks after it. Every leg is checked like
        any stance change (_walk: fixtures, loose things underfoot); an object across the worktop stays out of
        reach. None: no walk needed."""
        walk_from = getattr(h, "floor_walk_from_m", None)
        if walk_from is None:
            return None
        point, stance = h.frame.point(scene.centre(item)), h.natural.stance()
        off = float(np.linalg.norm(point[:2] - stance[:2]))
        if off <= float(walk_from):
            return None
        if route.get("walks", 0) >= FLOOR_WALKS:
            raise SkillError(f"the {item} still lies {off:.2f} m from you after {FLOOR_WALKS} walks to it")
        farthest = float(getattr(h, "floor_stance_step_m", 0.35))

        def goal(driver):
            here = driver.natural.stance()
            there = driver.frame.point(scene.centre(item))
            for stop in (farthest, farthest + 0.10, farthest - 0.10):
                candidate = walk_goal(here, there, stop)
                if driver.natural.stance_ok(candidate, 0.0):
                    return candidate
            raise ValueError(f"no clear standing place within {farthest:.2f} m of the {item} on the floor "
                             f"{float(np.linalg.norm(there[:2] - here[:2])):.2f} m from you")  # fmt: skip

        phases = []
        if not route.get("walks"):
            back = stance.copy()
            back[:2] -= WALK_BACK_OFF_M * np.array([math.cos(stance[2]), math.sin(stance[2])])
            route["from"] = stance.copy()
            if h.natural.stance_ok(back, 0.0):
                phases.append(_walk_phase("step back from the work surface", back))
                route["back"] = back
        route["walks"] = route.get("walks", 0) + 1
        return phases + [_walk_phase(f"walk to the fallen {item}", goal), dict(kind="call", fn=plan)]

    def walk_back(h):
        """Back to where he stood before the walk (``route["from"]``) by the way he came: to the step-back point
        behind it first, then straight in to it (floor_upright_phases turned him toward the work surface already);
        nothing without a walk."""
        if "from" not in route:
            return
        legs = [route[k].copy() for k in ("back", "from") if k in route]
        h.queue[:0] = [_walk_phase("walk back to the work surface", lambda driver, g=g: g) for g in legs] + [
            dict(kind="call", fn=restore)
        ]

    def plan(h):
        h.sync_pose()
        if "yaw" not in route:
            route.update(
                h.natural.support_origin
                or dict(yaw=h.natural.stance()[2], lean=h.motion_lean_deg, wrist=h.motion_wrist_free)
            )
        if abs(h.natural.stance()[3] - h.natural.home[3]) > 0.005 or abs(h.natural.pelvis_pitch()) > math.radians(3):
            h.queue[:0] = [
                dict(
                    kind="posture",
                    name="stand before choosing another floor approach",
                    height=lambda driver: driver.natural.home[3],
                    pitch_deg=0.0,
                    lean_deg=69.0,
                    wrist_free=True,
                ),
                _walk_phase("return to the work surface before replanning", face_worktop),
                dict(kind="call", fn=restore),
                dict(kind="call", fn=plan),
            ]
            return
        walk = walk_first(h)
        if walk is not None:
            h.queue[:0] = walk
            return
        try:
            candidate = _choose(scene, h, item)
        except ValueError as exc:
            raise SkillError(str(exc)) from exc
        info["floor_posture"] = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in candidate.items()}
        h._emit("floor_posture", item=item, **info["floor_posture"])
        pick = bowl_pick(scene, h, item, info, hand=candidate["hand"], hold_stance=True)
        approach = next(i for i, p in enumerate(pick) if p.get("name") == "approach above the piece")
        pick[approach]["on_planned"] = remember_approach

        h.queue[:0] = [
            _walk_phase("step beside the fallen ingredient", candidate["stance"]),
            dict(
                kind="posture",
                name="crouch over supported feet",
                height=candidate["height"],
                pitch_deg=candidate["pitch_deg"],
                lean_deg=69.0,
                wrist_free=True,
                origin={k: route[k] for k in ("yaw", "lean", "wrist")},
            ),
            *pick,
            dict(kind="call", fn=stand_with_item),
            dict(kind="call", fn=walk_back),
        ]

    return [dict(kind="call", fn=plan)]
