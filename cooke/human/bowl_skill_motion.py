"""Fixed live skill phases for overhead bowl picks (a T5/T6b adaptation)."""

import numpy as np
import time

CLEARANCE_M = 0.08
LEVEL_M = 0.30


def measured_pinch(h, side: str) -> np.ndarray:
    """Actual pad midpoint in world metres, from the live wrist pose."""
    return h.measured_pinch(side)


def is_support(scene, item: str) -> bool:
    """A support-kind food item (wide payload). Props outside the food list, the ingredient dishes ReturnDish lifts by
    the rim, are not: two seeds once raised KeyError on sauce_bowl_r_3 and cracker_source_r_1 here."""
    return (scene.items.get(item) or {}).get("kind") == "support"


def stationary_items(scene, human):
    """Items whose height can determine a static pick/carry clearance.

    Partner-held geometry is admitted by the shared motion guard. Treating it
    as a stationary obstacle makes a passing payload raise the approach target
    out of reach; its release restores ordinary static clearance treatment.
    """
    holders = scene.engine.state.get("holders") or {}
    return (n for n in scene.items if scene.in_play(n) and (not holders.get(n) or n in human.attached))


def bowl_pick(
    scene, human, item: str, info: dict, target_points=None, *, before_grasp=None, destination=None, hand=None,
    hold_stance=False,
) -> list[dict]:
    """Approach above with a rounded empty-hand path, then descend and lift vertically.

    ``target_points(h, side)``: the part to pinch (a dish rim, ReturnDish); default the whole object.
    """
    from cooke.human import human_skills as sk
    from cooke.human.bowl_pinch import select_grasp

    if not hold_stance and scene.centre(item)[2] < scene.top(scene.plate) - 0.1:
        from .floor_motion import floor_pick_phases

        return floor_pick_phases(scene, human, item, info)

    side = hand
    state = {}

    def pick_side(h):
        nonlocal side
        if side is None:
            side = h.natural.side_for(item, h.objects_h())
            info["hand_selection"] = "object lateral position relative to home stance"
        return side

    def prepare(h):
        started = time.perf_counter()
        h.extra_rot[side] = h.wrist_rotation[side] = None
        h.natural.prepare_bowl_hand(side)
        h.force_side, h.hold_stance, h.straight_reach = side, hold_stance, True
        h.natural.classify(side, item)
        grasp = select_grasp(
            scene, item, h, side, destination() if destination is not None else None,
            target_points(h, side) if target_points else None,
        )
        h.natural.bowl_grasps[side] = (h.frame.rotation(grasp.rotation), grasp.closure)
        state["grasp"] = grasp
        b = scene.body(item)
        local = scene.data.xmat[b].reshape(3, 3).T @ (grasp.point - scene.data.xpos[b])
        h.grab_points[item] = lambda: scene.data.xpos[b] + scene.data.xmat[b].reshape(3, 3) @ local
        if grasp.approach is not None:
            state["entry_offset"] = scene.data.xmat[b].reshape(3, 3).T @ (grasp.approach - grasp.point)
        near_tops = [
            scene.top(n)
            for n in stationary_items(scene, h)
            if n != item
            and np.linalg.norm(scene.centre(n)[:2] - grasp.point[:2]) < 0.25
            and scene.box(n)[0][2] < scene.top(item) + LEVEL_M
        ]
        state["height"] = max([scene.top(item), *near_tops]) + CLEARANCE_M
        info.update(
            approach_height_m=state["height"],
            grasp_selection_s=grasp.selection_s,
            grasp_clearance_m=grasp.clearance_m,
            grasp_reach_error_m=grasp.reach_error_m,
            grasp_lean_deg=grasp.lean_deg,
            hand=side,
        )
        info["grasp_total_s"] = time.perf_counter() - started

    def entry(h):
        p = h.grab_points[item]().copy()
        if "entry_offset" in state:
            p += scene.data.xmat[scene.body(item)].reshape(3, 3) @ state["entry_offset"]
        return p

    def hover(h):
        p = entry(h)
        p[2] = state["height"]
        return p

    def align_over(h):
        p = h.frame.world_point(h.body.pinch(side))
        correction = entry(h)[:2] - measured_pinch(h, side)[:2]
        applied = np.clip(correction, -0.04, 0.04)
        h._emit(
            "hand_alignment",
            stage="grasp",
            item=item,
            hand=side,
            error_xy_m=correction.tolist(),
            correction_xy_m=applied.tolist(),
        )
        p[:2] += applied
        return p

    lift = float(getattr(human, "bowl_approach_lift", 0.0) or 0.0)

    def lifted(h):
        p = hover(h)
        p[2] += lift
        return p

    def out_from_under(h):
        here = h.body.pinch(side)
        if not h.natural.under_worktop(here):
            return None
        labels = h.natural._rise("left" if side == "l" else "right", here, here, here[2])
        return sk.by_hand_from_labels(labels)

    def raise_toward(h):
        here = h.body.pinch(side)
        above = lifted if lift else hover
        target = h.frame.point(above(h))
        labels = h.natural._rise("left" if side == "l" else "right", here, target, target[2])
        axes = sk.to_point(above, lambda h: side, gripper=1.0)(h)
        via = sk.by_hand_from_labels(labels)[side]
        axes[side]["via"] = [via.get(axis, here[i]) for i, axis in enumerate(("x", "y", "z"))]
        return axes

    def clear_before_turn(h):
        from cooke.kitchen.props import geom_points

        p = h.frame.world_point(h.body.pinch(side))
        measured = measured_pinch(h, side)
        hand = geom_points(h.model, h.data, h.hand_geoms[side])
        depth = max(0.0, measured[2] - hand[:, 2].min())
        p[2] = max(p[2], scene.top(item) + depth + CLEARANCE_M)
        return p

    def close(h):
        if before_grasp is not None:
            before_grasp(h)
        return sk.grip(lambda h: side, 0.0)(h)

    def held(h):
        if item not in h.attached:
            raise sk.SkillError(f"thumb/index pinch did not hold {item}")

    def settle(target):
        return dict(
            kind="hold",
            name="let the hand settle",
            activity="active_work",
            required=True,
            timeout=0.6,
            until=lambda h: np.linalg.norm(measured_pinch(h, side) - target(h)) <= sk.GRAB_RADIUS_M,
        )

    return [
        dict(kind="stance", point=lambda h: scene.centre(item), side=pick_side, max_step=0.35, fixed=hold_stance),
        *(
            [dict(kind="steps", name="lift beside the support", steps=[sk.to_point(clear_before_turn, lambda h: side)])]
            if is_support(scene, item)
            else []
        ),
        dict(kind="call", fn=prepare),
        dict(kind="steps", name="approach above the piece",
             steps=[out_from_under, raise_toward, *([sk.to_point(hover, lambda h: side)] if lift else [])]),
        dict(kind="call", fn=lambda h: setattr(h, "hold_stance", True)),
        settle(hover),
        dict(
            kind="steps",
            name="align above the piece",
            steps=[sk.to_point(align_over, lambda h: side) for _ in range(2)],
        ),
        dict(
            kind="steps",
            name="straight down into the bowl",
            steps=[sk.to_point(entry, lambda h: side)],
        ),
        *(
            [
                dict(
                    kind="steps",
                    name="enter the exposed edge",
                    steps=[sk.to_point(lambda h: h.grab_points[item](), lambda h: side)],
                )
            ]
            if is_support(scene, item)
            else []
        ),
        settle(lambda h: h.grab_points[item]()),
        dict(kind="steps", name="thumb and index pinch", steps=[close]),
        dict(kind="call", fn=held),
        dict(
            kind="steps",
            name="straight up out of the bowl",
            steps=[
                sk.to_point(
                    lambda h: np.r_[h.frame.world_point(h.body.pinch(side))[:2], state["height"]], lambda h: side
                )
            ],
        ),
    ]


def carry_target(scene, h, item, drop):
    """Approach above a destination, retaining the measured object-to-pinch offset."""
    pinch = measured_pinch(h, h.holding(item))
    release = np.asarray(drop) + (pinch - scene.centre(item))
    return np.r_[release[:2], max(pinch[2], release[2] + CLEARANCE_M)]


def carry_clearance(scene, h, item, drop, *, minimum=None):
    """A vertical pre-transfer goal from live hand, payload and support geometry."""
    p = h.frame.world_point(h.body.pinch(h.holding(item)))
    from .adaptive_placement import segment_hits_box
    from cooke.kitchen.props import geom_points

    side = h.holding(item)
    pinch = measured_pinch(h, side)
    points = np.vstack(
        (geom_points(h.model, h.data, h.hand_geoms[side]), geom_points(h.model, h.data, scene.geoms(item)))
    )
    radius = np.max(np.abs(points[:, :2] - pinch[:2]), axis=0) + 0.02
    depth = max(0.0, pinch[2] - points[:, 2].min())
    if is_support(scene, item):
        reach = float(np.max(np.linalg.norm(points - pinch, axis=1)))
        radius[:] = reach + 0.02
        depth = reach
    target = np.asarray(drop) + pinch - scene.centre(item)
    tops = []
    stationary = set(stationary_items(scene, h))
    if is_support(scene, item):
        stationary.update(c["name"] for group in scene.engine.containers.values() for c in group)
    for n in stationary:
        if n == item:
            continue
        lo, hi = scene.box(n)
        if segment_hits_box(pinch[:2], target[:2], lo[:2] - radius, hi[:2] + radius):
            tops.append(hi[2])
    if minimum is not None:
        tops.append(float(minimum) - 0.02)
    p[2] = max(p[2], max(tops, default=pinch[2] - depth) + depth + 0.02)
    return p


def bowl_place(scene, item: str, drop, *, support_z=None, orientation=None) -> list[dict]:
    """Carry above, lower vertically, release, then round the empty-hand retreat."""
    from cooke.human import human_skills as sk

    state = {}

    def align_orientation(h):
        if orientation is None:
            return
        side = h.holding(item)
        actual = scene.data.xmat[scene.body(item)].reshape(3, 3)
        commanded = h.frame.world_rotation(h.body.hand_rotation(side))
        h.wrist_rotation[side] = h.frame.rotation(np.asarray(orientation) @ actual.T @ commanded)

    def clear_for_step(h):
        return carry_clearance(scene, h, item, drop())

    def over(h):
        from scipy.spatial.transform import Rotation
        from .adaptive_placement import plane_correction
        from cooke.kitchen.props import geom_points

        side = h.holding(item)
        points = geom_points(scene.model, scene.data, scene.geoms(item))
        b = scene.body(item)
        local = (points - scene.data.xpos[b]) @ scene.data.xmat[b].reshape(3, 3)
        size = np.ptp(local, axis=0)
        if (
            getattr(h, "reach_profile", None) is None
            and (support_z is None or is_support(scene, item))
            and np.min(size) < 0.5 * np.partition(size, 1)[1]
        ):
            wrist = h._hand_pose(side)[1]
            carried = wrist @ h.attached[item][2]
            axis, angle = plane_correction(carried, size)
            goal = Rotation.from_rotvec(axis * angle).as_matrix() @ wrist
            if orientation is not None:
                goal = np.asarray(orientation) @ h.attached[item][2].T
            h.wrist_rotation[side] = h.frame.rotation(goal)
            state["thin_axis"] = int(np.argmin(size))
        return carry_target(scene, h, item, drop())

    def release(h):
        def check():
            miss = float(np.linalg.norm(scene.centre(item)[:2] - drop()[:2]))
            if not np.isfinite(miss) or miss > (0.02 if support_z is not None else 0.045):
                return f"the carried piece did not reach the destination ({miss * 100:.1f} cm away)"
            if "thin_axis" in state:
                normal = scene.data.xmat[scene.body(item)].reshape(3, 3)[:, state["thin_axis"]]
                tilt = float(np.degrees(np.arccos(np.clip(abs(normal[2]), 0.0, 1.0))))
                if tilt > 5.0:
                    return f"the carried piece has not reached its placement plane ({tilt:.1f} degrees)"
            if orientation is not None:
                from scipy.spatial.transform import Rotation

                actual = scene.data.xmat[scene.body(item)].reshape(3, 3)
                error = float(np.degrees(Rotation.from_matrix(np.asarray(orientation).T @ actual).magnitude()))
                if error > 5.0:
                    return f"the carried object has not reached its reserved orientation ({error:.1f} degrees)"
            if support_z is not None:
                gap = float(scene.box(item)[0][2] - support_z())
                expected = state.get("release_gap")
                if expected is None or not np.isfinite(gap) or not expected - 0.003 <= gap <= expected + 0.006:
                    return f"the carried object did not reach its release height ({gap * 100:.1f} cm gap)"
            return None

        h.release_checks[item] = check
        reason = check()
        if reason:
            raise sk.SkillError(reason)
        if support_z is not None:
            h._emit("supported_release", item=item, support_gap_m=float(scene.box(item)[0][2] - support_z()))
        return sk.grip(sk.holder(item), 1.0)(h)

    def align_over(h):
        side = h.holding(item)
        align_orientation(h)
        p = h.frame.world_point(h.body.pinch(side))
        correction = drop()[:2] - scene.centre(item)[:2]
        applied = np.clip(correction, -0.04, 0.04)
        h._emit(
            "hand_alignment",
            stage="place",
            item=item,
            hand=side,
            error_xy_m=correction.tolist(),
            correction_xy_m=applied.tolist(),
        )
        p[:2] += applied
        return p

    def lower(h):
        from .adaptive_placement import placement_target
        from cooke.kitchen.props import geom_points

        side = h.holding(item)
        align_orientation(h)
        pinch = measured_pinch(h, side)
        hand_floor = geom_points(h.model, h.data, h.hand_geoms[side])[:, 2].min()
        target = h.frame.world_point(h.body.pinch(side))
        if support_z is not None:
            floor = scene.box(item)[0][2]
            state["release_gap"] = max(0.002, floor - hand_floor + 0.004)
            correction = np.r_[
                np.clip(drop()[:2] - scene.centre(item)[:2], -0.04, 0.04),
                max(support_z() + 0.002 - floor, support_z() + 0.004 - hand_floor),
            ]
            target = placement_target(pinch, target, correction, state.get("lower_command"))
            state["lower_command"] = target.copy()
            return target
        target[2] += drop()[2] - scene.centre(item)[2]
        target[2] = max(target[2], pinch[2] + drop()[2] - sk.ON_BREAD_DROP + 0.008 - hand_floor)
        return target

    def withdraw_high(h):
        side = h.last_released_side
        here = h.body.pinch(side)
        shoulder = h.body.T[:3, 3] + h.body.T[:3, 1] * (0.16 if side == "l" else -0.16)
        target = h.frame.world_point(
            np.array([shoulder[0], max(shoulder[1], h.table[1] + 0.18), here[2] + CLEARANCE_M])
        )
        axes = sk.to_point(lambda _h: target, lambda _h: side)(h)
        axes[side]["via"] = (here + [0.0, 0.0, CLEARANCE_M]).tolist()
        return axes

    phases = [
        dict(kind="steps", name="raise before the carrying step", steps=[sk.to_point(clear_for_step, sk.holder(item))]),
        dict(kind="stance", point=lambda h: drop(), side=sk.holder(item), max_step=0.35),
        dict(kind="steps", name="carry above the destination", steps=[sk.to_point(over, sk.holder(item))]),
        dict(
            kind="steps",
            name="align above the destination",
            steps=[sk.to_point(align_over, sk.holder(item)) for _ in range(2)],
        ),
        dict(
            kind="steps",
            name="straight down to place",
            steps=[sk.to_point(lower, sk.holder(item))],
        ),
        dict(
            kind="steps",
            name="release the piece",
            steps=[release],
        ),
        dict(
            kind="steps",
            name="withdraw above the bowls",
            steps=[withdraw_high],
        ),
    ]
    if support_z is not None:
        phases.insert(
            5,
            dict(
                kind="steps",
                name="lower to the measured support",
                steps=[sk.to_point(lower, sk.holder(item)) for _ in range(4)],
                until=lambda h: "release_gap" in state
                and state["release_gap"] - 0.003 <= scene.box(item)[0][2] - support_z() <= state["release_gap"] + 0.006
                and np.linalg.norm(scene.centre(item)[:2] - drop()[:2]) <= 0.015,
            ),
        )
    return phases
