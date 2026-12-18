"""Canape placement options isolated from the shared sandwich bowl motion."""
import numpy as np

from cooke.human.bowl_skill_motion import bowl_pick, measured_pinch

def tracked_target(h, side: str, point: np.ndarray) -> np.ndarray:
    """World arm target compensating the current physical hand tracking error.

    This changes an actuator target only. It never changes an object pose or
    writes joints into the live state. Measure the bias above the bowl.
    """
    planned = h.frame.world_point(h.body.pinch(side))
    return np.asarray(point) + planned - measured_pinch(h, side)


def _garnish_clearance_rotation(hand_points, item_points, clearance):
    """Smallest sampled tilt making an 8mm hand clearance geometrically possible.

    Points are measured world offsets from the wrist. Search a deterministic
    0.5-degree / 3-degree polar grid, bounded at 45 degrees. The half-millimetre
    planning reserve does not relax the live 8mm hand or 0..5mm food gates.
    This predicts rigid geometry only; the usual IK and path guards still run.
    """
    hand, food = np.asarray(hand_points, float), np.asarray(item_points, float)
    if any(p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all()
           for p in (hand, food)):
        raise ValueError("garnish orientation requires finite hand and food geometry")
    base = float(hand[:, 2].min() - food[:, 2].min() + clearance)
    if base >= .008:
        return np.eye(3), 0., base
    azimuth = np.deg2rad(np.arange(0., 360., 3.))
    for degrees in np.arange(.5, 45.01, .5):
        angle = np.deg2rad(degrees)
        normals = np.column_stack((np.sin(angle) * np.cos(azimuth),
                                   np.sin(angle) * np.sin(azimuth),
                                   np.full(len(azimuth), np.cos(angle))))
        margins = (hand @ normals.T).min(axis=0) - (food @ normals.T).min(axis=0) + clearance
        index = int(np.argmax(margins))
        if margins[index] >= .0085:
            axis = np.cross(normals[index], [0., 0., 1.]) / np.sin(angle)
            x, y, z = axis
            cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
            rotation = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross
            return rotation, float(degrees), float(margins[index])
    raise ValueError("no garnish clearance orientation within 45 degrees")


def bowl_place(scene, item: str, drop, *, support_top=None, align_low=False, refine_low=False,
               bottom_clearance=None, orient_low_garnish=False,
               garnish_yaw_deg=0.0, max_release_gap_m=.005,
               release_xy_tolerance_m=.008, still_xy_tolerance_m=.001,
               still_required_s=.15, release_ready=None) -> list[dict]:
    """Carry above the destination, lower vertically, open, then retreat vertically."""
    from cooke.human import human_skills as sk

    state = {}
    if not np.isfinite(max_release_gap_m) or not .005 <= max_release_gap_m <= .015:
        raise ValueError("measured release maximum must be within 5..15mm")
    if not np.isfinite(release_xy_tolerance_m) or not .005 <= release_xy_tolerance_m <= .025:
        raise ValueError("measured release XY tolerance must be within 5..25mm")
    if not np.isfinite(still_xy_tolerance_m) or not .001 <= still_xy_tolerance_m <= .003:
        raise ValueError("measured stillness tolerance must be within 1..3mm")
    if not np.isfinite(still_required_s) or not .1 <= still_required_s <= .15:
        raise ValueError("measured stillness duration must be within 0.1..0.15s")
    if bottom_clearance is not None and (
        support_top is None or not np.isfinite(bottom_clearance) or not 0 < bottom_clearance <= max_release_gap_m
    ):
        raise ValueError("measured bowl release requires a support surface and clearance within its measured maximum")
    if orient_low_garnish and bottom_clearance is None:
        raise ValueError("garnish orientation requires measured bottom clearance")
    if not np.isfinite(garnish_yaw_deg) or abs(garnish_yaw_deg) > 45:
        raise ValueError("garnish yaw must be finite and within 45 degrees")

    def garnish_turn(hand, food, wrist):
        tilt, degrees, clearance = _garnish_clearance_rotation(
            hand - wrist, food - wrist,
            min(bottom_clearance, .002) if max_release_gap_m <= .005 else max(0., bottom_clearance - .003)
        )
        yaw = np.deg2rad(garnish_yaw_deg)
        c, s = np.cos(yaw), np.sin(yaw)
        about_vertical = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        return about_vertical @ tilt, degrees, clearance

    def clear_for_step(h):
        p = h.frame.world_point(h.body.pinch(h.holding(item)))
        tops = [scene.top(n) for n in scene.items if n != item and scene.in_play(n)]
        p[2] = max(p[2], max(tops, default=p[2] - 0.20) + 0.20)
        return p

    def over(h):
        pinch = measured_pinch(h, h.holding(item))
        goal = drop()
        offset = pinch - scene.centre(item)
        state["release"] = goal + offset
        return np.r_[state["release"][:2], max(pinch[2], state["release"][2] + 0.20)]

    def release(h):
        release_side = h.holding(item)

        def check():
            if release_ready is not None and release_ready(h):
                return None
            miss = float(np.linalg.norm(scene.centre(item)[:2] - drop()[:2]))
            if not np.isfinite(miss) or miss > 0.045:
                return f"the carried piece did not reach the destination ({miss * 100:.1f} cm away)"
            if bottom_clearance is not None:
                gap = float(scene.box(item)[0][2] - support_top())
                if not np.isfinite(gap) or not 0 <= gap <= max_release_gap_m:
                    return f"measured garnish release gap is outside 0..{max_release_gap_m * 1000:g}mm ({gap * 1000:.3f} mm)"
                if miss > release_xy_tolerance_m:
                    return f"measured garnish release centre is {miss * 1000:.3f} mm away"
                if orient_low_garnish:
                    from cooke.kitchen.props import geom_points

                    hand_floor = float(geom_points(h.model, h.data, h.hand_geoms[release_side])[:, 2].min())
                    if not np.isfinite(hand_floor) or hand_floor - support_top() < .008:
                        return "garnish release hand clearance is below 8mm"
            return None

        h.release_checks[item] = check
        reason = check()
        if reason:
            raise sk.SkillError(reason)
        if bottom_clearance is not None:
            h._emit("garnish_release", item=item, bottom=float(scene.box(item)[0][2]),
                    surface=float(support_top()), centre=scene.centre(item).tolist(),
                    target_gap_m=bottom_clearance, max_gap_m=max_release_gap_m)
            h.slice_descent_guard = None
        return sk.grip(sk.holder(item), 1.0)(h)

    def align_over(h):
        p = h.frame.world_point(h.body.pinch(h.holding(item)))
        correction = drop()[:2] - scene.centre(item)[:2]
        p[:2] += np.clip(correction, -0.04, 0.04)
        return p

    def lower(h):
        from cooke.kitchen.props import geom_points

        side = h.holding(item)
        pinch = measured_pinch(h, side)
        hand_floor = geom_points(h.model, h.data, h.hand_geoms[side])[:, 2].min()
        target = h.frame.world_point(h.body.pinch(side))
        if bottom_clearance is not None:
            target[2] += support_top() + bottom_clearance + .002 - scene.box(item)[0][2]
        else:
            target[2] += drop()[2] - scene.centre(item)[2]
        floor = support_top() if support_top is not None else drop()[2] - sk.ON_BREAD_DROP
        target[2] = max(target[2], pinch[2] + floor + 0.008 - hand_floor)
        return target

    def refine_alignment(h):
        side = h.holding(item)
        if "low_command" not in state:
            point = h.frame.world_point(h.body.engaged[side]).copy()
            state["low_command"], state["low_anchor"] = point, point.copy()
        point = state["low_command"].copy()
        error = drop()[:2] - scene.centre(item)[:2]
        point[:2] += np.clip(error, -0.005, 0.005)
        point[:2] = np.clip(point[:2], state["low_anchor"][:2] - 0.015, state["low_anchor"][:2] + 0.015)
        state["low_command"] = point
        h._emit("low_alignment_refinement", item=item, error_mm=(error * 1000).tolist(), command=point.tolist())
        return point

    def guard_descent(h):
        from cooke.tasks.canape.held_slice_path import HeldSlicePath

        side = h.holding(item)
        if orient_low_garnish and not orientation_arrived(h):
            raise sk.SkillError("achieved garnish orientation cannot preserve hand clearance")
        h.wrist_rotation[side] = h.frame.rotation(h._hand_pose(side)[1])
        h.slice_descent_guard = HeldSlicePath(h, scene, item, support_top)

    def prealign_garnish_turn(h):
        from cooke.kitchen.props import geom_points

        side = h.holding(item)
        wrist, _ = h._hand_pose(side)
        hand = geom_points(h.model, h.data, h.hand_geoms[side])
        food = geom_points(scene.model, scene.data, scene.geoms(item))
        try:
            delta, _, _ = garnish_turn(hand, food, wrist)
        except ValueError as exc:
            raise sk.SkillError(str(exc)) from exc
        projected_food = wrist + delta @ (scene.centre(item) - wrist)
        pinch = h.frame.world_point(h.body.pinch(side)).copy()
        pinch[:2] += np.clip(drop()[:2] - projected_food[:2], -0.04, 0.04)
        return sk.to_point(lambda _: pinch, lambda _: side)(h)

    def orient_garnish(h):
        from cooke.tasks.canape.held_slice_path import HeldSlicePath
        from cooke.kitchen.props import geom_points

        side = h.holding(item)
        wrist, rotation = h._hand_pose(side)
        hand = geom_points(h.model, h.data, h.hand_geoms[side])
        food = geom_points(scene.model, scene.data, scene.geoms(item))
        if min(hand[:, 2].min(), food[:, 2].min()) < support_top() + .05:
            raise sk.SkillError("garnish wrist turn requires 5cm carry clearance")
        try:
            delta, degrees, clearance = garnish_turn(hand, food, wrist)
        except ValueError as exc:
            raise sk.SkillError(str(exc)) from exc
        state["turn_start"] = rotation.copy()
        h.wrist_rotation[side] = h.frame.rotation(delta @ rotation)
        h.carried_turn[side] = dict(start=h.frame.rotation(rotation), target=h.wrist_rotation[side].copy())
        h.slice_descent_guard = HeldSlicePath(h, scene, item, support_top)
        h._emit("garnish_clearance_turn", item=item, angle_deg=degrees,
                yaw_deg=garnish_yaw_deg,
                predicted_hand_clearance_m=clearance)
        return sk.to_point(lambda _: h.frame.world_point(h.body.pinch(side)), lambda _: side)(h)

    def orientation_arrived(h):
        from cooke.kitchen.props import geom_points

        side = h.holding(item)
        rotation = h._hand_pose(side)[1]
        angle = np.degrees(np.arccos(np.clip((np.trace(rotation @ state["turn_start"].T) - 1) / 2, -1., 1.)))
        hand_floor = float(geom_points(h.model, h.data, h.hand_geoms[side])[:, 2].min())
        clearance = hand_floor - float(scene.box(item)[0][2]) + bottom_clearance
        return (np.isfinite(clearance + angle) and clearance >= .008
                and angle <= 45. + abs(garnish_yaw_deg))

    def refine_bottom(h):
        from cooke.tasks.canape.held_slice_path import HeldSlicePath
        from cooke.kitchen.props import geom_points

        side = h.holding(item)
        point = h.frame.world_point(h.body.engaged[side]).copy()
        anchor = state.setdefault("bottom_anchor", point.copy())
        bottom, floor = float(scene.box(item)[0][2]), float(support_top())
        if not np.isfinite(bottom + floor) or bottom < floor:
            raise sk.SkillError("garnish is already below the native support surface")
        hand_floor = float(geom_points(h.model, h.data, h.hand_geoms[side])[:, 2].min())
        if not np.isfinite(hand_floor):
            raise sk.SkillError("garnish descent cannot measure the hand clearance")
        delta = max(floor + bottom_clearance - bottom, floor + .008 - hand_floor)
        point[2] += np.clip(delta, -.03, .03)
        point[2] = np.clip(point[2], anchor[2] - .03, anchor[2] + .03)
        h.slice_descent_guard = HeldSlicePath(h, scene, item, support_top)
        h._emit("garnish_height_refinement", item=item, bottom=bottom, surface=floor,
                hand_floor=hand_floor, command=point.tolist())
        return point

    def bottom_arrived(h):
        gap = float(scene.box(item)[0][2] - support_top())
        return np.isfinite(gap) and 0 <= gap <= max_release_gap_m

    def verified_bounded_landing(h):
        return release_ready is not None and release_ready(h)

    def still_before_release(h):
        if release_ready is not None and release_ready(h):
            return True
        now, centre = float(scene.data.time), scene.centre(item).copy()
        samples = state.setdefault("release_samples", [])
        samples.append((now, centre))
        while len(samples) > 1 and now - samples[1][0] >= still_required_s:
            samples.pop(0)
        return (bottom_arrived(h) and np.linalg.norm(centre[:2] - drop()[:2]) <= release_xy_tolerance_m
                and now - samples[0][0] >= still_required_s
                and max(np.linalg.norm(p - centre) for _, p in samples) <= still_xy_tolerance_m)

    def withdraw_high(h):
        side = h.last_released_side
        here = h.body.pinch(side)
        shoulder = h.body.T[:3, 3] + h.body.T[:3, 1] * (0.16 if side == "l" else -0.16)
        return h.frame.world_point(np.array([shoulder[0], max(shoulder[1], h.table[1] + 0.18), here[2]]))

    return [
        dict(kind="steps", name="raise before the carrying step", steps=[sk.to_point(clear_for_step, sk.holder(item))]),
        dict(kind="stance", point=lambda h: drop(), side=sk.holder(item), max_step=0.35),
        dict(kind="steps", name="carry above the destination", steps=[sk.to_point(over, sk.holder(item))]),
        dict(
            kind="steps",
            name="align above the destination",
            steps=[sk.to_point(align_over, sk.holder(item)) for _ in range(2)],
        ),
        *([
            dict(kind="steps", name="prealign garnish for wrist turn", steps=[prealign_garnish_turn]),
            dict(kind="steps", name="orient garnish above destination", steps=[orient_garnish]),
            dict(kind="hold", name="confirm achieved garnish clearance", required=True, timeout=.8,
                 until=orientation_arrived),
            dict(kind="call", name="lock achieved garnish orientation", fn=guard_descent),
        ] if orient_low_garnish else []),
        *([dict(kind="call", name="guard carried garnish descent", fn=guard_descent)]
          if bottom_clearance is not None else []),
        dict(
            kind="steps",
            name="straight down to place",
            steps=[sk.to_point(lower, sk.holder(item))],
        ),
        *([
            dict(kind="steps", name="align at release height",
                 steps=[sk.to_point(align_over, sk.holder(item)) for _ in range(2)],
                 until=verified_bounded_landing),
            *([dict(kind="steps", name="refine residual placement error",
                    steps=[sk.to_point(refine_alignment, sk.holder(item)) for _ in range(3)],
                    until=lambda h: verified_bounded_landing(h)
                    or np.linalg.norm(scene.centre(item)[:2] - drop()[:2]) <= 0.008)]
              if refine_low else []),
            dict(kind="hold", name="confirm low placement alignment", required=True, timeout=0.8,
                 until=lambda h: (release_ready is not None and release_ready(h))
                 or np.linalg.norm(scene.centre(item)[:2] - drop()[:2]) <= 0.008),
        ] if align_low else []),
        *([
            dict(kind="steps", name="lower garnish by measured bottom",
                 steps=[sk.to_point(refine_bottom, sk.holder(item)) for _ in range(3)],
                 until=lambda h: verified_bounded_landing(h) or bottom_arrived(h)),
            dict(kind="hold", name="confirm low garnish is still", required=True, timeout=1.0,
                 until=still_before_release),
        ] if bottom_clearance is not None else []),
        dict(kind="steps", name="open then straight up", steps=[release, sk.up(lambda h: h.last_released_side, 0.20)]),
        dict(
            kind="steps",
            name="withdraw above the bowls",
            steps=[sk.to_point(withdraw_high, lambda h: h.last_released_side)],
        ),
    ]
