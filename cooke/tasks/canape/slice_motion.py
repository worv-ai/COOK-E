"""Canape-only slice transport and orientation; shared executor owns recovery."""
from __future__ import annotations

import os
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from cooke.human.human_skills import (
    SkillScene, SkillError, TILT_STEPS,
    rotation_about, grip, holder, to_point, up,
)

LAY_SWING = "toward"

def lay_slice(scene: SkillScene, item: str, target_xy, base_z: Callable[[], float], *, closed_loop=False, precise=False, clearance=0.03, refine_height=False, guarded_descent=False, smooth_turn=False, smooth_descent=False, continuous_descent=False, face_up=False, stable_waist=False, release_ready=None) -> list[dict]:
    """A held-upright slice over ``target_xy``, tipped toward lying flat while it goes down, let go just above."""
    turn = {}

    def measure(h, phase):
        side = h.holding(item)
        actual = h._hand_pose(side)[1]
        carried = actual @ h.attached[item][2]
        normal = carried[:, turn["thin"]]
        target = h.frame.world_rotation(h.wrist_rotation[side])
        h._emit(
            "slice_rotation",
            item=item,
            phase=phase,
            side=side,
            axis_world=turn["axis"].tolist(),
            total_deg=float(np.degrees(turn["angle"])),
            actual_wrist=actual.tolist(),
            target_wrist=target.tolist(),
            item_normal=normal.tolist(),
            required_face_up=face_up,
            local_top_z=float(carried[2, 2]),
            plane_tilt_deg=float(np.degrees(np.arccos(np.clip(abs(normal[2]), 0.0, 1.0)))),
            wrist_error_deg=float(np.degrees(Rotation.from_matrix(target @ actual.T).magnitude())),
            pinch=h.measured_pinch(side).tolist(),
        )

    def hang(h):
        return float(h.measured_pinch(h.holding(item))[2] - scene.box(item)[0][2])

    def sweep(h):
        from cooke.kitchen.props import geom_points

        points = geom_points(scene.model, scene.data, scene.geoms(item))
        pinch = h.measured_pinch(h.holding(item))
        return float(np.linalg.norm(points - pinch, axis=1).max())

    def over(h):
        return np.array([target_xy()[0], target_xy()[1], base_z() + sweep(h) + 0.04])

    def low(h):
        return np.array([target_xy()[0], target_xy()[1], base_z() + 0.03 + sweep(h)])

    def centred(h):
        if guarded_descent and "descent_guard" not in turn:
            from cooke.tasks.canape.held_slice_path import HeldSlicePath

            turn["descent_guard"] = HeldSlicePath(h, scene, item, base_z)
            h.slice_descent_guard = turn["descent_guard"]
            h.wrist_rotation[h.holding(item)] = h.frame.rotation(h._hand_pose(h.holding(item))[1])
        if precise:
            h.precise_motion = True
        measure(h, "centre")
        pinch = h.measured_pinch(h.holding(item))
        if closed_loop:
            pinch = h.frame.world_point(h.body.pinch(h.holding(item)))
        c = scene.centre(item)
        t = target_xy()
        z = base_z() + hang(h) + clearance
        if clearance < 0.03:
            z = pinch[2] + base_z() + clearance - scene.box(item)[0][2]
        return np.array([pinch[0] + t[0] - c[0], pinch[1] + t[1] - c[1], z])

    def still_before_release(h):
        if release_ready is not None and release_ready(h):
            return True
        now, centre = float(scene.data.time), scene.centre(item).copy()
        samples = turn.setdefault("release_samples", [])
        samples.append((now, centre))
        while len(samples) > 1 and now - samples[1][0] >= 0.15:
            samples.pop(0)
        gap = scene.box(item)[0][2] - base_z()
        return (now - samples[0][0] >= 0.15 and -0.001 <= gap <= 0.012
                and max(np.linalg.norm(p - centre) for _, p in samples) <= 0.001)

    def refine_z(h):
        side = h.holding(item)
        if "low_command" not in turn:
            point = h.frame.world_point(h.body.engaged[side]).copy()
            turn["low_command"], turn["low_anchor"] = point, point.copy()
        point = (h.frame.world_point(h.body.engaged[side]).copy()
                 if guarded_descent else turn["low_command"].copy())
        bottom, surface = float(scene.box(item)[0][2]), float(base_z())
        if bottom < surface - 0.001:
            raise SkillError("slice is already below the native support surface")
        step = 0.03 if smooth_descent else 0.002 if guarded_descent else 0.005
        point[2] += np.clip(surface + clearance - bottom, -step, step)
        point[2] = np.clip(point[2], turn["low_anchor"][2] - 0.03, turn["low_anchor"][2] + 0.03)
        turn["low_command"] = point
        h._emit("slice_height_refinement", item=item, bottom=bottom, surface=surface, command=point.tolist())
        return point

    def tip(h, k):
        from cooke.human import natural_human as nh
        from cooke.human.adaptive_placement import plane_turn
        from cooke.kitchen.props import geom_points

        side = h.holding(item)
        if not turn:
            wrist = h._hand_pose(side)[1].copy()
            carried = wrist @ h.attached[item][2]
            body = scene.body(item)
            points = geom_points(scene.model, scene.data, scene.geoms(item))
            local = (points - scene.data.xpos[body]) @ scene.data.xmat[body].reshape(3, 3)
            size = np.ptp(local, axis=0)
            T = h.body.T
            shoulder = h.frame.world_point(T[:3, 3] + T[:3, 1] * (nh.SHOULDER_X if side == "l" else -nh.SHOULDER_X))
            away = LAY_SWING == "away" or (LAY_SWING == "by_hand" and side == "l")
            axis, angle = plane_turn(carried, size, scene.centre(item) - shoulder, away=away,
                                     upward=face_up)
            turn.update(
                wrist=wrist,
                axis=axis,
                angle=angle,
                thin=int(np.argmin(size)),
                start=h.frame.world_point(h.body.pinch(side)),
            )
        target = rotation_about(turn["axis"], turn["angle"] * k / TILT_STEPS) @ turn["wrist"]
        h.wrist_rotation[side] = h.frame.rotation(target)
        measure(h, f"tip {k}/{TILT_STEPS}")
        point = turn["start"] + (low(h) - turn["start"]) * k / TILT_STEPS
        p = h.frame.point(point)
        return {side: dict(x=float(p[0]), y=float(p[1]), z=float(p[2]))}

    def release(h):
        measure(h, "release")
        if face_up and scene.data.xmat[scene.body(item)].reshape(3, 3)[2, 2] < .8:
            raise SkillError("cracker's cream face is not upward at release")
        if guarded_descent:
            h.slice_descent_guard = None
        if closed_loop:
            def check():
                error = float(np.linalg.norm(scene.centre(item)[:2] - target_xy()))
                return None if error <= 0.018 else f"slice release centre is {error * 1000:.1f} mm away"

            h.release_checks[item] = check
            reason = check()
            if reason:
                raise SkillError(reason)
        return grip(holder(item), 1.0)(h)

    def continuous_tip(h):
        goal = tip(h, TILT_STEPS)
        side = h.holding(item)
        h.carried_turn[side] = dict(
            start=h.frame.rotation(turn["wrist"]),
            target=h.wrist_rotation[side].copy(),
        )
        h._emit("slice_continuous_turn", item=item, total_deg=float(np.degrees(turn["angle"])))
        return goal

    def continuous_place(h):
        from cooke.tasks.canape.continuous_slice import ContinuousSlice, NativeSliceGeometry
        from cooke.tasks.canape.held_slice_path import HeldSlicePath
        from cooke.kitchen.props import geom_points

        goal = continuous_tip(h)
        side = h.holding(item)
        h.precise_motion = True
        warm_path = os.environ.get("CANAPE_SLICE_WARM_PATH") == "1"
        h.carried_turn[side]["end_progress"] = .70
        h.carried_turn[side]["lock_achieved_at_end"] = not warm_path
        h.hold_stance = True
        points = geom_points(scene.model, scene.data, scene.geoms(item))
        points = np.array([h.frame.point(p) for p in points])
        target = h.frame.point(np.r_[target_xy(), base_z() + max(clearance, .006)])
        h.slice_descent_guard = HeldSlicePath(h, scene, item, base_z)
        h.carried_path = ContinuousSlice(
            points, h.frame.point(h.measured_pinch(side)),
            h.frame.rotation(h._hand_pose(side)[1]), target,
            geometry=NativeSliceGeometry(h, h.slice_descent_guard),
            descent_start=.35, duration_s=4.0,
            warm_start_only=warm_path, hand_keep_out=not warm_path,
            guarded_joint_steps=os.environ.get("CANAPE_SLICE_GUARDED_JOINT_STEPS") == "1",
            waist_half_width_rad=.05 if stable_waist else None,
        )
        h._emit("slice_continuous_descent", item=item, target=target.tolist(),
                warm_start_only=warm_path, hand_ik_proxies_disabled=warm_path,
                planned_orientation_latch=not warm_path,
                guarded_joint_steps=h.carried_path.guarded_joint_steps,
                waist_fit_intervals_rad=h.carried_path.waist_fit_limits,
                physics_joint_ranges_changed=False)
        return goal

    return [
        dict(kind="steps", name="over the plate", steps=[to_point(over, holder(item))]),
        dict(
            kind="steps", name="tip the slice down",
            steps=[continuous_place] if continuous_descent else [continuous_tip] if smooth_turn else [lambda h, k=k: tip(h, k) for k in range(1, TILT_STEPS + 1)]
        ),
        *([] if continuous_descent else [dict(kind="steps", name="centre it over the spot",
             steps=[to_point(centred, holder(item)) for _ in range(2 if closed_loop and not smooth_descent else 1)])]),
        *([dict(kind="steps", name="lower slice by measured height",
                steps=[to_point(refine_z, holder(item)) for _ in range(3 if smooth_descent else 20 if guarded_descent else 6)],
                until=lambda h: abs(scene.box(item)[0][2] - base_z() - clearance) <= 0.004)]
          if refine_height and not continuous_descent else []),
        *([dict(kind="hold", name="confirm slice centring", required=True, timeout=0.8,
                until=lambda h: np.linalg.norm(scene.centre(item)[:2] - target_xy()) <= 0.018)]
          if closed_loop else []),
        *([dict(kind="hold", name="confirm low slice is still", required=True, timeout=1.0,
                until=still_before_release)] if clearance < 0.03 else []),
        dict(kind="steps", name="let go", steps=[release, up(lambda h: h.last_released_side, 0.10)]),
    ]
