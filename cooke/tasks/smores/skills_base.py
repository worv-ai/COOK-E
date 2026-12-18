"""Authored human s'mores motions; completion belongs to SmoresRuntime.

All targets are live world measurements. Assistance captures measured relative
poses only after proximity/contact admission. No food pose is set to a goal.
"""

from copy import deepcopy

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cooke.human.human_skills import SkillError, grip, holder, pick_steps, to_point, up
from .motion_geometry import assembly_stations, skewer_staging_entry, staging_support_names

PREFIX = "prop_"


def clamp_face_frame(rod_rotation, food_rotation, flat_face):
    """Choose the nearest equivalent food face from the measured welded frame."""
    rod_rotation = np.asarray(rod_rotation).copy()
    roll = 0.
    if flat_face:
        axis, face = rod_rotation[:, 0], np.asarray(food_rotation)[:, 1]
        upward = np.array([0., 0., 1.]) - axis * axis[2]
        angle = np.arctan2(np.dot(axis, np.cross(face, upward)), np.dot(face, upward))
        roll = float((angle + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        rod_rotation = Rotation.from_rotvec(axis * roll).as_matrix() @ rod_rotation
    return rod_rotation, roll


def clamp_pull_route(axis, actor_base, food_position, grip_offset, stroke, *, own_side=False):
    """Signed shaft route toward the measured actor; +axis remains the baseline."""
    axis = np.asarray(axis, dtype=float)
    projection = float(np.dot(axis, np.asarray(actor_base) - np.asarray(food_position)))
    sign = -1. if own_side and projection < 0. else 1.
    grip = sign * abs(grip_offset) if own_side else grip_offset
    return dict(sign=sign, axis=sign * axis, grip_offset=grip,
                regrip_offset=grip - sign * stroke, actor_projection_m=projection)


def clamp_withdrawal_targets(origin, axis, food_low, food_high, rod_length, stroke):
    """Move the trailing finite shaft end past the measured food in either direction."""
    origin, axis = np.asarray(origin), np.asarray(axis)
    food_end = float(np.dot(np.where(axis >= 0, food_high, food_low) - origin, axis))
    distance = rod_length / 2 + food_end + .025
    return dict(origin=origin.copy(), axis=axis.copy(), distance=distance,
                first_position=origin + axis * min(stroke, distance), position=origin + axis * distance)


def staging_parking_target(slot, rod_position, food_high, neighbor_low, front_edge, *, own_slot=False):
    goal = np.asarray(slot).copy()
    if not own_slot:
        food_offset = np.asarray(food_high)[1] - np.asarray(rod_position)[1]
        goal[1] = min(goal[1] - .010, neighbor_low - .0035 - food_offset)
    if goal[1] < front_edge + .001:
        raise SkillError("loaded staging pose lacks supported front-edge clearance")
    return goal


def minimum_axis_alignment(rotation, axis):
    """Transport measured axial roll by the minimum world-space shaft turn."""
    rotation, axis = np.asarray(rotation), np.asarray(axis, dtype=float)
    turn = Rotation.align_vectors([axis], [rotation[:, 0]])[0].as_matrix()
    return turn @ rotation


def attachment_wrist_position(target, object_rotation, relative_position, relative_rotation):
    """Invert the measured wrist-local attachment for a desired world object pose."""
    wrist_rotation = np.asarray(object_rotation) @ np.asarray(relative_rotation).T
    return np.asarray(target) - wrist_rotation @ np.asarray(relative_position)


def measured_rail_feedback(position, rotation, target, direction, previous_rotation=None,
                           translation_bias=None, cumulative_turn_deg=0.):
    """Bounded measured pose feedback; commands motion, never writes an object pose."""
    error = np.asarray(target) - np.asarray(position)
    bias = np.zeros(3) if translation_bias is None else np.asarray(translation_bias).copy()
    aligned = minimum_axis_alignment(rotation, direction)
    turn = aligned @ np.asarray(rotation).T
    turn_deg = float(np.degrees(Rotation.from_matrix(turn).magnitude()))
    total = cumulative_turn_deg + turn_deg
    if previous_rotation is None:
        command_rotation = aligned
    else:
        bias += error
        command_rotation = turn @ previous_rotation
    if (np.linalg.norm(error) > .025 or np.linalg.norm(bias) > .030 or turn_deg > 5. or total > 10.
            or not np.all(np.isfinite([*error, *bias, turn_deg, total]))):
        raise SkillError("rail pose feedback exceeds25mm error/30mm bias or5deg turn/10deg cumulative bounds")
    return dict(position=np.asarray(target) + bias, rotation=command_rotation, error=error,
                bias=bias, turn_deg=turn_deg, cumulative_turn_deg=total)


def v_capsule_tangent_height(lower, upper, rod_radius, capsule_radius, cross_y=None, require_finite=True):
    """Horizontal shaft center tangent to a finite V-arm capsule, world Z up."""
    lower, upper = np.asarray(lower), np.asarray(upper)
    rise = float(upper[2] - lower[2])
    run = float(abs(upper[1] - lower[1]))
    length = float(np.hypot(run, rise))
    if (not np.all(np.isfinite([*lower, *upper, rod_radius, capsule_radius]))
            or run <= 0. or rise < 0. or min(rod_radius, capsule_radius) <= 0.):
        raise SkillError("invalid finite V-arm geometry for a horizontal shaft target")
    offset = 0. if cross_y is None else float(cross_y - lower[1])
    above_apex = ((rod_radius + capsule_radius) * length
                  + np.sign(upper[1] - lower[1]) * rise * offset) / run
    foot_along_arm = (offset * (upper[1] - lower[1]) + above_apex * rise) / length
    if require_finite and not 0. <= foot_along_arm <= length:
        raise SkillError("shaft tangency falls beyond the finite V-arm segment")
    return float(lower[2] + above_apex)


def finite_v_drop_admitted(footprint, rack_minimum_gaps, neighbor_gap):
    """Bound admission only; successful released bilateral dwell is still required."""
    max_drop = max(row["vertical_drop_m"] for row in footprint)
    return (all(row["admitted"] for row in footprint) and neighbor_gap - max_drop >= .003
            and all(gap is not None and -.002 <= gap <= .002 for gap in rack_minimum_gaps))


def coupled_horizontal_targets(rod_position, rod_rotation, top_position, top_rotation, measured_delta):
    """One measured XY shift, preserving both actual heights, rotations and relative position."""
    delta = np.asarray(measured_delta, dtype=float).copy()
    delta[2] = 0.
    if not np.all(np.isfinite(delta)) or np.linalg.norm(delta[:2]) > .025:
        raise SkillError("air recenter exceeds25mm measured horizontal alignment")
    return dict(rod_position=np.asarray(rod_position) + delta, top_position=np.asarray(top_position) + delta,
                rod_rotation=np.asarray(rod_rotation).copy(), top_rotation=np.asarray(top_rotation).copy())


def human_endpoint_geometry(center, axis, length, human_position, holding_hand_position):
    """Check the named local−X end against measured human/hand world positions."""
    center, axis, human_position, holding_hand_position = map(
        lambda value: np.asarray(value, dtype=float), (center, axis, human_position, holding_hand_position))
    human_end, opposite_end = center - axis * length / 2, center + axis * length / 2
    human_distances = [float(np.linalg.norm(end - human_position)) for end in (human_end, opposite_end)]
    hand_distances = [float(np.linalg.norm(end - holding_hand_position)) for end in (human_end, opposite_end)]
    return dict(human_endpoint=human_end.tolist(), opposite_endpoint=opposite_end.tolist(),
                human_distances_m=human_distances, holding_hand_distances_m=hand_distances,
                human_endpoint_closer=bool(human_distances[0] < human_distances[1]
                                          and hand_distances[0] < hand_distances[1]))


class SmoresSkills:
    def __init__(self, model, data, config, human, runtime):
        self.model, self.data, self.config = model, data, config["smores"]
        self.human, self.runtime = human, runtime
        self.g = self.config["geometry"]
        for item in human.items:
            site = item + ("_grasp_human" if item.startswith("skewer_") else
                           "_mount" if item.startswith("marshmallow_") else "_grasp")
            human.grab_points[item] = lambda site=site: self.site(site)

    def site(self, name):
        return self.data.site_xpos[self.model.site(name if name.startswith(PREFIX) else PREFIX + name).id].copy()

    def assembly_station(self, binding):
        stations = assembly_stations(self.config)
        station_id = binding.get("assembly_station", stations[0]["id"] if not self.config.get("assembly_stations") else None)
        station = next((station for station in stations if station["id"] == station_id), None)
        if station is None:
            raise SkillError("assembly motion requires a claimed shared station")
        return station

    def position(self, item):
        return self.data.xpos[self.model.body(PREFIX + item).id].copy()

    def rotation(self, item):
        return self.data.xmat[self.model.body(PREFIX + item).id].reshape(3, 3).copy()

    def rail_tangent_target(self, skewer, slot):
        """Place target from real notch capsules; nominal measurement sites stay fixed."""
        target = self.site("heat_slot_" + slot + "_center")
        radius = float(self.model.geom_size[self.model.geom(PREFIX + skewer + "_shaft").id, 0])
        heights = []
        for side in ("human", "robot"):
            for sign in (-1, 1):
                geom = self.model.geom(PREFIX + f"rack_{side}_notch_{int(slot)}_{sign}").id
                center = self.data.geom_xpos[geom]
                axis = self.data.geom_xmat[geom].reshape(3, 3)[:, 2]
                capsule_radius, half_length = self.model.geom_size[geom, :2]
                endpoints = sorted((center - axis * half_length, center + axis * half_length), key=lambda p: p[2])
                heights.append(v_capsule_tangent_height(*endpoints, radius, float(capsule_radius)))
        target[2] = max(heights)
        return target

    def rail_short_drop_geometry(self, skewer, slot):
        """Measure finite V-mouth admission; native post-release support is separate."""
        m, d = self.model, self.data
        shaft = m.geom(PREFIX + skewer + "_shaft").id
        center, axis = d.geom_xpos[shaft], d.geom_xmat[shaft].reshape(3, 3)[:, 2]
        radius, half = m.geom_size[shaft, :2]
        rows = []
        if abs(axis[0]) < .98:
            raise SkillError("short-drop shaft must span both world-X rack planes")
        for side in ("human", "robot"):
            arms = []
            for sign in (-1, 1):
                geom = m.geom(PREFIX + f"rack_{side}_notch_{int(slot)}_{sign}").id
                point, direction = d.geom_xpos[geom], d.geom_xmat[geom].reshape(3, 3)[:, 2]
                cap_radius, cap_half = m.geom_size[geom, :2]
                lower, upper = sorted((point - direction * cap_half, point + direction * cap_half), key=lambda p: p[2])
                arms.append((lower, upper, float(cap_radius)))
            plane = float(np.mean([arm[0][0] for arm in arms]))
            parameter = float((plane - center[0]) / axis[0])
            crossing = center + parameter * axis
            rim_radius = max(arm[2] for arm in arms)
            mouth = sorted(float(arm[1][1]) for arm in arms)
            lateral_margin = min(crossing[1] - mouth[0], mouth[1] - crossing[1]) - radius - rim_radius
            end_margin = half - abs(parameter) - radius - rim_radius
            height = max(v_capsule_tangent_height(low, high, float(radius), cap_radius, float(crossing[1]),
                                                  require_finite=False)
                         for low, high, cap_radius in arms)
            feet = []
            for low, high, _ in arms:
                delta = high - low
                length = float(np.linalg.norm(delta))
                foot = float(((crossing[1] - low[1]) * delta[1] + (height - low[2]) * delta[2]) / length)
                feet.append(dict(foot_along_arm_m=foot, arm_length_m=length, finite=bool(0. <= foot <= length)))
            drop = max(0., float(crossing[2] - height))
            rows.append(dict(side=side, crossing_world=crossing.tolist(), shaft_parameter_m=parameter,
                             mouth_y_m=mouth, lateral_margin_m=float(lateral_margin), end_margin_m=float(end_margin),
                             tangent_support_z_m=height, vertical_drop_m=drop, finite_tangent_feet=feet,
                             admitted=bool(lateral_margin >= .001 and end_margin >= .001 and drop <= .003
                                           and all(foot["finite"] for foot in feet))))
        return rows

    def loaded_neighbor_clearance(self, skewer, food):
        """Query canonical physical geoms even when the human contact policy masks them."""
        m, d = self.model, self.data
        payload, neighbors = [], []
        for geom in range(m.ngeom):
            name = m.geom(geom).name or ""
            body = (m.body(int(m.geom_bodyid[geom])).name or "").removeprefix(PREFIX)
            canonical = (body.startswith("skewer_") and name.endswith("_shaft")
                         or body.startswith("marshmallow_") and "_wall_" in name
                         or body.startswith(("cookie_bottom_", "cookie_top_", "chocolate_")) and name.endswith("_geom"))
            if canonical:
                (payload if body in (skewer, food) else neighbors).append(geom)
        if not payload or not neighbors:
            raise SkillError("short-drop clearance requires actual loaded and neighbor collision geometry")
        gap, a, b = min((float(mujoco.mj_geomDistance(m, d, a, b, .1, None)), a, b)
                        for a in payload for b in neighbors)
        return dict(minimum_gap_m=gap, payload_geom=m.geom(a).name, neighbor_geom=m.geom(b).name,
                    query_count=len(payload) * len(neighbors), distance_cutoff_m=.1)

    def admit_clamp_hover(self, h, skewer, food, chocolate, top, anchor, allow_owned_top=False):
        """Admit the achieved mounted-food hover before acquiring the upper cookie."""
        m, d = self.model, self.data
        eq = m.equality(PREFIX + skewer + "_marshmallow_weld").id
        rod_id, food_id = m.body(PREFIX + skewer).id, m.body(PREFIX + food).id
        mounted = bool(d.eq_active[eq] and {int(m.eq_obj1id[eq]), int(m.eq_obj2id[eq])} == {rod_id, food_id})
        owned = h.attached.get(skewer, (None,))[0] == "r" and h.body.held["r"] == skewer and food not in h.attached
        food_low, _ = self.food_bounds(food)
        _, chocolate_high = self.box_bounds(chocolate)
        clearance = float(food_low[2] - chocolate_high[2])
        payload = [m.geom(PREFIX + skewer + "_shaft").id] + [
            g for g in range(m.ngeom) if (m.geom(g).name or "").startswith(PREFIX + food + "_wall_")]
        left_top_owned = h.attached.get(top, (None,))[0] == "l" and h.body.held.get("l") == top
        obstacle_names = [station["board"] for station in assembly_stations(self.config)] + [chocolate]
        if not (allow_owned_top and left_top_owned):
            obstacle_names.append(top)
        obstacles = [m.geom(PREFIX + name + "_geom").id for name in obstacle_names]
        pairs = [dict(loaded_geom=m.geom(a).name, obstacle_geom=m.geom(b).name,
                      signed_gap_m=float(mujoco.mj_geomDistance(m, d, a, b, .1, None)))
                 for a in payload for b in obstacles]
        h._emit("smores_clamp_achieved_clearance", gap_m=clearance, mounted=mounted, right_owned=owned,
                intentional_top_contact_exempt=bool(allow_owned_top and left_top_owned),
                arrival_tolerance_m=getattr(h, "placement_tolerance_m", None),
                rod_position=self.position(skewer).tolist(), rod_rotation=self.rotation(skewer).tolist(),
                food_rotation=self.rotation(food).tolist(), unintended_geometry_pairs=pairs)
        if (not mounted or not owned or not np.all(np.isfinite([clearance, *[p["signed_gap_m"] for p in pairs]]))
                or clearance < .03 or any(p["signed_gap_m"] < -.002 for p in pairs)):
            raise SkillError("top acquisition requires mounted right-owned food hover30mm clear without deep unintended penetration")
        anchor.update(position=self.position(skewer), rotation=self.rotation(skewer))
        h.stance_goal = None

    def food_bounds(self, item):
        """World AABB of the actual active box-wall food colliders."""
        geoms = [g for g in range(self.model.ngeom)
                 if (self.model.geom(g).name or "").startswith(PREFIX + item + "_wall_")
                 and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])]
        if not geoms:
            raise SkillError("food has no active collision walls: " + item)
        extents = np.array([np.abs(self.data.geom_xmat[g].reshape(3, 3)) @ self.model.geom_size[g] for g in geoms])
        centers = self.data.geom_xpos[geoms]
        return np.min(centers - extents, axis=0), np.max(centers + extents, axis=0)

    def box_bounds(self, item):
        geom = self.model.geom(PREFIX + item + "_geom").id
        extent = np.abs(self.data.geom_xmat[geom].reshape(3, 3)) @ self.model.geom_size[geom]
        return self.data.geom_xpos[geom] - extent, self.data.geom_xpos[geom] + extent

    def stabilize_steps(self, phases, item, anchor):
        """Preserve an achieved held-object pose while the other hand acts."""
        for phase in phases:
            if phase["kind"] != "steps":
                continue
            wrapped = []
            for step in phase["steps"]:
                def move(h, step=step):
                    moving = step(h)
                    if moving is None:
                        return None
                    hold = self.object_to(item, lambda _: anchor["position"], object_rotation=anchor["rotation"])
                    return {**hold(h), **moving}
                wrapped.append(move)
            phase["steps"] = wrapped
        return phases

    def call(self, fn):
        return dict(kind="call", fn=fn)

    def steps(self, name, steps, item=None, **kw):
        return dict(kind="steps", name=name, steps=steps, **({"item": item} if item else {}), **kw)

    def pause(self, seconds=.4):
        return dict(kind="hold", name="settle under native physics", until=lambda h: False, timeout=seconds)

    def pick(self, item, side=None):
        phases = [self.call(lambda h: setattr(h, "allowed", [item]))]
        if side:
            phases.append(self.call(lambda h: setattr(h, "force_side", side)))
        phases += pick_steps(item, self.human.grab_points[item], "grasp " + item)
        phases.append(self.call(lambda h: setattr(h, "force_side", None)))
        return phases

    def safe_pick(self, item, side, *, before_capture=None):
        """Raise the empty hand before crossing raised staging geometry."""
        def clearance(h):
            if h.body.held[side] is not None or any(v[0] == side for v in h.attached.values()):
                raise SkillError("overhead pickup approach requires an empty hand")
            point = h.measured_pinch(side).copy()
            point[2] = max(point[2], self.position(item)[2] + .20)
            return point
        phases = self.pick(item, side)
        if before_capture is not None:
            index = next(i for i, phase in enumerate(phases) if phase.get("kind") == "steps")
            phase = dict(phases[index])
            phase.pop("retry_pick", None)
            phases[index:index + 1] = [dict(phase, steps=phase["steps"][:1]),
                self.call(before_capture), dict(phase, steps=phase["steps"][1:])]
        return [self.steps("raise empty hand clear of staging", [
            to_point(clearance, lambda h: side, gripper=1.0),
            to_point(lambda h: h.grab_points[item]() + [0, 0, .20], lambda h: side)])] + phases

    def return_bare_skewer(self, item, slot):
        """Return the reusable rod level and observe both real supports."""
        state = dict(since=None)
        rails = self.staging_rails(item)
        shaft = self.model.geom(PREFIX + item + "_shaft").id
        def setup(h):
            if h.body.held["l"] is None and not any(v[0] == "l" for v in h.attached.values()):
                h.body.engaged["l"] = None
            rotation = self.rotation(item)
            turn = Rotation.align_vectors([[1., 0., 0.]], [rotation[:, 0]])[0].as_matrix()
            state.update(rotation=turn @ rotation, hand=h.holding(item))
            h.placement_tolerance_m = .005
        def geometry():
            radius, half = self.model.geom_size[shaft, :2]
            center, axis = self.data.geom_xpos[shaft], self.data.geom_xmat[shaft].reshape(3, 3)[:, 2]
            rows = []
            for rail in rails:
                frame = self.data.geom_xmat[rail].reshape(3, 3)
                local, direction = frame.T @ (center-self.data.geom_xpos[rail]), frame.T @ axis
                size = self.model.geom_size[rail]
                if abs(direction[0]) < .98:
                    raise SkillError("bare return shaft must span both rails")
                parameters = (np.array([-size[0], size[0]])-local[0])/direction[0]
                points = local[None, :] + parameters[:, None]*direction[None, :]
                rows.append(dict(rail=self.model.geom(rail).name,
                    gap_m=float(mujoco.mj_geomDistance(self.model, self.data, shaft, rail, .1, None)),
                    edge_margin_m=float(np.min(size[1]-np.abs(points[:, 1])-radius)),
                    span_margin_m=float(half-np.max(np.abs(parameters))-radius)))
            return rows
        def admit(h):
            rows = geometry()
            h._emit("smores_bare_return_release", rail_geometry=rows, position=self.position(item).tolist())
            if len(rows) != 2 or any(not -.002 <= r["gap_m"] <= .008 or
                    min(r["edge_margin_m"], r["span_margin_m"]) < .001 for r in rows):
                raise SkillError("bare rod release requires short drop over both finite supports")
            h.placement_tolerance_m = None
            h.retract = False
        def stable(h):
            supports = {other for c in self.data.contact if -.002 <= c.dist <= .001
                        for own, other in ((c.geom1, c.geom2), (c.geom2, c.geom1))
                        if own == shaft and other in rails}
            if item in h.attached or len(supports) != 2:
                state["since"] = None
                return False
            if state["since"] is None:
                state["since"] = float(self.data.time)
            return float(self.data.time)-state["since"] >= .8
        return ([self.call(setup)] + self.transfer(item, lambda h: self.site(slot), already_held=True,
                release=False, object_rotation=lambda: state["rotation"]) + [self.call(admit),
                self.steps("release level reusable skewer", [grip(holder(item), 1.)], item=item),
                self.steps("withdraw hand from reusable skewer", [up(lambda h: state["hand"], .10)]),
                dict(kind="hold", name="observe reusable rod on both supports", until=stable,
                     timeout=2., required=True, timeout_error="bare rod did not settle on both staging supports")])

    def object_to(self, item, target, *, object_rotation=None):
        """Translate actual held body origin to target, preserving measured grasp."""
        def move(h):
            side = h.holding(item)
            _, relative_position, relative_rotation = h.attached[item]
            desired_rotation = (np.eye(3) if object_rotation is None else
                                object_rotation() if callable(object_rotation) else object_rotation)
            wrist_rotation = desired_rotation @ relative_rotation.T
            h.wrist_rotation[side] = h.frame.rotation(wrist_rotation)
            h.precise_motion = True
            offset = (h.body.grasp_offset(side) if h.body.grasp_offset else
                      h.body.ik.hands[side].at(h.body.closure[side])[0])
            wrist_position = np.asarray(target(h)) - wrist_rotation @ relative_position
            point = h.frame.point(wrist_position + wrist_rotation @ offset)
            return {side: dict(x=float(point[0]), y=float(point[1]), z=float(point[2]))}
        return move

    def staging_rails(self, skewer):
        names = staging_support_names(self.config, skewer)
        if names is not None:
            return [self.model.geom(PREFIX + name).id for name in names]
        return [g for g in range(self.model.ngeom)
                if (self.model.geom(g).name or "").startswith(PREFIX + "staging_rail_geom_")]

    def placement_gap(self, item, support):
        payload = self.human.group.get(item, [item])[0]
        lower = self.model.geom(PREFIX + payload + "_geom").id
        upper = self.model.geom(PREFIX + support + "_geom").id
        bottom_z = float(self.data.geom_xpos[lower, 2] -
                         np.abs(self.data.geom_xmat[lower].reshape(3, 3)[2]) @ self.model.geom_size[lower])
        support_z = float(self.data.geom_xpos[upper, 2] +
                          np.abs(self.data.geom_xmat[upper].reshape(3, 3)[2]) @ self.model.geom_size[upper])
        return bottom_z, support_z

    def admit_release(self, h, item, support):
        bottom, top = self.placement_gap(item, support)
        gap = bottom - top
        h._emit("smores_release_clearance", item=item, support=support, bottom_world_z_m=bottom,
                support_top_world_z_m=top, actual_gap_m=gap, position=self.position(item).tolist())
        if not .003 <= gap <= .040:
            raise SkillError(f"{item} release gap to {support} is {gap:.6f}m; require 3–40mm before native drop")

    def transfer(self, item, target, *, side=None, release=True, already_held=False, support=None,
                 object_rotation=None):
        if support is not None:
            nominal = target
            target = lambda h: np.asarray(nominal(h)) + [0, 0, .015]
        phases = [] if already_held or item in self.human.attached else self.pick(item, side)
        phases += [self.steps("lift and carry " + item, [up(holder(item), .10),
                   self.object_to(item, lambda h: np.asarray(target(h)) + [0, 0, .10], object_rotation=object_rotation),
                   self.object_to(item, target, object_rotation=object_rotation)], item=item)]
        if release:
            if support is not None:
                phases.append(self.call(lambda h: self.admit_release(h, item, support)))
            phases += [self.steps("release " + item, [grip(holder(item), 1.0)], item=item), self.pause()]
        return phases

    def weld(self, marshmallow, skewer):
        m, d = self.model, self.data
        gap = float(np.linalg.norm(self.site(marshmallow + "_mount") - self.site(skewer + "_marshmallow_mount")))
        alignment = abs(float(np.dot(self.rotation(marshmallow)[:, 0], self.rotation(skewer)[:, 0])))
        self.human._emit("smores_thread_geometry", item=marshmallow, skewer=skewer, gap_m=gap,
                         axis_dot=alignment, marshmallow_position=self.position(marshmallow).tolist(),
                         skewer_position=self.position(skewer).tolist(),
                         marshmallow_rotation=self.rotation(marshmallow).tolist(),
                         skewer_rotation=self.rotation(skewer).tolist())
        if gap > .008 or alignment < .98:
            raise SkillError(f"threading not observed: gap={gap:.4f} axis={alignment:.4f}")
        eq = m.equality(PREFIX + skewer + "_marshmallow_weld").id
        b1, b2 = m.body(PREFIX + skewer).id, m.body(PREFIX + marshmallow).id
        if d.eq_active[eq]:
            raise SkillError("skewer already has an active mount")
        relative = self.rotation(skewer).T @ self.rotation(marshmallow)
        quaternion = Rotation.from_matrix(relative).as_quat()
        m.eq_obj1id[eq], m.eq_obj2id[eq] = b1, b2
        m.eq_data[eq, 3:6] = self.rotation(skewer).T @ (self.position(marshmallow) - self.position(skewer))
        m.eq_data[eq, 6:10] = quaternion[[3, 0, 1, 2]]
        d.eq_active[eq] = True
        self.human._emit("smores_thread_capture", item=marshmallow, skewer=skewer, gap_m=gap,
                         equality=eq, body1=b1, body2=b2, relative_pose=m.eq_data[eq].tolist())

    def strip_release(self, marshmallow, skewer, base):
        """Require the real cookie–food contacts before releasing the piercing proxy."""
        body = self.model.body(PREFIX + marshmallow).id
        neighbors = set()
        contact_pairs = []
        for contact in self.data.contact:
            a, b = map(int, self.model.geom_bodyid[[contact.geom1, contact.geom2]])
            if a != body and b != body:
                continue
            other = self.model.body(b if a == body else a).name
            contact_pairs.append(dict(other_body=other, distance_m=float(contact.dist),
                                      geom1=self.model.geom(contact.geom1).name,
                                      geom2=self.model.geom(contact.geom2).name))
            if contact.dist <= .001:
                neighbors.add(other)
        low, high = self.food_bounds(marshmallow)
        self.human._emit("smores_clamp_contact_witness", item=marshmallow, skewer=skewer,
                         contact_bodies=sorted(neighbors), contact_pairs=contact_pairs,
                         maximum_admitted_distance_m=.001, food_bounds=[low.tolist(), high.tolist()],
                         chocolate_bounds=[x.tolist() for x in self.box_bounds("chocolate_" + base)],
                         top_cookie_bounds=[x.tolist() for x in self.box_bounds("cookie_top_" + base)])
        if PREFIX + "cookie_top_" + base not in neighbors or PREFIX + "chocolate_" + base not in neighbors:
            raise SkillError("strip requires actual top-cookie and chocolate contact with marshmallow")
        eq = self.model.equality(PREFIX + skewer + "_marshmallow_weld").id
        self.data.eq_active[eq] = False
        self.human._emit("smores_strip_release", item=marshmallow, skewer=skewer, base=base,
                         measured_contact_bodies=sorted(neighbors))

    def press(self, h):
        heater = self.config["heater"]
        point = self.site(heater["power_button_site"])
        side = min("lr", key=lambda s: np.linalg.norm(h.measured_pinch(s) - point))
        gap = float(np.linalg.norm(h.measured_pinch(side) - point))
        if gap > .035:
            raise SkillError(f"button press not reached: {gap:.4f}m")
        joint = self.model.joint(heater["power_button_joint"])
        self.data.qpos[joint.qposadr[0]] = heater["travel_m"]
        self.data.qvel[joint.dofadr[0]] = 0.0
        h._emit("smores_human_button_assistance", hand=side, gap_m=gap, joint=joint.name)

    def plan(self, task, binding):
        family = binding["family"]
        idx, sid, base = binding.get("item"), binding.get("skewer"), binding.get("base_slot")
        marshmallow, skewer = "marshmallow_" + (idx or ""), "skewer_" + (sid or "")
        station = self.assembly_station(binding) if family in ("PrepareBase", "ClampAndStrip", "ServeCookie") else None
        assembly = lambda: self.site(station["site"])
        if family in ("HeaterOn", "HeaterOff"):
            normal = np.asarray(self.config["heater"]["press_normal"], float)
            point = lambda: self.site(self.config["heater"]["power_button_site"])
            side = lambda h: "r"
            return [self.steps("press heater button", [to_point(lambda h: point() - .04 * normal, side),
                    to_point(lambda h: point() + .003 * normal, side)],
                    contact_targets=dict(geoms=[self.config["heater"]["power_button_geom"]], hands=["r"])),
                    self.call(self.press), self.pause(.1),
                    self.steps("withdraw from button", [to_point(lambda h: point() - .05 * normal, side)])]
        if family == "PrepareBase":
            cookie_z = self.g["cookie_size_m"][2]
            chocolate_z = self.g["chocolate_size_m"][2]
            return (self.transfer("cookie_bottom_" + base, lambda h: assembly() + [0, 0, cookie_z / 2 + .002],
                                  support=station["board"]) +
                    self.transfer("chocolate_" + base,
                                  lambda h: self.position("cookie_bottom_" + base) +
                                  [0, 0, cookie_z / 2 + chocolate_z / 2 + .002],
                                  support="cookie_bottom_" + base) +
                    self.transfer("cookie_top_" + base,
                                  lambda h: self.site(station["top_staging_site"]), support=station["board"]))
        if family == "MountMarshmallow":
            original_grab = self.human.grab_points[skewer]
            self.human.grab_points[skewer] = lambda: self.position(skewer) - self.rotation(skewer)[:, 0] * .12
            anchor = {}
            mount_rotation = np.eye(3)
            marsh_rotation = np.eye(3)
            def record_human_grasp(h, held=False):
                nonlocal mount_rotation
                rotation = self.rotation(skewer)
                geometry = human_endpoint_geometry(self.position(skewer), rotation[:, 0],
                    self.g["skewer_length_m"], self.data.body("base").xpos, h.measured_pinch("l"))
                h._emit("smores_human_side_mount_grasp", held=held, hand="l", local_offset_m=-.12,
                        rod_position=self.position(skewer).tolist(), rod_rotation=rotation.tolist(),
                        human_base=self.data.body("base").xpos.tolist(),
                        actual_hand=h.measured_pinch("l").tolist(), **geometry)
                if (geometry["human_distances_m"][0] >= geometry["human_distances_m"][1]
                        or (held and not geometry["human_endpoint_closer"])):
                    raise SkillError("named human endpoint is not closer to the actual human and left hand")
                if held:
                    if h.holding(skewer) != "l" or h.body.held["l"] != skewer:
                        raise SkillError("natural threading requires the actual left rod grasp")
                    mount_rotation = rotation.copy()
                    anchor["position"] = self.position(skewer) + [0, 0, .12]
                    anchor["original_grasp"] = ("l", np.asarray(h.attached[skewer][1]).copy(),
                                                np.asarray(h.attached[skewer][2]).copy())
            def finish_mount(h):
                entry, original = h.attached.get(skewer), anchor["original_grasp"]
                same = (entry is not None and entry[0] == original[0] and h.body.held["l"] == skewer
                        and np.array_equal(entry[1], original[1]) and np.array_equal(entry[2], original[2]))
                h._emit("smores_natural_mount_grasp_retained", hand="l", same_attachment=same,
                        relative_position=original[1].tolist(), relative_rotation=original[2].tolist())
                if not same:
                    raise SkillError("natural Mount must retain its actual left rod attachment")
                h.grab_points[skewer] = original_grab
            def choose_working_pose(h):
                nonlocal mount_rotation, marsh_rotation
                saved_wrist = deepcopy(h.wrist_rotation)
                yaw = -90
                axis_rotation = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
                measured_rotation, measured_food_rotation = self.rotation(skewer), self.rotation(marshmallow)
                rotations = [("antiparallel_food_preserved",
                              axis_rotation @ Rotation.from_euler("x", 90., degrees=True).as_matrix(),
                              Rotation.from_euler("z", 90., degrees=True).as_matrix()),
                             ("minimum_axis_transport", minimum_axis_alignment(measured_rotation, axis_rotation[:, 0]),
                              minimum_axis_alignment(measured_food_rotation, axis_rotation[:, 0]))]
                rotations += [(f"authored_roll_{roll}",
                               axis_rotation @ Rotation.from_euler("x", roll, degrees=True).as_matrix(),
                               axis_rotation.copy()) for roll in (-90, 90)]
                candidates = [(label, rotation, food_rotation, forward, lateral)
                              for label, rotation, food_rotation in rotations
                              for forward, lateral in ((0., -.14), (-.15, .08))]
                for label, rotation, food_rotation, forward_offset, lateral_offset in candidates:
                    center = self.site("heated_region") + [forward_offset, lateral_offset, .08]
                    outside = center + rotation[:, 0] * (self.g["skewer_length_m"] / 2 + .035)
                    def pair(target):
                        left = self.object_to(skewer, lambda _: center, object_rotation=rotation)
                        right = self.object_to(marshmallow, lambda _: target, object_rotation=food_rotation)
                        return lambda hh: {**left(hh), **right(hh)}
                    try:
                        approach = h.preview_reach(pair(outside))
                        inserted = approach and h.preview_reach(pair(center))
                    finally:
                        h.wrist_rotation = deepcopy(saved_wrist)
                    h._emit("smores_working_pose_preview", yaw_deg=yaw, center=center.tolist(),
                            candidate=label, rod_rotation=rotation.tolist(), food_rotation=food_rotation.tolist(),
                            measured_rod_rotation=measured_rotation.tolist(), measured_food_rotation=measured_food_rotation.tolist(),
                            outside_position=outside.tolist(), human_grasp_offset_m=-.12,
                            native_result=h.last_smores_preview,
                            outside_reachable=approach, inserted_reachable=inserted)
                    print("SMORES_WORKING_POSE", yaw, label, approach, inserted,
                          h.last_smores_preview, flush=True)
                    if inserted:
                        mount_rotation = rotation
                        marsh_rotation = food_rotation
                        anchor["position"] = center
                        anchor["relative_rotation"] = rotation.T @ food_rotation
                        anchor["insertion_bias"] = np.zeros(3)
                        anchor['correction_count'] = 0
                        return
                raise SkillError("no authored bimanual threading posture passed native preview")
            def stabilize_observed(h, correct=False):
                nonlocal mount_rotation, marsh_rotation
                anchor["position"] = self.position(skewer)
                mount_rotation = self.rotation(skewer)
                marsh_rotation = mount_rotation @ anchor["relative_rotation"]
                if correct:
                    error = self.position(skewer) - self.position(marshmallow)
                    alignment = abs(float(np.dot(self.rotation(skewer)[:, 0], self.rotation(marshmallow)[:, 0])))
                    anchor['correction_count'] += 1
                    anchor['correction_required'] = (anchor['correction_count'] == 1 or
                        np.linalg.norm(error) > .006 or alignment < .98)
                    if not anchor['correction_required']:
                        h._emit('smores_thread_correction_skipped', gap_m=float(np.linalg.norm(error)), axis_dot=alignment)
                        return
                    if anchor['correction_count'] > 1:
                        h.placement_tolerance_m = .005
                    if np.linalg.norm(error) > .025:
                        raise SkillError("thread correction exceeds bounded 25mm measured error")
                    anchor["insertion_bias"] += error
                    if np.linalg.norm(anchor["insertion_bias"]) > .03:
                        raise SkillError("thread correction exceeds bounded 30mm total command bias")
                    h._emit("smores_thread_correction", measured_error_m=error.tolist(),
                            command_bias_m=anchor["insertion_bias"].tolist(),
                            attempt=anchor['correction_count'], arrival_tolerance_m=h.placement_tolerance_m)
            phases = [self.call(record_human_grasp)] + self.safe_pick(skewer, "l") + [
                self.call(lambda h: record_human_grasp(h, held=True)), self.steps("raise and stabilize skewer", [
                    self.object_to(skewer, lambda h: anchor["position"], object_rotation=lambda: mount_rotation)], item=skewer),
                self.call(lambda h: anchor.update(position=self.site("heated_region") + [-.05, -.14, .08])),
                self.steps("bring stable skewer toward supply", [self.object_to(skewer, lambda h: anchor["position"],
                    object_rotation=lambda: mount_rotation)], item=skewer)]
            axis = lambda: self.rotation(skewer)[:, 0]
            tip = lambda: anchor["position"] + mount_rotation[:, 0] * (self.g["skewer_length_m"] / 2 + .035)
            insertion = (self.pick(marshmallow, "r") +
                         [self.steps("lift marshmallow", [up(holder(marshmallow), .10)], item=marshmallow),
                          self.call(choose_working_pose),
                          self.steps("align marshmallow outside held skewer", [
                            self.object_to(marshmallow, lambda h: tip(), object_rotation=lambda: marsh_rotation)],
                            item=marshmallow)] +
                         [self.call(stabilize_observed),
                          self.steps("thread marshmallow along skewer", [self.object_to(marshmallow,
                        lambda h: self.position(skewer), object_rotation=lambda: marsh_rotation)], item=marshmallow),
                         ] + [phase for _ in range(3) for phase in [
                          self.call(lambda h: stabilize_observed(h, correct=True)),
                          self.steps("correct measured threading residual", [lambda h:
                            self.object_to(marshmallow, lambda _: self.position(skewer) + anchor["insertion_bias"],
                                object_rotation=lambda: marsh_rotation)(h)
                            if anchor['correction_required'] else None], item=marshmallow)]] + [
                          self.call(lambda h: setattr(h, 'placement_tolerance_m', None)),
                          self.call(lambda h: self.weld(marshmallow, skewer)),
                          self.steps("release threaded marshmallow", [grip(holder(marshmallow), 1.0)], item=marshmallow)])

            def stabilized(step):
                def move(h):
                    moving = step(h)
                    hold = self.object_to(skewer, lambda h: anchor["position"], object_rotation=mount_rotation)
                    return None if moving is None else {**hold(h), **moving}
                return move

            for phase in insertion:
                if phase["kind"] == "steps":
                    phase["steps"] = [stabilized(step) for step in phase["steps"]]
            return phases + insertion + [self.pause(.15), self.call(finish_mount)]
        if family == "PlaceSkewerOnRails":
            target = lambda h: self.rail_tangent_target(skewer, binding["heat_slot"])
            release_state = {"since": None}
            correction = dict(attempt=0, rotation=None, bias=np.zeros(3), cumulative_turn_deg=0.)
            def same_attachment(h):
                entry, original = h.attached.get(skewer), release_state["entry_grasp"]
                return (entry is not None and entry[0] == original[0] and h.body.held[original[0]] == skewer
                        and np.array_equal(entry[1], original[1]) and np.array_equal(entry[2], original[2]))
            def measure_correction(h):
                if not same_attachment(h):
                    raise SkillError("rail pose correction requires the unchanged mounted-rod grasp")
                pose = measured_rail_feedback(self.position(skewer), self.rotation(skewer), target(h),
                    release_state["rotation"][:, 0], correction["rotation"], correction["bias"],
                    correction["cumulative_turn_deg"])
                correction.update(pose)
                correction["attempt"] += 1
                if not hasattr(h, "rail_saved_placement_tolerance"):
                    h.rail_saved_placement_tolerance = getattr(h, "placement_tolerance_m", None)
                h.placement_tolerance_m = .005 if correction["attempt"] == 1 else None
                h._emit("smores_rail_pose_correction", attempt=correction["attempt"],
                        measured_center=self.position(skewer).tolist(), measured_rotation=self.rotation(skewer).tolist(),
                        command_center=pose["position"].tolist(), command_rotation=pose["rotation"].tolist(),
                        measured_center_error_m=pose["error"].tolist(), translation_bias_m=pose["bias"].tolist(),
                        axis_turn_deg=pose["turn_deg"], cumulative_axis_turn_deg=pose["cumulative_turn_deg"],
                        same_attachment=True, arrival_tolerance_m=h.placement_tolerance_m)
            def restore_tolerance(h):
                h.restore_rail_placement_tolerance()
            def choose_rail_rotation(h):
                if skewer not in h.attached:
                    raise SkillError("rail placement requires continuation of the actual mounted-rod grasp")
                hand = h.holding(skewer)
                if h.body.held[hand] != skewer:
                    raise SkillError("rail placement requires matching actual hand ownership")
                entry = h.attached[skewer]
                release_state["entry_grasp"] = (hand, np.asarray(entry[1]).copy(), np.asarray(entry[2]).copy())
                measured = self.rotation(skewer)
                nominal = self.site("heat_slot_" + binding["heat_slot"] + "_center")
                h._emit("smores_rail_tangent_target", nominal_site=nominal.tolist(),
                        tangent_target=target(h).tolist(), height_correction_m=float(target(h)[2] - nominal[2]),
                        geometry="actual V-arm capsule endpoints/radii and rod radius; sites/contact guards unchanged")
                saved_wrist = deepcopy(h.wrist_rotation)
                for direction in (np.array([1., 0., 0.]), np.array([-1., 0., 0.])):
                    rotation = minimum_axis_alignment(measured, direction)
                    wrist = attachment_wrist_position(target(h), rotation, entry[1], entry[2])
                    geometry = human_endpoint_geometry(target(h), direction, self.g["skewer_length_m"],
                        self.data.body("base").xpos, wrist)
                    accepted = False
                    if geometry["human_endpoint_closer"]:
                        try:
                            accepted = h.preview_reach(self.object_to(skewer, target, object_rotation=rotation))
                        finally:
                            h.wrist_rotation = deepcopy(saved_wrist)
                    h._emit("smores_natural_rail_pose_preview", hand=hand, reachable=bool(accepted),
                            measured_rotation=measured.tolist(), target_rotation=rotation.tolist(),
                            human_base=self.data.body("base").xpos.tolist(), planned_holding_wrist=wrist.tolist(),
                            minimum_turn_deg=float(np.degrees(Rotation.from_matrix(rotation @ measured.T).magnitude())),
                            **geometry)
                    if accepted:
                        release_state["rotation"] = rotation
                        return
                raise SkillError("no human-facing rail direction passed native placement preview")
            def prepare_withdrawal(h):
                release_state["hand"] = h.holding(skewer)
                h.retract = False
            def stable_support(h):
                if not self.runtime.task_satisfied(task, binding):
                    release_state["since"] = None
                    return False
                if release_state["since"] is None:
                    release_state["since"] = float(self.data.time)
                return float(self.data.time) - release_state["since"] >= .8
            def rail_witness(h):
                self.runtime.update()
                axis = self.rotation(skewer)[:, 0]
                original = release_state["entry_grasp"]
                same_grasp = same_attachment(h)
                geometry = human_endpoint_geometry(self.position(skewer), axis, self.g["skewer_length_m"],
                    self.data.body("base").xpos, h.measured_pinch(original[0]))
                shaft = self.model.geom(PREFIX + skewer + "_shaft").id
                rack_evidence = []
                for side in ("human", "robot"):
                    rack = self.model.body(PREFIX + "rack_" + side).id
                    geoms = [g for g in range(self.model.ngeom) if int(self.model.geom_bodyid[g]) == rack
                             and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])]
                    gaps = {self.model.geom(g).name: float(mujoco.mj_geomDistance(
                            self.model, self.data, shaft, g, .1, None)) for g in geoms}
                    contacts = [dict(geom=self.model.geom(int(c.geom2 if c.geom1 == shaft else c.geom1)).name,
                                     distance_m=float(c.dist)) for c in self.data.contact
                                if (c.geom1 == shaft and c.geom2 in geoms) or (c.geom2 == shaft and c.geom1 in geoms)]
                    rack_evidence.append(dict(side=side, signed_geom_gaps_m=gaps, actual_contacts=contacts,
                                              minimum_gap_m=min(gaps.values(), default=None)))
                footprint = self.rail_short_drop_geometry(skewer, binding["heat_slot"])
                neighbors = self.loaded_neighbor_clearance(skewer, marshmallow)
                max_drop = max(row["vertical_drop_m"] for row in footprint)
                swept_neighbor_margin = neighbors["minimum_gap_m"] - max_drop
                h._emit("smores_rail_release_witness", skewer=skewer,
                        position=self.position(skewer).tolist(), axis=axis.tolist(),
                        marshmallow_position=self.position(marshmallow).tolist(),
                        marshmallow_axis=self.rotation(marshmallow)[:, 0].tolist(),
                        observed_rails=dict(self.runtime.facts.rails),
                        rack_geometry=rack_evidence, corrective_moves=correction["attempt"],
                        release_admission="finite V-mouth short drop; actual bilateral support required after release",
                        finite_support_footprint=footprint, neighbor_clearance=neighbors,
                        conservative_vertical_swept_neighbor_margin_m=swept_neighbor_margin,
                        continued_hand=original[0], same_attachment=same_grasp, **geometry,
                        mounted_payload_assistance="measured weld transform while human holds rod only")
                if (not same_grasp or not geometry["human_endpoint_closer"] or abs(axis[0]) < .98
                        or not finite_v_drop_admitted(footprint, [row["minimum_gap_m"] for row in rack_evidence],
                                                     neighbors["minimum_gap_m"])):
                    raise SkillError("rail release requires finite supported short drop, bounded gaps and clear neighbors")
            pickup = []
            if self.runtime.config.get("initial_preloaded", False):
                def admit_preloaded_pick(h):
                    eq = self.model.equality(PREFIX + skewer + "_marshmallow_weld").id
                    pair = {self.model.body(PREFIX + name).id for name in (skewer, marshmallow)}
                    if (not self.data.eq_active[eq] or {int(self.model.eq_obj1id[eq]), int(self.model.eq_obj2id[eq])} != pair
                            or self.runtime.facts.mounts.get(idx) != sid or sid not in self.runtime.facts.staged_skewers):
                        raise SkillError("preloaded Place requires the measured mounted pair on actual staging supports")
                pickup = [self.call(admit_preloaded_pick)] + self.safe_pick(skewer, "l")
            return pickup + [self.call(choose_rail_rotation)] + self.transfer(skewer, target, already_held=True,
                release=False, object_rotation=lambda: release_state["rotation"]) + [self.pause(.15),
                *[phase for _ in range(2) for phase in [self.call(measure_correction),
                    self.steps("correct measured loaded rail pose", [self.object_to(skewer,
                        lambda h: correction["position"], object_rotation=lambda: correction["rotation"])], item=skewer)]],
                self.call(restore_tolerance), self.pause(.15),
                self.call(rail_witness), self.call(prepare_withdrawal),
                self.steps("release supported skewer", [grip(holder(skewer), 1.0)], item=skewer),
                self.steps("withdraw open hand vertically above rack", [up(lambda h: release_state["hand"], .10)]),
                dict(kind="hold", name="observe released rail support", until=stable_support,
                     timeout=2., required=True, timeout_error="released rod did not retain both rack supports")]
        if family == "RemoveSkewer":
            rotation = self.rotation(skewer)
            state = dict(bias=np.zeros(3), rotation=rotation.copy(), since=None)
            rails = self.staging_rails(skewer)
            front_edge = max(self.data.geom_xpos[g, 1] - self.model.geom_size[g, 1] for g in rails)
            def neighbor_low():
                lows = []
                for other in self.runtime.facts.staged_skewers - {sid}:
                    group = skewer_staging_entry(self.config, skewer).get("staging_group")
                    if group is not None and skewer_staging_entry(self.config, "skewer_" + other).get("staging_group") != group:
                        continue
                    g = self.model.geom(PREFIX + "skewer_" + other + "_shaft").id
                    extent_y = abs(self.data.geom_xmat[g].reshape(3, 3)[1, 2]) * self.model.geom_size[g, 1] + self.model.geom_size[g, 0]
                    lows.append(float(self.data.geom_xpos[g, 1] - extent_y))
                return min(lows, default=np.inf)
            def parking_target(h):
                goal = self.site("staging_slot_" + sid[-2:])
                _, high = self.food_bounds(marshmallow)
                return staging_parking_target(goal, self.position(skewer), high, neighbor_low(), front_edge,
                    own_slot=self.runtime.config.get("task_variant") == "smores_preloaded_v2")
            def neighbor_gap():
                if self.runtime.config.get("task_variant") == "smores_preloaded_v2":
                    return self.loaded_neighbor_clearance(skewer, marshmallow)["minimum_gap_m"]
                return neighbor_low() - self.food_bounds(marshmallow)[1][1]
            def correct(h):
                error = parking_target(h) - self.position(skewer)
                if np.linalg.norm(error) > .025:
                    raise SkillError("staging correction exceeds 25mm measured error")
                state["bias"] += error
                if np.linalg.norm(state["bias"]) > .04:
                    raise SkillError("staging correction exceeds 40mm total bias")
                state["rotation"] = rotation @ self.rotation(skewer).T @ state["rotation"]
                h._emit("smores_staging_correction", measured_error_m=error.tolist(), bias_m=state["bias"].tolist())
            def staging_contacts():
                body = self.model.body(PREFIX + skewer).id
                supports = set()
                min_support_distance = 0.
                for contact in self.data.contact:
                    if contact.dist > .001:
                        continue
                    a, b = int(contact.geom1), int(contact.geom2)
                    for own, other in ((a, b), (b, a)):
                        if int(self.model.geom_bodyid[own]) == body and other in rails:
                            supports.add(self.model.geom(other).name)
                            min_support_distance = min(min_support_distance, float(contact.dist))
                return supports, min_support_distance
            def admit_staging_release(h):
                supports, min_support_distance = staging_contacts()
                shaft = self.model.geom(PREFIX + skewer + "_shaft").id
                radius = float(self.model.geom_size[shaft, 0])
                half_length = float(self.model.geom_size[shaft, 1])
                center = self.data.geom_xpos[shaft]
                axis = self.data.geom_xmat[shaft].reshape(3, 3)[:, 2]
                footprints = []
                for rail in rails:
                    frame = self.data.geom_xmat[rail].reshape(3, 3)
                    local = frame.T @ (center - self.data.geom_xpos[rail])
                    direction = frame.T @ axis
                    size = self.model.geom_size[rail]
                    if abs(direction[0]) < .98:
                        raise SkillError("staging shaft does not span both rail tops")
                    parameters = (np.array([-size[0], size[0]]) - local[0]) / direction[0]
                    points = local[None, :] + parameters[:, None] * direction[None, :]
                    margin = float(np.min(size[1] - np.abs(points[:, 1]) - radius))
                    span_margin = float(half_length - np.max(np.abs(parameters)) - radius)
                    distance = float(mujoco.mj_geomDistance(self.model, self.data, shaft, rail, .1, None))
                    footprints.append(dict(rail=self.model.geom(rail).name, distance_m=distance,
                                           edge_margin_m=margin, shaft_span_margin_m=span_margin))
                low, high = self.food_bounds(marshmallow)
                gap = neighbor_gap()
                max_drop = max(0., max(row["distance_m"] for row in footprints))
                food_table_margin = float(low[2] - max_drop - self.config["worktop_world_z_m"])
                h._emit("smores_staging_release_witness", position=self.position(skewer).tolist(),
                        support_geoms=sorted(supports), food_bounds=[low.tolist(), high.tolist()], neighbor_gap_m=gap,
                        minimum_support_contact_distance_m=min_support_distance, shaft_axis=axis.tolist(),
                        rail_footprints=footprints, food_table_margin_after_drop_m=food_table_margin,
                        body_velocity=self.data.body(PREFIX + skewer).cvel.tolist())
                if (len(footprints) != 2 or gap < .003 or min_support_distance < -.002 or food_table_margin < 0
                        or any(not -.002 <= row["distance_m"] <= .008 or row["edge_margin_m"] < .001
                               or row["shaft_span_margin_m"] < .001 for row in footprints)):
                    raise SkillError("staging release requires a measured short drop over both finite supports")
                state["hand"] = h.holding(skewer)
                h.retract = False
            def stable(h):
                supports, distance = staging_contacts()
                _, high = self.food_bounds(marshmallow)
                if (not self.runtime.task_satisfied(task, binding) or len(supports) != 2 or distance < -.002
                        or skewer in h.attached or neighbor_gap() < .003):
                    state["since"] = None
                    return False
                if state["since"] is None:
                    state["since"] = float(self.data.time)
                return float(self.data.time) - state["since"] >= .8
            phases = self.transfer(skewer, parking_target, side="r", release=False, object_rotation=rotation)
            for _ in range(2):
                phases += [self.call(correct), self.steps("correct measured staging pose", [self.object_to(skewer,
                    lambda h: parking_target(h) + state["bias"], object_rotation=lambda: state["rotation"])], item=skewer)]
            return phases + [self.pause(.15), self.call(admit_staging_release),
                self.steps("release supported staged skewer", [grip(holder(skewer), 1.)], item=skewer),
                self.steps("withdraw open hand above staging", [up(lambda h: state["hand"], .10)]),
                dict(kind="hold", name="observe released staging support", until=stable,
                     timeout=2., required=True, timeout_error="released loaded rod did not remain staged")]
        if family == "ClampAndStrip":
            bottom, choc, top = "cookie_bottom_" + base, "chocolate_" + base, "cookie_top_" + base
            rod_rotation = self.rotation(skewer)
            rod_anchor, top_anchor, withdrawal = {}, {}, {}
            motion_config = getattr(self.human, "smores_motion_config", {})
            face_roll = 0.
            grip_offset = float(motion_config.get("clamp_grip_offset_m", .10))
            stroke = float(motion_config.get("clamp_withdrawal_stroke_m", .15))
            original_grab = self.human.grab_points[skewer]
            grip_state = dict(offset=grip_offset)
            pull_route = dict(sign=1., grip_offset=grip_offset, regrip_offset=grip_offset - stroke)
            self.human.grab_points[skewer] = lambda: self.position(skewer) + self.rotation(skewer)[:, 0] * grip_state["offset"]
            def center(h):
                _, chocolate_high = self.box_bounds(choc)
                origin = self.position(skewer)
                turn = rod_rotation @ self.rotation(skewer).T
                offset = turn @ (self.position(marshmallow) - origin)
                lows = []
                for g in range(self.model.ngeom):
                    if ((self.model.geom(g).name or "").startswith(PREFIX + marshmallow + "_wall_")
                            and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])):
                        local_center = turn @ (self.data.geom_xpos[g] - origin)
                        rotation = turn @ self.data.geom_xmat[g].reshape(3, 3)
                        lows.append(local_center[2] - np.abs(rotation[2]) @ self.model.geom_size[g])
                target = self.position(choc) - offset
                target[2] = chocolate_high[2] - min(lows) - .0005
                return target
            def choose_grasp(h):
                nonlocal rod_rotation, face_roll
                previous = rod_rotation.copy()
                live_rotation = self.rotation(skewer)
                rod_rotation, face_roll = clamp_face_frame(live_rotation, self.rotation(marshmallow),
                    motion_config.get("clamp_flat_food_face", False))
                pull_route.update(clamp_pull_route(live_rotation[:, 0], self.data.body("base").xpos,
                    self.position(marshmallow), grip_offset, stroke,
                    own_side=self.runtime.config.get("task_variant") == "smores_preloaded_v2"))
                grip_state["offset"] = pull_route["grip_offset"]
                h.finite_shaft_grasp = dict(item=skewer, food=marshmallow,
                                           half_length_m=self.g['skewer_length_m'] / 2)
                left_attachments = [item for item, value in h.attached.items() if value[0] == "l"]
                previous_left = h.body.engaged["l"]
                if h.body.held["l"] is not None or left_attachments:
                    raise SkillError("initial clamp grasp requires an unused left hand")
                h.body.engaged["l"] = None
                h._emit("smores_clamp_empty_hand_relaxed", hand="l", held=h.body.held["l"],
                        attachments=left_attachments,
                        previous_engaged_h=None if previous_left is None else previous_left.tolist(),
                        physical_pose_unchanged=True)
                h.natural.classify("r", skewer)
                h.wrist_rotation["r"] = None
                h.placement_tolerance_m = .005
                point = h.frame.point(center(h) + rod_rotation[:, 0] * pull_route["grip_offset"])
                accepted = h.preview_reach(lambda hh: {"r": dict(zip(("x", "y", "z"), point))})
                detail = deepcopy(h.last_smores_preview)
                h._emit("smores_clamp_grasp_plan", grip_offset_m=pull_route["grip_offset"],
                        pull_sign=pull_route["sign"], actor_projection_m=pull_route["actor_projection_m"], accepted=accepted, native=detail,
                        held=dict(h.body.held), closure=dict(h.body.closure),
                        engaged_h={s: None if p is None else p.tolist() for s, p in h.body.engaged.items()},
                        grasp_kind=dict(h.natural.kind), body_transform=h.body.T.tolist())
                if not accepted:
                    raise SkillError("no native natural wrist pose for the authored clamp shaft grip")
                destination_wrist = h.frame.world_rotation(detail["accepted_hand_rotation_h"]["r"])
                source_wrist = live_rotation @ rod_rotation.T @ destination_wrist
                h.wrist_rotation["r"] = h.frame.rotation(source_wrist)
                h._emit("smores_clamp_food_face_plan", axial_roll_deg=float(np.degrees(face_roll)),
                        time_s=float(self.data.time), live_rod_rotation=live_rotation.tolist(),
                        previous_to_live_frame_deg=float(np.degrees(Rotation.from_matrix(previous.T @ live_rotation).magnitude())),
                        rod_rotation_target=rod_rotation.tolist(),
                        source_wrist_world=source_wrist.tolist(), destination_wrist_world=destination_wrist.tolist())
                transform = np.asarray(detail["accepted_body_transform"])
                grip_state["stance"] = np.array([transform[0, 3], transform[1, 3],
                                                  np.arctan2(transform[1, 0], transform[0, 0])])
                h.placement_tolerance_m = None
            def preview_captured_grasp(h):
                if h.attached.get(skewer, (None,))[0] != "r" or h.body.held["r"] != skewer:
                    raise SkillError("captured clamp preview requires the actual right shaft attachment")
                if h.body.held["l"] is not None or any(value[0] == "l" for value in h.attached.values()):
                    raise SkillError("captured clamp preview requires an unused left hand")
                saved_wrist = deepcopy(h.wrist_rotation)
                saved_tolerance, saved_left = h.placement_tolerance_m, deepcopy(h.body.engaged["l"])
                try:
                    h.body.engaged["l"] = None
                    h.placement_tolerance_m = .005
                    accepted = h.preview_reach(self.object_to(skewer, center,
                        object_rotation=lambda: rod_rotation))
                    detail = deepcopy(h.last_smores_preview)
                finally:
                    h.wrist_rotation = saved_wrist
                    h.placement_tolerance_m = saved_tolerance
                    h.body.engaged["l"] = saved_left
                h._emit("smores_clamp_captured_endpoint_preview", accepted=accepted, native=detail,
                        time_s=float(self.data.time), rod_rotation=self.rotation(skewer).tolist(),
                        actual_wrist_rotation=h._hand_pose("r")[1].tolist(),
                        measured_attachment_position=np.asarray(h.attached[skewer][1]).tolist(),
                        measured_attachment_rotation=np.asarray(h.attached[skewer][2]).tolist(),
                        desired_rod_rotation=rod_rotation.tolist(), physical_motion=False)
                if not accepted:
                    raise SkillError("actual captured clamp grasp cannot reach the low destination within5mm")
            def verify_grasp(h, first=False):
                pinch, center = h.measured_pinch("r"), self.position(skewer)
                axis = self.rotation(skewer)[:, 0]
                offset = float(np.dot(pinch - center, axis))
                half = self.g["skewer_length_m"] / 2
                nearest = center + axis * np.clip(offset, -half, half)
                gap = float(np.linalg.norm(pinch - nearest))
                separation = float(np.linalg.norm(pinch - self.position(marshmallow)))
                h._emit("smores_clamp_shaft_grasp", requested_offset_m=grip_state["offset"],
                        measured_offset_m=offset, gap_m=gap, end_margin_m=half-abs(offset),
                        requested_point_gap_m=float(np.linalg.norm(pinch-h.grab_points[skewer]())),
                        food_separation_m=separation, first=first)
                if gap > .010 or abs(offset) > half or separation < .05:
                    raise SkillError("clamp grasp must lie on the finite shaft within 10mm and clear of food")
                grip_state["offset"] = offset
                if first:
                    h.set_clamp_capture_stance(grip_state["stance"], self.runtime.config.get("task_variant", "smores_v1"))
            def lower_ready():
                food = self.model.body(PREFIX + marshmallow).id
                chocolate = self.model.body(PREFIX + choc).id
                touching = any(contact.dist <= .001 and
                    set(map(int, self.model.geom_bodyid[[contact.geom1, contact.geom2]])) == {food, chocolate}
                    for contact in self.data.contact)
                return bool(touching and np.linalg.norm((self.position(marshmallow) - self.position(choc))[:2]) <= .005)
            def top_target(h):
                _, food_high = self.food_bounds(marshmallow)
                point = self.position(marshmallow)
                point[2] = food_high[2] + self.g["cookie_size_m"][2] / 2 - .001
                return point
            def capture(anchor, item):
                anchor.update(position=self.position(item), rotation=self.rotation(item))
            transit = {}
            def admit_clearance(h):
                self.admit_clamp_hover(h, skewer, marshmallow, choc, top, rod_anchor, allow_owned_top=True)
                h.placement_tolerance_m = None
            def check_air_pair(h, stage):
                self.admit_clamp_hover(h, skewer, marshmallow, choc, top, rod_anchor, allow_owned_top=True)
                actual_top_owned = h.attached.get(top, (None,))[0] == "l" and h.body.held.get("l") == top
                contact = top_contact()
                delta = self.position(choc) - self.position(marshmallow)
                delta[2] = 0.
                h._emit("smores_clamp_air_recenter", stage=stage, measured_delta_m=delta.tolist(),
                        top_contact=contact, actual_top_owned=actual_top_owned,
                        rod_position=self.position(skewer).tolist(), top_position=self.position(top).tolist())
                if not actual_top_owned or not contact:
                    raise SkillError("air recenter requires the actual left top grasp and food/top contact")
                return delta
            def plan_air_recenter(h):
                delta = check_air_pair(h, "before")
                transit.update(coupled_horizontal_targets(self.position(skewer), self.rotation(skewer),
                    self.position(top), self.rotation(top), delta))
                h.placement_tolerance_m = None
            def admit_air_recenter(h):
                check_air_pair(h, "after")
            def lower_pair(h):
                h.placement_tolerance_m = .005
                food_low, _ = self.food_bounds(marshmallow)
                _, choc_high = self.box_bounds(choc)
                delta = self.position(choc) - self.position(marshmallow)
                delta[2] = choc_high[2] - food_low[2] - .0005
                if not top_contact() or np.linalg.norm(delta[:2]) > .015 or not -.08 <= delta[2] <= .005:
                    raise SkillError('raised clamp pair requires actual top contact and bounded lowering path')
                h.set_clamp_pair_position_weight(motion_config.get("clamp_pair_position_weight"))
                transit.update(rod_position=self.position(skewer) + delta,
                               top_position=self.position(top) + delta,
                               rod_rotation=self.rotation(skewer), top_rotation=self.rotation(top))
                h._emit('smores_clamp_pair_lower', measured_delta_m=delta.tolist())
            def move_pair(h):
                right = self.object_to(skewer, lambda _: transit['rod_position'],
                                       object_rotation=transit['rod_rotation'])(h)
                left = self.object_to(top, lambda _: transit['top_position'],
                                      object_rotation=transit['top_rotation'])(h)
                return {**right, **left}
            reseat = dict(ready=False, bias=np.zeros(3), attempts=0)
            def top_contact():
                food_id = self.model.body(PREFIX + marshmallow).id
                top_id = self.model.body(PREFIX + top).id
                return any(c.dist <= .001 and
                    set(map(int, self.model.geom_bodyid[[c.geom1, c.geom2]])) == {food_id, top_id}
                    for c in self.data.contact)
            def measure_reseat(h):
                reseat['ready'] = bool(lower_ready() and top_contact())
                food_low, _ = self.food_bounds(marshmallow)
                _, chocolate_high = self.box_bounds(choc)
                delta = self.position(choc) - self.position(marshmallow)
                delta[2] = chocolate_high[2] - food_low[2] - .0005
                h._emit('smores_clamp_coupled_reseat', both_contacts=reseat['ready'],
                        top_contact=top_contact(), measured_delta_m=delta.tolist(),
                        bias_m=reseat['bias'].tolist(), attempt=reseat['attempts'])
                if reseat['ready']:
                    return
                if not top_contact() or np.linalg.norm(delta) > .015:
                    raise SkillError('coupled clamp correction requires top contact and at most15mm measured alignment')
                if reseat['attempts']:
                    reseat['bias'] += delta
                correction = delta + reseat['bias']
                if np.linalg.norm(reseat['bias']) > .010 or np.linalg.norm(correction) > .015:
                    raise SkillError('coupled clamp correction exceeds bounded measured feedback')
                reseat.update(rod_position=self.position(skewer) + correction,
                              top_position=self.position(top) + correction,
                              rod_rotation=self.rotation(skewer), top_rotation=self.rotation(top))
                reseat['attempts'] += 1
                h.placement_tolerance_m = .005
            def move_reseat(h):
                if reseat['ready']:
                    return None
                right = self.object_to(skewer, lambda _: reseat['rod_position'],
                                       object_rotation=reseat['rod_rotation'])(h)
                left = self.object_to(top, lambda _: reseat['top_position'],
                                      object_rotation=reseat['top_rotation'])(h)
                return {**right, **left}
            def admit_reseat(h):
                if not lower_ready() or not top_contact():
                    raise SkillError('coupled clamp correction did not restore actual chocolate and top contacts')
                h.restore_clamp_pair_position_weight()
                h.placement_tolerance_m = None
            reseat_phases = []
            for _ in range(3):
                reseat_phases += [self.call(measure_reseat),
                    self.steps('re-seat both held clamp objects', [move_reseat], item=skewer)]
            reseat_phases += [self.call(admit_reseat)]
            def release_mount(h):
                self.strip_release(marshmallow, skewer, base)
                if motion_config.get("clamp_support_proxy", False):
                    if top not in h.attached or h.attached[top][0] != "l" or h.body.held["l"] != top:
                        raise SkillError("human clamp support requires actual left upper-cookie grasp")
                    top_rotation = self.rotation(top)
                    relative_position = top_rotation.T @ (self.position(marshmallow) - self.position(top))
                    relative_rotation = top_rotation.T @ self.rotation(marshmallow)
                    h.clamp_support = dict(top=top, food=marshmallow,
                                           relative_position=relative_position, relative_rotation=relative_rotation)
                    if motion_config.get("clamp_support_frame", "top") == "chocolate":
                        limits = [float(motion_config["clamp_support_max_displacement_m"]),
                                  float(motion_config["clamp_support_max_rotation_deg"])]
                        if not np.all(np.isfinite(limits)) or min(limits) <= 0:
                            raise SkillError("human clamp support requires finite positive authored pose bounds")
                        chocolate_rotation = self.rotation(choc)
                        h.clamp_support.update(
                            frame="chocolate", reference=choc, skewer=skewer, base="cookie_bottom_" + base,
                            board=station["board"],
                            top_compliance=bool(motion_config.get("clamp_support_top_compliance", False)),
                            original_grasp_position=np.asarray(h.attached[top][1]).copy(),
                            original_grasp_rotation=np.asarray(h.attached[top][2]).copy(),
                            reference_position=self.position(choc), reference_rotation=chocolate_rotation,
                            top_relative_position=chocolate_rotation.T @ (self.position(top) - self.position(choc)),
                            top_relative_rotation=chocolate_rotation.T @ top_rotation,
                            support_relative_position=chocolate_rotation.T @ (self.position(marshmallow) - self.position(choc)),
                            support_relative_rotation=chocolate_rotation.T @ self.rotation(marshmallow),
                            max_displacement_m=limits[0], max_rotation_deg=limits[1])
                        reconstructed = self.position(choc) + chocolate_rotation @ h.clamp_support["support_relative_position"]
                        reconstructed_top = self.position(choc) + chocolate_rotation @ h.clamp_support["top_relative_position"]
                        h._emit("smores_human_clamp_support_capture", frame="chocolate",
                                initial_pose_error_m=float(np.linalg.norm(reconstructed - self.position(marshmallow))),
                                initial_top_pose_error_m=float(np.linalg.norm(reconstructed_top - self.position(top))))
                    h._emit("smores_human_clamp_support_begin", top=top, food=marshmallow,
                            held=dict(h.body.held), admission="actual top-cookie and chocolate contacts <=1mm",
                            relative_position=relative_position.tolist(), relative_rotation=relative_rotation.tolist(),
                            frame=h.clamp_support.get("frame", "top"),
                            support_transform={k: v.tolist() if isinstance(v, np.ndarray) else v
                                               for k, v in h.clamp_support.items()},
                            rod_dynamic=True, initial_pose_changed=False)
                capture(top_anchor, top)
                origin, axis = self.position(skewer), self.rotation(skewer)[:, 0] * pull_route["sign"]
                low, high = self.food_bounds(marshmallow)
                withdrawal.update(clamp_withdrawal_targets(origin, axis, low, high,
                    self.g["skewer_length_m"], stroke), rotation=self.rotation(skewer))
                h._emit("smores_strip_withdrawal_target", direction=("actor-side signed measured shaft axis"
                        if self.runtime.config.get("task_variant") == "smores_preloaded_v2" else "positive measured shaft axis"),
                        pull_sign=pull_route["sign"],
                        actor_projection_at_release_m=float(np.dot(self.rotation(skewer)[:, 0],
                            self.data.body("base").xpos - self.position(marshmallow))),
                        target=withdrawal["position"].tolist(),
                        held_top_position=top_anchor["position"].tolist(), required_distance_m=withdrawal["distance"],
                        first_stroke_m=stroke, grip_offset_m=pull_route["grip_offset"])
            def start_regrasp(h):
                withdrawal["gap_rod"] = self.position(skewer)
                withdrawal["gap_food"] = self.position(marshmallow)
                grip_state["offset"] = pull_route["regrip_offset"]
                if motion_config.get("clamp_shaft_gap_guide", False):
                    h.shaft_support_pending = dict(skewer=skewer, food=marshmallow, top=top)
            def check_regrasp_support(h):
                food = self.model.body(PREFIX + marshmallow).id
                neighbors = set()
                contact_pairs = []
                for contact in self.data.contact:
                    a, b = map(int, self.model.geom_bodyid[[contact.geom1, contact.geom2]])
                    if food in (a, b):
                        other = self.model.body(b if a == food else a).name
                        contact_pairs.append(dict(other_body=other, distance_m=float(contact.dist)))
                        if contact.dist <= .001:
                            neighbors.add(other)
                rod_drift = float(np.linalg.norm(self.position(skewer) - withdrawal["gap_rod"]))
                displacement = self.position(skewer) - withdrawal["gap_rod"]
                axial = float(np.dot(displacement, withdrawal["axis"]))
                transverse = float(np.linalg.norm(displacement - axial * withdrawal["axis"]))
                progress = float(np.dot(self.position(skewer) - withdrawal["origin"], withdrawal["axis"]))
                remaining = max(0., withdrawal["distance"] - progress)
                food_drift = float(np.linalg.norm(self.position(marshmallow) - withdrawal["gap_food"]))
                active = bool(self.data.eq_active[self.model.equality(PREFIX + skewer + "_marshmallow_weld").id])
                shaft = self.model.geom(PREFIX + skewer + "_shaft").id
                shaft_distances = [float(c.dist) for c in self.data.contact if shaft in (c.geom1, c.geom2)]
                h._emit("smores_strip_regrasp_support", contact_bodies=sorted(neighbors),
                        rod_drift_m=rod_drift, food_drift_m=food_drift, mount_active=active,
                        axial_slide_m=axial, transverse_drift_m=transverse, remaining_pull_m=remaining,
                        minimum_shaft_contact_distance_m=min(shaft_distances, default=0.),
                        contact_pairs=contact_pairs,
                        positions={n: self.position(n).tolist() for n in (skewer, marshmallow, top, choc)},
                        food_bounds=[p.tolist() for p in self.food_bounds(marshmallow)],
                        top_bounds=[p.tolist() for p in self.box_bounds(top)])
                failures = []
                if active:
                    failures.append("piercing weld active")
                if PREFIX + top not in neighbors or PREFIX + choc not in neighbors:
                    failures.append("required top/chocolate contact missing")
                if food_drift > .015:
                    failures.append("food drift exceeds15mm")
                if transverse > .04 or axial < -.04:
                    failures.append("transverse/backward shaft drift exceeds40mm")
                if progress > withdrawal["distance"] + .025:
                    failures.append("outward slide exceeds measured extraction plus25mm")
                if min(shaft_distances, default=0.) < -.002:
                    failures.append("shaft penetration exceeds2mm")
                if failures:
                    raise SkillError("shaft regrasp: " + "; ".join(failures))
            def remaining_pull(h):
                if getattr(h, "shaft_support", None) is not None or getattr(h, "shaft_support_pending", None) is not None:
                    raise SkillError("shaft guide must retire at actual right regrasp before the second pull")
                verify_grasp(h)
                check_regrasp_support(h)
                progress = float(np.dot(self.position(skewer) - withdrawal["origin"], withdrawal["axis"]))
                remaining = max(0., withdrawal["distance"] - progress)
                withdrawal["position"] = self.position(skewer) + self.rotation(skewer)[:, 0] * pull_route["sign"] * remaining
                withdrawal["rotation"] = self.rotation(skewer)
                h._emit("smores_strip_remaining", measured_progress_m=progress, remaining_m=remaining,
                        measured_start=self.position(skewer).tolist(), target=withdrawal["position"].tolist())
            def verify_extracted(h):
                shaft = self.model.geom(PREFIX + skewer + "_shaft").id
                distances = {self.model.geom(g).name: float(mujoco.mj_geomDistance(self.model, self.data, shaft, g, .1, None))
                             for g in range(self.model.ngeom)
                             if (self.model.geom(g).name or "").startswith(PREFIX + marshmallow + "_wall_")
                             and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])}
                h._emit("smores_strip_clearance", distances_m=distances, rod_position=self.position(skewer).tolist())
                if not distances or min(distances.values()) < .005:
                    raise SkillError("extracted shaft must be measured 5mm clear of all food walls")
            top_phases = []
            for phase in self.stabilize_steps(self.transfer(top, top_target, side="l", release=False), skewer, rod_anchor):
                top_phases.append(phase)
                if phase["kind"] in ("steps", "hold"):
                    top_phases.append(self.call(admit_clearance))
            pull_phases = self.stabilize_steps([
                self.steps("first outward skewer stroke", [self.object_to(skewer,
                    lambda h: withdrawal["first_position"], object_rotation=lambda: withdrawal["rotation"])], item=skewer),
                self.call(start_regrasp), self.steps("open hand for shaft regrasp", [grip(holder(skewer), 1.)], item=skewer),
                self.call(check_regrasp_support)] + self.pick(skewer, "r") + [self.call(remaining_pull),
                self.steps("complete outward skewer extraction", [self.object_to(skewer,
                    lambda h: withdrawal["position"], object_rotation=lambda: withdrawal["rotation"])], item=skewer),
                self.call(verify_extracted)], top, top_anchor)
            return ([self.call(choose_grasp)] + self.safe_pick(skewer, "r", before_capture=choose_grasp) +
                    [self.call(lambda h: verify_grasp(h, first=True)), self.call(preview_captured_grasp)] +
                    self.transfer(skewer, lambda h: center(h) + [0., 0., .05], side="r", already_held=True,
                                  release=False, object_rotation=lambda: rod_rotation) +
                    [self.call(admit_clearance)] + top_phases + [self.pause(.15),
                     self.call(plan_air_recenter), self.steps('recenter held clamp pair horizontally', [move_pair], item=skewer),
                     self.call(admit_air_recenter),
                     self.call(lower_pair), self.steps('lower held clamp pair onto chocolate', [move_pair], item=skewer)] +
                    reseat_phases + [self.call(release_mount)] +
                    pull_phases + [self.call(lambda h: h.clear_clamp_support("before upper-cookie release")),
                    self.steps("release upper cookie", [grip(holder(top), 1.0)], item=top), self.pause()] +
                    self.return_bare_skewer(skewer, "staging_slot_" + sid[-2:]) +
                    [self.call(lambda h: h.grab_points.__setitem__(skewer, original_grab))])
        if family == "ServeCookie":
            marsh_id = self.runtime.facts.assemblies[base]
            top = "cookie_top_" + base
            members = ["cookie_bottom_" + base, "chocolate_" + base, "marshmallow_" + marsh_id]
            self.human.group[top] = members
            bottom = "cookie_bottom_" + base
            bottom_low, _ = self.box_bounds(bottom)
            slot = self.site("serving_slot_" + base[-2:])
            delta = slot - self.position(bottom)
            delta[2] = slot[2] - bottom_low[2]
            target = self.position(top) + delta
            self.human._emit("smores_serving_target", base=base, bottom_position=self.position(bottom).tolist(),
                             slot=slot.tolist(), top_target=target.tolist(), members=members)
            park = {}
            def prepare_empty_transit(h):
                if any(h.body.held.values()) or h.attached:
                    raise SkillError('serving clearance transit requires both hands actually empty')
                previous = h.allowed
                h.allowed = []
                point = h.measured_pinch('r').copy()
                point[2] = max(point[2] + .20, self.position(top)[2] + .20)
                park['right'] = point
                h._emit('smores_serving_empty_hand_clearance', previous_allowed=previous,
                        right_target_world=point.tolist(), actual_hands_empty=True)
            def admit_park(h):
                obstacles = [g for g in range(self.model.ngeom) if
                    (self.model.geom(g).name or '').startswith(PREFIX + 'staging_rail_geom_') or
                    ((self.model.geom(g).name or '').startswith(PREFIX + 'skewer_') and
                     (self.model.geom(g).name or '').endswith('_shaft'))]
                distances = [float(mujoco.mj_geomDistance(self.model, self.data, hand, other, .3, None))
                             for hand in h.hand_geoms['r'] for other in obstacles]
                minimum = min(distances, default=-1.)
                h._emit('smores_serving_park_measured', right_pinch_world=h.measured_pinch('r').tolist(),
                        minimum_hand_staging_gap_m=minimum, obstacle_count=len(obstacles))
                if not np.isfinite(minimum) or minimum < .03:
                    raise SkillError('unused right hand lacks measured30mm staging clearance')
            parking = [self.call(prepare_empty_transit), self.steps('raise unused hand above staging', [
                to_point(lambda h: park['right'], lambda h: 'r', gripper=1.)]), self.call(admit_park)]
            return parking + self.safe_pick(top, "l") + self.transfer(top, lambda h: target, already_held=True, support="serving_tray") + [dict(kind="hold", name="observe stable served cookie",
                until=lambda h: self.runtime.task_satisfied(task, binding), timeout=3.0, required=True,
                timeout_error="served cookie did not satisfy native support, release and dwell")]
        if family == "DiscardMarshmallow":
            preloaded = self.runtime.config.get("initial_preloaded", False)
            if preloaded and not sid:
                raise SkillError("preloaded recovery requires the observed original paired rod identity")
            phases = []
            if sid:
                eq = self.model.equality(PREFIX + skewer + "_marshmallow_weld").id
                if self.data.eq_active[eq]:
                    def unthread(h):
                        if skewer not in h.attached or marshmallow not in h.attached:
                            raise SkillError("discard unthreading requires both measured human grasps")
                        if h.holding(skewer) == h.holding(marshmallow):
                            raise SkillError("discard unthreading requires two distinct hands")
                        self.data.eq_active[eq] = False
                        h._emit("smores_discard_unthread", item=marshmallow, skewer=skewer)
                    phases += self.pick(skewer, "r") + self.pick(marshmallow, "l")
                    phases += [self.call(unthread), self.steps("unthread ruined marshmallow", [self.object_to(
                        marshmallow, lambda h: self.position(skewer) - self.rotation(skewer)[:, 0] *
                        (self.g["skewer_length_m"] / 2 + .035))], item=marshmallow)]
            unthreading = any(p.get("name") == "unthread ruined marshmallow" for p in phases)
            if not preloaded or idx not in self.runtime.facts.discarded:
                phases += self.transfer(marshmallow, lambda h: self.site("discard_zone") +
                                        [0, 0, self.g["marshmallow_radius_m"] + .003], already_held=unthreading)
            if preloaded:
                if not unthreading and skewer not in self.human.attached:
                    phases += self.safe_pick(skewer, "r")
                phases += self.return_bare_skewer(skewer, "staging_slot_" + sid[-2:])
            elif sid and unthreading:
                phases += self.transfer(skewer, lambda h: self.site("staging_slot_" + sid[-2:]), already_held=True)
            return phases
        raise SkillError("unsupported smores skill: " + task)
