"""Human skills for marsh_roast_v1: plausible GR1 motion, kinematic approximations allowed (human only).

Reuses the verified s'mores helpers by subclassing ``SmoresSkills``
(``object_to``: carry the held body origin with the measured grasp; ``safe_pick``: raise the empty hand, then
over/down/close; ``pick``/``call``/``steps``/``pause``) and ``SmoresMotionController`` (grip-only pose hold while
fingers close, wide stance shuffle). ``smores_*`` files are not edited.

Hands: the right hand owns the skewer in every atomic (grip on the handle, rod axis kept along world +Y, the
direction it has in the holder, on the rack and on the plate, so no wrist turn is ever needed); the left hand
fetches and places the marshmallow. While the left hand reaches the tray, the right hand carries the rod along
beside it (both targets in one step), because an engaged hand otherwise stays fixed in the world.

Approximations (human only): the marshmallow is welded near the tip after a visible push of the rod through
its side (its pose is snapped onto the rod axis, gap logged and bounded to 30 mm); skewer/marshmallow contacts of the
human supply are excluded (the rod passes through the food). Rack placement keeps honest physics: measured pose
corrections, a release witness inside the V notch, an open-hand vertical withdrawal and a 0.8 s dwell on both rails.
"""

from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from cooke.human.natural_human import LATERAL_OK, MEDIAL_OK, SHOULDER_X
from cooke.human.human_skills import SkillError, grip, holder, to_point, up
from .motion import SmoresMotionController, SmoresMotionExecution
from .skills_base import PREFIX, SmoresSkills

R_AXIS = Rotation.from_euler("z", 90, degrees=True).as_matrix()
TILT_DISCARD_DEG = 30.0

HH_MATERIAL_PROXY_M = .045
HH_MATERIAL_PROXY_DEG = 10.
HH_MATERIAL_PROXY_S = .2


def human_material_grasp_reference(relative_position, relative_rotation, pinch_offset):
    """Object-local reference of an already owned measured grasp; no target input."""
    return np.asarray(relative_rotation, float).T@(np.asarray(pinch_offset, float)-np.asarray(relative_position, float))


def human_material_pinch_gap(pinch, position, rotation=None, grasp_local=None):
    """Check the currently applied object-local grasp reference, not only its target."""
    local = np.asarray([0., 0., .004] if grasp_local is None else grasp_local, float)
    reference = np.asarray(position, float)+(np.eye(3) if rotation is None else np.asarray(rotation, float))@local
    gap = float(np.linalg.norm(np.asarray(pinch, float)-reference))
    if not np.isfinite(gap) or gap > HH_MATERIAL_PROXY_M:
        raise SkillError("Human material applied pose exceeds 45 mm measured pinch proximity")
    return gap


def human_material_blend(start, rotation, target, target_rotation, fraction):
    """Continuous bounded owned-grasp compliance; caller still checks collisions/proximity."""
    start, target = np.asarray(start, float), np.asarray(target, float)
    rotation, target_rotation = np.asarray(rotation, float), np.asarray(target_rotation, float)
    turn = Rotation.from_matrix(rotation.T @ target_rotation).as_rotvec()
    distance, angle = float(np.linalg.norm(target-start)), float(np.degrees(np.linalg.norm(turn)))
    if (not np.all(np.isfinite([*start, *target, distance, angle]))
            or distance > HH_MATERIAL_PROXY_M or angle > HH_MATERIAL_PROXY_DEG):
        raise SkillError("Human material guide exceeds 45 mm / 10 degree bound")
    u = float(np.clip(fraction, 0., 1.)); blend = u*u*(3.-2.*u)
    return start + blend*(target-start), rotation @ Rotation.from_rotvec(turn*blend).as_matrix()


@dataclass(frozen=True)
class Band:
    """Which work band a human proxy uses and how its hands map onto that band.

    The rods keep the world handle->tip axis (+Y) in every band, on the rack and on the plate, so only the hand roles
    and the actor's facing change: the rod hand is the hand on the handle side of the actor, the food hand the other.
    ``forward`` = +1 when the actor faces world +X (human band), -1 when it faces -X (robot band, second human).
    ``toward_holder`` = world-Y sign from the band's board toward its skewer holder.
    ``step_to_rack``: the tray and the heater lie on the same side of the band's board (robot band), so after
    skewering the actor stands beside the tray with the rack handles behind its rod; PlaceOnRack first steps back in front of
    the board before the pick (in two-person runs no standing pose reached the notch from the tray side).
    ``holder_flipped`` (layout v4h: robot holder grips toward the robot board): the rod is taken by the hand on
    the holder's grip side (``take_hand``), presented pointing forward, handed to the rod hand and turned the rest of
    the way to the rack axis (two 90 deg wrist turns instead of one 180 deg turn).
    """

    side: str = "human"
    rod_hand: str = "r"
    food_hand: str = "l"
    forward: float = 1.0
    toward_holder: float = 1.0
    step_to_rack: bool = False
    take_hand: str = "r"
    holder_flipped: bool = False


HUMAN_BAND = Band()


def band_for(resolved: dict, side: str) -> Band:
    """Derive the band parameters from the resolved layout (no hard-coded mirror)."""
    forward = 1.0 if side == "human" else -1.0
    s = resolved["sides"][side]
    toward = float(np.sign(s["holder"]["center_xy_m"][1] - s["board"]["center_xy_m"][1])) or 1.0
    a = np.asarray(resolved["axis_xy"], float)
    right = np.array([0.0, -forward])
    rod_hand = "r" if float(np.dot(right, -a)) > 0 else "l"
    board_y = s["board"]["center_xy_m"][1]
    same_side = bool(
        np.sign(s["tray"]["center_xy_m"][1] - board_y) == np.sign(resolved["heater"]["center_xy_m"][1] - board_y)
    )
    ha = np.asarray(s["holder"].get("axis_xy", resolved["axis_xy"]), float)
    flipped = bool(float(np.dot(ha, a)) < 0)
    take_hand = "r" if float(np.dot(right, -ha)) > 0 else "l"
    return Band(
        side=side,
        rod_hand=rod_hand,
        food_hand="l" if rod_hand == "r" else "r",
        forward=forward,
        toward_holder=toward,
        step_to_rack=same_side,
        take_hand=take_hand,
        holder_flipped=flipped,
    )


def both(*steps):
    """One move with several hand targets (each step returns {side: axes} or None)."""

    def step(h):
        out = {}
        for s in steps:
            value = s(h)
            if value is None:
                return None
            out.update(value)
        return out

    return step


ARM_JOINTS = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow_pitch",
    "wrist_yaw",
    "wrist_roll",
    "wrist_pitch",
)
RELAX_RAD_PER_S = 1.2


def flat_grip_alignment_pose(position, rotation, goal_rotation, grasp_x, floor, fraction):
    """Turn an already held rod about its retained grasp point, then clear the floor (H+H second Human)."""
    position, rotation, goal_rotation = map(np.asarray, (position, rotation, goal_rotation))
    change = Rotation.from_matrix(rotation.T @ goal_rotation)
    guided = rotation @ Rotation.from_rotvec(change.as_rotvec() * float(fraction)).as_matrix()
    grip = position + rotation[:, 0] * float(grasp_x)
    centre = grip - guided[:, 0] * float(grasp_x)
    centre[2] += max(0., float(floor) - centre[2]) * float(fraction)
    return centre, guided


class MarshMotionController(SmoresMotionController):
    """The s'mores human, plus: empty arms drop to the hanging rest pose after the edge withdrawal.

    The upstream retract only projects an empty hand to the worktop edge and leaves the arm raised (in one run
    the arm stayed stretched toward the rack for 50 s while the human waited). A person lowers the arm.
    """

    def _move(self, by_hand, objects):
        """Keep only an unused empty arm gently behind the hip while the other arm works.

        Native Gr1Ik.step solves the working arm/trunk first, then relaxes the unused arm at its joint speed
        cap and checks its ordinary keep-outs. A hanging forearm clipped the table edge (p43,118.6215 s).
        A 20-degree backward shoulder rest preserves the original elbow, rather than folding the hand forward
        through the table. It does not enter the working-arm solve; idle returns use original REST.
        """
        ready = None
        if getattr(self, "check_empty_hand_withdrawal", False) and len(by_hand) == 1:
            working = next(iter(by_hand))
            if working in ("l", "r"):
                free = "r" if working == "l" else "l"
                if (self.body.held[free] is None and self.body.engaged[free] is None
                        and not any(entry[0] == free for entry in self.attached.values())):
                    ik = self.body.ik
                    address = ik._qadr(free + "_shoulder_pitch")
                    ready = (ik, address, float(ik.rest[address]))
        try:
            if ready is not None:
                ready[0].rest[ready[1]] = .35
                self._emit("flat_unused_arm_ready", hand=free, shoulder_rest_rad=.35,
                           scope="physically empty unengaged arm only; native speed/keep-outs; idle rest unchanged")
            saved = None
            path_item = next((axes.get("hh_material_path") for axes in by_hand.values()
                              if axes.get("hh_material_path")), None)
            if path_item and not self._hh_material_scope(path_item): path_item = None
            if path_item:
                saved = (self.body.save(), self.body.T.copy(), deepcopy(self.natural.pending),
                         {k: deepcopy(getattr(self.natural, k)) for k in
                          ("kind", "width", "item", "upright", "last_side", "loose", "withdrawing", "withdraw_side")
                          if hasattr(self.natural, k)})
            result = super()._move(by_hand, objects)
            guide = next((axes.get("hh_material_final") for axes in by_hand.values()
                          if axes.get("hh_material_final")), None)
            failure = (getattr(self, "last_smores_preview", None) or {}).get("native_failure") or {}
            if (result[0] is None and guide and self._hh_material_scope(guide["item"])
                    and failure.get("residual_m") and not failure.get("outside_human_range")
                    and max(failure["residual_m"].values()) <= HH_MATERIAL_PROXY_M
                    and max(failure.get("orientation_error_deg", {}).values(), default=0.) <= 5.
                    and "fixture" not in str(result[2]).lower()):
                previous = getattr(self, "placement_tolerance_m", None)
                try:
                    self.placement_tolerance_m = HH_MATERIAL_PROXY_M
                    result = super()._move(by_hand, objects)
                finally:
                    self.placement_tolerance_m = previous
                if result[0] is not None:
                    guide["proxy_used"] = True
                    self._emit("hh_human_material_arrival_proxy", item=guide["item"],
                               original_failure=failure, arrival_m=HH_MATERIAL_PROXY_M,
                               scope="HH actor1 final chocolate only; all other native limits unchanged")
            if result[0] is not None and path_item:
                check = self._hh_material_frame_sweep(path_item, result[0], self.natural.pending)
                if not check["passed"]:
                    self.body.restore(saved[0]); self.body.T = saved[1]
                    self.body.ik.set_base(saved[1]); self.natural.pending = saved[2]
                    for key, value in saved[3].items(): setattr(self.natural, key, value)
                    for key in ("kind", "width", "item", "upright", "last_side", "loose", "withdrawing", "withdraw_side"):
                        if key not in saved[3]: self.natural.__dict__.pop(key, None)
                    self.natural.reach_failure = None
                    if guide: guide.pop("proxy_used", None)
                    self._emit("hh_human_material_path_rejected", item=path_item, **check)
                    return None, None, "Human material payload path intersects an obstacle"
            return result
        finally:
            if ready is not None:
                ready[0].rest[ready[1]] = ready[2]

    def _move_relaxed_before_stepping(self, ph, by_hand, objects):
        if ph.get("hh_material_fallback"):
            return (*self._move(by_hand, objects), by_hand)
        return super()._move_relaxed_before_stepping(ph, by_hand, objects)

    def _hh_material_scope(self, item):
        return (self.container == "robot_supply_board" and self._continuous_pair_return()
                and getattr(self.engine, "materials", {}).get(item, {}).get("kind") == "chocolate"
                and item in self.attached and self.body.held[self.attached[item][0]] == item
                and len(self.attached) == 1)

    def _hh_material_obstacles(self, item):
        side = self.attached[item][0]
        hand = {self.hand_body[side]}
        for b in range(self.model.nbody):
            if int(self.model.body_parentid[b]) in hand: hand.add(b)
        return [g for g in range(self.model.ngeom) if g not in self.item_geoms[item]
                and int(self.model.geom_bodyid[g]) not in hand
                and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])]

    def _hh_material_pose_gap(self, data, item, position, rotation):
        import mujoco
        adr, _ = self.free[item]
        data.qpos[adr:adr+3] = position
        q = np.empty(4); mujoco.mju_mat2Quat(q, np.asarray(rotation).reshape(9))
        data.qpos[adr+3:adr+7] = q
        mujoco.mj_kinematics(self.model, data)
        worst = dict(gap_m=.1, payload=None, obstacle=None)
        for g in self.item_geoms[item]:
            for ob in self._hh_material_obstacles(item):
                gap = float(mujoco.mj_geomDistance(self.model, data, g, ob, .1, None))
                if gap < worst["gap_m"]:
                    worst = dict(gap_m=gap, payload=self.model.geom(g).name, obstacle=self.model.geom(ob).name)
        return worst

    def _hh_material_frame_sweep(self, item, frames, pending):
        import mujoco
        scratch = mujoco.MjData(self.model)
        scratch.qpos[:] = self.data.qpos
        scratch.mocap_pos[:] = self.data.mocap_pos; scratch.mocap_quat[:] = self.data.mocap_quat
        side, rel_p, rel_R = self.attached[item]
        worst = dict(gap_m=.1)
        for k, frame in enumerate(frames):
            for name, value in zip(self.body.names, frame):
                scratch.qpos[self.model.joint(name).qposadr[0]] = value
            if pending is not None:
                scratch.qpos[self.base_adr] = pending[0][k]
                if pending[1] is not None: scratch.qpos[self.leg_adr] = pending[1][k]
            mujoco.mj_kinematics(self.model, scratch)
            hand = self.hand_body[side]
            rotation = scratch.xmat[hand].reshape(3, 3)
            check = self._hh_material_pose_gap(scratch, item, scratch.xpos[hand]+rotation@rel_p, rotation@rel_R)
            if check["gap_m"] < worst["gap_m"]: worst = dict(frame=k, **check)
        return dict(passed=worst["gap_m"] >= -.002, worst=worst)

    def _carry(self):
        """Bounded Human grip compliance during an explicitly declared flat-rack inward carry only.

        Native joint interpolation dipped the third food 33.3 mm below the authored carry height (s42,
        101.7195 s). Keep native XY and clock; prevent the whole payload dipping into the rack within
        35 mm and 10 deg while the actual
        pinch stays within the unchanged grasp radius. Ordinary contact/release owns the final placement.
        The declaration and its measurements live in the existing phase dictionary, not controller state.
        """
        super()._carry()
        queue = getattr(self, "queue", ())
        material = queue[0].get("hh_material_placement_guide") if queue else None
        if material and material.get("proxy_used"):
            self._carry_hh_material_guide(material)
            return
        guide = queue[0].get("flat_carry_alignment") if queue else None
        if guide is None:
            return
        from cooke.human import human_eef as he
        import mujoco

        item = guide["item"]
        if item not in self.attached or self.body.held[self.attached[item][0]] != item:
            self._fail(float(self.data.time), "flat carry alignment lost its actual Human grasp")
            return
        side, relative_position, relative_rotation = self.attached[item]
        wrist_position, wrist_rotation = self._hand_pose(side)
        native_position = wrist_position + wrist_rotation @ relative_position
        native_rotation = wrist_rotation @ relative_rotation
        clock = getattr(self, "_clock_time", None)
        now = float(self.data.time if clock is None else clock)
        start = guide.setdefault("start_clock", now)
        u = float(np.clip((now - start) / .2, 0., 1.))
        blend = u*u*(3.-2.*u)
        position = native_position.copy()
        position[2] += max(0., guide["height_m"] - position[2]) * blend
        difference = Rotation.from_matrix(native_rotation.T @ np.asarray(guide["rotation"], float))
        rotation = native_rotation @ Rotation.from_rotvec(difference.as_rotvec() * blend).as_matrix()
        compliance = guide.get("retained_grasp_compliance")
        if compliance:
            if not getattr(self, "integrated_pair_grasp_compliance", False):
                self._fail(now, "retained rack grasp compliance requires the actual second Human")
                return
            position, rotation = flat_grip_alignment_pose(
                native_position, native_rotation, guide["rotation"], guide["grasp_x_m"], guide["height_m"], blend)
            initial_grip = guide.setdefault("reference_grip_local", (
                relative_position + relative_rotation[:, 0] * guide["grasp_x_m"]).copy())
            initial_rotation = guide.setdefault("reference_attachment_rotation", relative_rotation.copy())
            retained_position = wrist_rotation.T @ (position - wrist_position)
            retained_rotation = wrist_rotation.T @ rotation
            grip_shift = float(np.linalg.norm(retained_position + retained_rotation[:, 0] * guide["grasp_x_m"]
                                              - initial_grip))
            grip_turn = float(np.degrees(Rotation.from_matrix(initial_rotation.T @ retained_rotation).magnitude()))
            if (grip_shift > float(compliance["max_reference_grasp_shift_m"])
                    or grip_turn > float(compliance["max_reference_rotation_deg"])):
                self._emit("flat_retained_grasp_rejected", item=item, grasp_shift_m=grip_shift,
                           attachment_rotation_deg=grip_turn, bounds=compliance)
                self._fail(now, "retained Human rack grasp exceeded cumulative compliance bounds")
                return
            guide["maximum_reference_grasp_shift_m"] = max(guide.get("maximum_reference_grasp_shift_m", 0.), grip_shift)
            guide["maximum_reference_rotation_deg"] = max(guide.get("maximum_reference_rotation_deg", 0.), grip_turn)
        correction = float(np.linalg.norm(position - native_position))
        angle = float(np.degrees(Rotation.from_matrix(native_rotation.T @ rotation).magnitude()))
        if not compliance and np.isfinite(angle) and 10. < angle <= 20.:
            partial = Rotation.from_matrix(native_rotation.T @ rotation).as_rotvec() * (10. / angle)
            rotation = native_rotation @ Rotation.from_rotvec(partial).as_matrix()
            guide["clipped_rotation_deg"] = max(guide.get("clipped_rotation_deg", 0.), angle)
            angle = 10.
        gap = float(np.linalg.norm(self.measured_pinch(side) -
                                   (position + rotation[:, 0] * guide["grasp_x_m"])))
        if (not np.all(np.isfinite([correction, angle, gap])) or correction > .035 or angle > 10.
                or gap > he.GRAB_RADIUS_M):
            self._emit("flat_human_carry_alignment_rejected", item=item, correction_m=correction,
                       rotation_deg=angle, pinch_grasp_gap_m=gap)
            self._fail(float(self.data.time), "flat carry alignment exceeded its measured pose/grasp bounds")
            return
        address, dof = self.free[item]
        quaternion = Rotation.from_matrix(rotation).as_quat()
        self.data.qpos[address:address + 3] = position
        self.data.qpos[address + 3:address + 7] = quaternion[[3, 0, 1, 2]]
        self.data.qvel[dof:dof + 6] = 0.
        if compliance:
            self.attached[item] = (side, retained_position, retained_rotation)
        guide["maximum_correction_m"] = max(guide.get("maximum_correction_m", 0.), correction)
        guide["maximum_rotation_deg"] = max(guide.get("maximum_rotation_deg", 0.), angle)
        guide["maximum_pinch_grasp_gap_m"] = max(guide.get("maximum_pinch_grasp_gap_m", 0.), gap)
        if not guide.get("application_logged"):
            self._emit("flat_human_carry_alignment_begin", item=item, height_m=guide["height_m"],
                       maximum_allowed_correction_m=.035, maximum_allowed_rotation_deg=10.,
                       maximum_allowed_pinch_gap_m=he.GRAB_RADIUS_M, native_xy_unchanged=not bool(compliance),
                       retained_grasp_compliance=compliance, new_attachment=False)
            guide["application_logged"] = True
        mujoco.mj_kinematics(self.model, self.data)

    def _carry_hh_material_guide(self, guide):
        """Explicit bounded Human-only placement compliance; native release follows.

        State lives in the already checkpointed phase queue, as for rack carry.
        The original attachment is retained throughout the >=0.2 s blend and
        rebased only to the final measured guided pose before opening the hand.
        """
        import mujoco
        item = guide["item"]
        if not self._hh_material_scope(item):
            self._fail(float(self.data.time), "Human material guide lost its scoped owned chocolate grasp")
            return
        side, rel_p, rel_R = self.attached[item]
        wrist, wrist_R = self._hand_pose(side)
        native_p, native_R = wrist+wrist_R@rel_p, wrist_R@rel_R
        target, target_R = np.asarray(guide["target_position"], float), np.asarray(guide["target_rotation"], float)
        now = float(getattr(self, "_clock_time", None) or self.data.time)
        try:
            pinch = self.measured_pinch(side)
            if "grasp_local_xyz" not in guide:
                offset = wrist_R.T@(pinch-wrist)
                local = human_material_grasp_reference(rel_p, rel_R, offset)
                guide.update(grasp_local_xyz=local.tolist(), reference_pinch_world=pinch.tolist(),
                             reference_native_position=native_p.tolist(), reference_native_rotation=native_R.tolist(),
                             reference_relative_position=rel_p.tolist(), reference_relative_rotation=rel_R.tolist(),
                             reference_pinch_offset=offset.tolist())
            local = np.asarray(guide["grasp_local_xyz"], float)
            gap = float(np.linalg.norm(pinch-(target+target_R@local)))
            guide["target_pinch_gap_m"] = gap
            guide["nominal_target_pinch_gap_m"] = float(np.linalg.norm(pinch-(target+[0., 0., .004])))
            if not np.isfinite(gap) or gap > HH_MATERIAL_PROXY_M:
                raise SkillError("Human material target exceeds 45 mm measured owned-grasp proximity")
            if "start_clock" not in guide:
                distance = float(np.linalg.norm(target-native_p))
                angle = float(np.degrees(Rotation.from_matrix(native_R.T@target_R).magnitude()))
                steps = max(2, int(np.ceil(distance/.001)), int(np.ceil(angle)))
                scratch = mujoco.MjData(self.model); scratch.qpos[:] = self.data.qpos
                scratch.mocap_pos[:] = self.data.mocap_pos; scratch.mocap_quat[:] = self.data.mocap_quat
                worst = dict(gap_m=.1)
                for fraction in np.linspace(0., 1., steps+1):
                    position, rotation = human_material_blend(native_p, native_R, target, target_R, fraction)
                    check = self._hh_material_pose_gap(scratch, item, position, rotation)
                    if check["gap_m"] < worst["gap_m"]: worst = dict(fraction=float(fraction), **check)
                if worst["gap_m"] < -.002:
                    self._emit("hh_human_material_guide_collision", item=item, **worst)
                    raise SkillError("Human material guide path intersects an obstacle")
                guide.update(start_clock=now, start_position=native_p.tolist(), start_rotation=native_R.tolist(),
                             initial_relative_position=rel_p.tolist(), initial_relative_rotation=rel_R.tolist(),
                             planned_translation_m=distance, planned_rotation_deg=angle, checked_path_worst=worst)
                self._emit("hh_human_material_guide_begin", item=item, duration_s=HH_MATERIAL_PROXY_S,
                           translation_m=distance, rotation_deg=angle, measured_pinch_gap_m=gap,
                           grasp_local_xyz=guide["grasp_local_xyz"], nominal_target_pinch_gap_m=guide["nominal_target_pinch_gap_m"],
                           maximum_translation_m=HH_MATERIAL_PROXY_M, maximum_rotation_deg=HH_MATERIAL_PROXY_DEG,
                           approximation="HH actor1 owned chocolate only; native release/support/goal remain required")
            fraction = (now-guide["start_clock"])/HH_MATERIAL_PROXY_S
            position, rotation = human_material_blend(guide["start_position"], guide["start_rotation"],
                                                      target, target_R, fraction)
            applied_gap = human_material_pinch_gap(self.measured_pinch(side), position, rotation, local)
            nominal_applied_gap = float(np.linalg.norm(self.measured_pinch(side)-(position+[0., 0., .004])))
            correction = float(np.linalg.norm(position-native_p))
            turn = float(np.degrees(Rotation.from_matrix(native_R.T@rotation).magnitude()))
            if correction > HH_MATERIAL_PROXY_M or turn > HH_MATERIAL_PROXY_DEG:
                raise SkillError("Human material guide moved beyond its measured attachment bound")
            scratch = mujoco.MjData(self.model); scratch.qpos[:] = self.data.qpos
            scratch.mocap_pos[:] = self.data.mocap_pos; scratch.mocap_quat[:] = self.data.mocap_quat
            check = self._hh_material_pose_gap(scratch, item, position, rotation)
            if check["gap_m"] < -.002:
                self._emit("hh_human_material_guide_collision", item=item, **check)
                raise SkillError("Human material guide acquired a payload collision")
        except (SkillError, ValueError) as exc:
            self._reject_hh_material_guide(guide, str(exc))
            return
        self._hh_material_apply_pose(item, position, rotation)
        guide.update(last_position=position.tolist(), last_rotation=rotation.tolist(),
                     maximum_correction_m=max(guide.get("maximum_correction_m", 0.), correction),
                     maximum_rotation_deg=max(guide.get("maximum_rotation_deg", 0.), turn),
                     maximum_pinch_gap_m=max(guide.get("maximum_pinch_gap_m", 0.), applied_gap),
                     maximum_target_pinch_gap_m=max(guide.get("maximum_target_pinch_gap_m", 0.), gap),
                     maximum_nominal_pinch_gap_m=max(guide.get("maximum_nominal_pinch_gap_m", 0.), nominal_applied_gap),
                     finished=bool(fraction >= 1.))

    def _reject_hh_material_guide(self, guide, reason):
        cleanup_error = None
        if "last_position" in guide:
            try:
                self._hh_material_apply_pose(guide["item"], guide["last_position"], guide["last_rotation"])
                self._finish_hh_material_guide(guide, interrupted=True)
            except (SkillError, ValueError) as exc:
                cleanup_error = str(exc)
        message = reason if cleanup_error is None else reason+"; guide cleanup rejected: "+cleanup_error
        self._fail(float(self.data.time), message)
        if cleanup_error is not None and not self.failed:
            self.block(message)

    def _hh_material_apply_pose(self, item, position, rotation):
        import mujoco
        adr, dof = self.free[item]
        quaternion = Rotation.from_matrix(rotation).as_quat()
        self.data.qpos[adr:adr+3] = position
        self.data.qpos[adr+3:adr+7] = quaternion[[3, 0, 1, 2]]
        self.data.qvel[dof:dof+6] = 0.
        mujoco.mj_kinematics(self.model, self.data)

    def _finish_hh_material_guide(self, guide, *, interrupted=False):
        if not guide.get("proxy_used") or guide.get("rebased"):
            return
        if not interrupted and not guide.get("finished"):
            raise SkillError("Human material release attempted before the continuous placement blend finished")
        item = guide["item"]
        if not self._hh_material_scope(item):
            raise SkillError("Human material guide cannot rebase an unowned grasp")
        import mujoco
        mujoco.mj_kinematics(self.model, self.data)
        side = self.attached[item][0]
        wrist, wrist_R = self._hand_pose(side)
        body = self.body_id[item]
        position, rotation = self.data.xpos[body].copy(), self.data.xmat[body].reshape(3, 3).copy()
        human_material_pinch_gap(self.measured_pinch(side), position, rotation, guide["grasp_local_xyz"])
        self.attached[item] = (side, wrist_R.T@(position-wrist), wrist_R.T@rotation)
        guide["rebased"] = True
        self._emit("hh_human_material_guide_end", item=item, new_attachment=False, interrupted=interrupted,
                   elapsed_s=float((getattr(self, "_clock_time", None) or self.data.time)-guide["start_clock"]),
                   maximum_correction_m=guide.get("maximum_correction_m", 0.),
                   maximum_rotation_deg=guide.get("maximum_rotation_deg", 0.),
                   maximum_pinch_gap_m=guide.get("maximum_pinch_gap_m", 0.),
                   maximum_target_pinch_gap_m=guide.get("maximum_target_pinch_gap_m", 0.),
                   maximum_nominal_pinch_gap_m=guide.get("maximum_nominal_pinch_gap_m", 0.))

    def _empty_arm_table_intrusions(self, sides=("l", "r"), *, measured=False, preview_data=None):
        """Flat-only hand extents below the tabletop footprint or forearm crossing its slab, in H metres.

        A hand wholly below the slab has positive mesh distance despite its forearm crossing the top. Use
        the existing fixture boxes and full hand/forearm bounds; allow at most 3 mm of superficial overlap.
        """
        if not getattr(self, "check_empty_hand_withdrawal", False):
            return set()
        if self.attached or any(self.body.held[s] is not None for s in self.body.held):
            return set()
        top, _ = self.body.table
        slabs = [(lo, hi) for lo, hi in self.natural.fixtures
                 if abs(float(hi[2]) - top) < .03 and float(lo[2]) < top - .005]
        if not slabs:
            return set()
        m, d = (self.model, self.data) if measured else (self.body.ik.m, self.body.ik.d)
        if preview_data is not None:
            d = preview_data
        blocked = set()
        for side in sides:
            if self.body.held[side] is not None or any(v[0] == side for v in self.attached.values()):
                continue
            elbow = int(m.jnt_bodyid[m.joint(side + "_elbow_pitch").id])
            hand = m.body(side + "_hand_pitch").id
            descendants, fingers = {elbow}, {hand}
            for b in range(elbow + 1, m.nbody):
                if int(m.body_parentid[b]) in descendants:
                    descendants.add(b)
                if int(m.body_parentid[b]) in fingers:
                    fingers.add(b)
            for g in range(m.ngeom):
                body_id = int(m.geom_bodyid[g])
                if body_id not in descendants:
                    continue
                R = d.geom_xmat[g].reshape(3, 3)
                centre = d.geom_xpos[g] + R @ m.geom_aabb[g, :3]
                if measured:
                    centre, R = self.frame.point(centre), self.frame.rotation(R)
                else:
                    centre = self.body.T[:3, :3] @ centre + self.body.T[:3, 3]
                    R = self.body.T[:3, :3] @ R
                half = np.abs(R) @ m.geom_aabb[g, 3:]
                lo, hi = centre - half, centre + half
                for lower, upper in slabs:
                    xy = bool(np.all(lo[:2] < upper[:2] - .003) and np.all(hi[:2] > lower[:2] + .003))
                    through = float(lo[2]) < float(upper[2]) - .003 and float(hi[2]) > float(lower[2]) + .003
                    below_inside = body_id in fingers and float(lo[2]) < top - .003
                    if xy and (through or below_inside):
                        blocked.add(side)
                        break
                if side in blocked:
                    break
        return blocked

    def _empty_arm_return_path_clear(self, frames):
        """Check every native return frame, allowing an initially bad arm only to leave its current overlap."""
        if not getattr(self, "check_empty_hand_withdrawal", False):
            return True
        import mujoco

        preview = mujoco.MjData(self.model)
        preview.qpos[:] = self.data.qpos
        preview.mocap_pos[:] = self.data.mocap_pos
        preview.mocap_quat[:] = self.data.mocap_quat
        mujoco.mj_kinematics(self.model, preview)
        previous = self._empty_arm_table_intrusions(measured=True, preview_data=preview)
        pending = self.natural.pending
        for k, frame in enumerate(frames):
            for name, value in zip(self.body.names, frame):
                preview.qpos[self.model.joint(name).qposadr[0]] = value
            if pending is not None:
                preview.qpos[self.base_adr] = pending[0][k]
                if pending[1] is not None:
                    preview.qpos[self.leg_adr] = pending[1][k]
            mujoco.mj_kinematics(self.model, preview)
            current = self._empty_arm_table_intrusions(measured=True, preview_data=preview)
            if current - previous:
                self._emit("marsh_empty_hand_return_path_rejected", frame=k, hands=sorted(current - previous))
                return False
            previous &= current
        return not previous

    def withdraw_targets(self, sides=("l", "r"), *, measured=False):
        goals = super().withdraw_targets(sides, measured=measured)
        for side in self._empty_arm_table_intrusions(sides, measured=measured):
            if side in goals:
                continue
            from cooke.human import human_eef as he
            from cooke.human import scripted_human as sh
            top, edge = self.body.table
            p = (self.frame.point(self.measured_pinch(side)) if measured else self.body.pinch(side).copy())
            p[1], p[2] = edge + sh.EDGE_CLEARANCE + he.UNREACHABLE_M, max(
                float(p[2]), top + sh.EDGE_CLEARANCE + he.UNREACHABLE_M)
            goals[side] = dict(zip(("x", "y", "z"), map(float, p)))
            goals[side]["clearance"] = (float(p[1]), float(p[2]))
        mode = getattr(self, "_empty_hand_withdraw_plan", None)
        if measured or mode is None or not goals:
            return goals
        from cooke.human import human_eef as he
        from cooke.human import scripted_human as sh

        top, edge = self.body.table
        for side in sides:
            if self.body.held[side] is not None or any(v[0] == side for v in self.attached.values()):
                continue
            if side in goals and mode != "clear":
                continue
            p = self.body.pinch(side).copy()
            if mode == "clear":
                p[1], p[2] = edge + sh.EDGE_CLEARANCE + he.UNREACHABLE_M, max(
                    p[2], top + sh.EDGE_CLEARANCE + he.UNREACHABLE_M)
            goals[side] = dict(zip(("x", "y", "z"), map(float, p)))
            if mode == "clear":
                goals[side]["clearance"] = (float(p[1]), float(p[2]))
        return goals

    def _checked_empty_hand_retract_frames(self):
        """Task opt-in: keep initially clear empty hands safe through the whole-body retreat.

        Retry once from the original planner state with all empty hands beyond the existing front boundary.
        Rejected trials never reach playback; carried hands retain the parent's measured-pose constraints.
        """
        import mujoco

        body, natural = self.body, self.natural
        saved, transform = body.save(), body.T.copy()
        pending = deepcopy(natural.pending)
        previous = getattr(self, "_empty_hand_withdraw_plan", None)
        try:
            for attempt, mode in enumerate(("hold", "clear"), 1):
                if attempt > 1:
                    body.T = transform.copy()
                    body.ik.set_base(transform)
                    body.restore(saved)
                    natural.pending = deepcopy(pending)
                self._empty_hand_withdraw_plan = mode
                frames = super()._retract_frames()
                self._empty_hand_withdraw_plan = None
                remaining = self.withdraw_targets(measured=False)
                self._emit("marsh_empty_hand_withdraw_endpoint", attempt=attempt, mode=mode,
                           planned=frames is not None, uncleared=list(remaining))
                if frames is not None and not remaining and self._empty_arm_return_path_clear(frames):
                    return frames
            body.T = transform.copy()
            body.ik.set_base(transform)
            body.restore(saved)
            natural.pending = pending
            mujoco.mj_kinematics(body.ik.m, body.ik.d)
            self._emit("withdraw_blocked", reason="both empty hands could not clear after two native plans")
            return None
        except Exception:
            body.T = transform.copy()
            body.ik.set_base(transform)
            body.restore(saved)
            natural.pending = pending
            raise
        finally:
            self._empty_hand_withdraw_plan = previous

    def _retract_frames(self) -> list | None:
        if (getattr(self, "check_empty_hand_withdrawal", False) and not self.attached
                and all(self.body.held[s] is None for s in "lr")):
            if getattr(self, "empty_return_at_worktop", False):
                frames = self._worktop_empty_return_frames()
                if frames is not None:
                    return frames
            frames = self._neutral_empty_return_frames()
            if frames is not None or not self._continuous_pair_return():
                return frames
            return self._tabletop_then_neutral_return_frames()
        return self._relaxed_retract_frames()

    def _worktop_empty_return_frames(self):
        """Task opt-in (runtime.yaml skills.empty_return_at_worktop): stay at the worktop.

        After an atomic the empty Human withdraws its hands with the checked native withdrawal and relaxes them only
        as far as the tabletop allows, keeping its stance, instead of the geometry-derived backward gait to full
        neutral arms (about 0.4 m back, then 0.4 m forward again at the next grasp: an ingredient-mat Solo run, after every
        board atomic). The next atomic moves the stance only when its own work point needs it. Every check of the
        relaxed retract is kept (checked withdrawal endpoints, tabletop intrusion along the arm drop, return path);
        if it cannot be planned, the caller falls back to the neutral return. Planning state is restored on failure.
        """
        import mujoco

        body, nat = self.body, self.natural
        saved, transform, pending = body.save(), body.T.copy(), deepcopy(nat.pending)
        start = np.asarray(nat.stance(), float).copy()
        try:
            frames = self._relaxed_retract_frames()
            if frames is not None and not self._empty_arm_return_path_clear(frames):
                frames = None
        except ValueError as exc:
            self._emit("marsh_worktop_return_rejected", reason=str(exc))
            frames = None
        if frames is None:
            body.T = transform.copy()
            body.ik.set_base(transform)
            body.restore(saved)
            nat.pending = pending
            mujoco.mj_kinematics(body.ik.m, body.ik.d)
            return None
        for side in "lr":
            body.engaged[side] = None
        end = np.asarray(nat.stance(), float)
        self._emit("marsh_empty_return_at_worktop", frames=len(frames),
                   stance_move_m=float(np.linalg.norm(end[:2] - start[:2])),
                   scope="empty Human only; checked native withdrawal and bounded arm relax; stance kept")
        return frames

    def _continuous_pair_return(self):
        """The full continuous Human+Human station only; solo and H+R keep their existing path."""
        import mujoco

        return (bool(getattr(getattr(self, "engine", None), "resolved", {}).get("continuous_worktop"))
                and mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "other__base") >= 0)

    def _tabletop_then_neutral_return_frames(self):
        """Fold empty hands behind the checked edge before the ordinary bounded neutral return.

        The full1120mm station made the direct relaxation require667mm of backward
        gait (HH first bottom cracker), beyond the existing550mm motion budget;
        its larger-gait counterfactual also met a fixture. Reuse the upstream
        checked retraction first, preserving every original path/foot/skin guard.
        All planning state is restored on failure; live physics is never written.
        """
        import math
        import mujoco

        body, nat = self.body, self.natural
        saved, transform, pending = body.save(), body.T.copy(), deepcopy(nat.pending)
        held_legs = self.hold_legs.copy()
        initial_base = self.data.qpos[self.base_adr].copy()
        initial_legs = self.data.qpos[self.leg_adr].copy()
        accepted = False

        def arrays(frames, plan, base, legs):
            count = len(frames)
            bases = np.repeat(np.asarray(base)[None, :], count, axis=0)
            joints = np.repeat(np.asarray(legs)[None, :], count, axis=0)
            if plan is not None:
                if plan[0] is not None:
                    bases = np.asarray(plan[0]).copy()
                if plan[1] is not None:
                    joints = np.asarray(plan[1]).copy()
            if len(bases) != count or len(joints) != count:
                raise ValueError("empty return base/leg frames do not match arm frames")
            return bases, joints

        try:
            nat.pending = None
            retract = self._checked_empty_hand_retract_frames()
            if retract is None:
                return None
            rb, rl = arrays(retract, nat.pending, initial_base, initial_legs)
            end_base, end_legs = (rb[-1], rl[-1]) if len(retract) else (initial_base, initial_legs)
            self.hold_legs = end_legs.copy()
            nat.pending = None
            neutral = self._neutral_empty_return_frames()
            if neutral is None:
                return None
            nb, nl = arrays(neutral, nat.pending, end_base, end_legs)
            frames = list(retract) + list(neutral)
            bases, legs = np.concatenate([rb, nb]), np.concatenate([rl, nl])
            stances = []
            rel = nat.pelvis0[:2] - nat.base0[:2]
            for base in bases:
                dyaw = float(base[2] - nat.base0[2])
                c, s = math.cos(dyaw), math.sin(dyaw)
                pelvis = np.array([base[0] + c*rel[0] - s*rel[1], base[1] + s*rel[0] + c*rel[1], 0.])
                xy = self.frame.point(pelvis)[:2]
                stances.append([*xy, nat.yaw0 + dyaw, *nat.stance()[3:]])
            nat._check_path(np.asarray(stances), frames, legs)
            nat.pending = (bases, legs)
            if not self._empty_arm_return_path_clear(frames):
                raise ValueError("stitched empty return would newly enter the tabletop footprint")
            self._emit("marsh_empty_return_tabletop_first", retract_frames=len(retract),
                       neutral_frames=len(neutral), scope="continuous HH; empty hands; original return budget and guards")
            accepted = True
            return frames
        except ValueError as exc:
            self._emit("withdraw_blocked", reason=str(exc))
            return None
        finally:
            self.hold_legs = held_legs
            if not accepted:
                body.T = transform.copy()
                body.ik.set_base(transform)
                body.restore(saved)
                nat.pending = pending
                mujoco.mj_kinematics(body.ik.m, body.ik.d)

    def _neutral_empty_return_frames(self):
        """A geometry-derived native backward retreat, then bounded neutral arms/waist; empty Humans only.

        Forecast the whole neutral curve, rather than dropping a low hand through the table or keeping raised
        fists indefinitely. Retreat uses the existing s'mores proposal budget, in <=15 cm segments:
        a single 36 cm gait raised
        the upper-thigh skin 10 mm into the counter edge. Shorter segments preserve every original body/foot guard.
        """
        import math
        import mujoco
        from cooke.human import scripted_human as sh

        body, nat, ik = self.body, self.natural, self.body.ik
        saved, transform, pending = body.save(), body.T.copy(), deepcopy(nat.pending)
        names = [*sh.WAIST, *(f"{side}_{joint}" for side in "lr" for joint in ARM_JOINTS)]
        adrs = np.array([ik._qadr(name) for name in names], int)

        def curve():
            start, goal = ik.d.qpos.copy(), ik.d.qpos.copy()
            goal[adrs] = ik.rest[adrs]
            delta = float(np.max(np.abs(goal[adrs] - start[adrs])))
            n = max(1, int(math.ceil(1.5 * delta / RELAX_RAD_PER_S / sh.IK_DT)))
            frames = []
            for k in range(1, n + 1):
                u = k / n
                ik.d.qpos[adrs] = start[adrs] + (goal[adrs] - start[adrs]) * (u*u*(3-2*u))
                mujoco.mj_kinematics(ik.m, ik.d)
                frames.append(body.joints())
            return frames

        try:
            arm_bodies = set()
            for side in "lr":
                root = int(ik.m.jnt_bodyid[ik.m.joint(side + "_elbow_pitch").id])
                subtree = {root}
                for b in range(root + 1, ik.m.nbody):
                    if int(ik.m.body_parentid[b]) in subtree:
                        subtree.add(b)
                arm_bodies |= subtree
            geoms = [g for g in range(ik.m.ngeom) if int(ik.m.geom_bodyid[g]) in arm_bodies]
            top, edge = body.table
            retreat = 0.0
            forecast = [body.joints(), *curve()]
            for frame in forecast:
                ik.d.qpos[body.qadr] = frame
                mujoco.mj_kinematics(ik.m, ik.d)
                for g in geoms:
                    R = ik.d.geom_xmat[g].reshape(3, 3)
                    center = ik.d.geom_xpos[g] + R @ ik.m.geom_aabb[g, :3]
                    center = transform[:3, :3] @ center + transform[:3, 3]
                    R = transform[:3, :3] @ R
                    lower = center - np.abs(R) @ ik.m.geom_aabb[g, 3:]
                    if lower[2] < top - .003:
                        retreat = max(retreat, edge + .008 - float(lower[1]))
            body.restore(saved)
            travel_budget = float(getattr(self, "placement_stance_limit_m", None) or .55)
            if retreat > travel_budget:
                raise ValueError(f"neutral empty-arm return needs {retreat:.3f} m, beyond its {travel_budget:.2f} m bound")
            walk = []
            walking = None
            if retreat > 1e-3:
                start = np.asarray(nat.stance(), float).copy()
                goal = start.copy()
                goal[:2] -= retreat * np.array([np.cos(goal[2]), np.sin(goal[2])])
                segments = max(1, int(math.ceil(retreat / .15)))
                bases, leg_segments = [], []
                for j in range(1, segments + 1):
                    part = self._forced_stance_frames_once(start + (goal - start) * j / segments)
                    if not part:
                        continue
                    bases.append(nat.pending[0].copy())
                    leg_segments.append(nat.pending[1].copy())
                    walk.extend(part)
                if walk:
                    walking = (np.concatenate(bases), np.concatenate(leg_segments))
            neutral = curve()
            stance = np.asarray(nat.stance(), float)
            legs = walking[1][-1] if walking is not None and walking[1] is not None else self.hold_legs
            leg_tail = np.repeat(np.asarray(legs)[None, :], len(neutral), axis=0)
            nat._check_path(np.repeat(stance[None, :], len(neutral), axis=0), neutral, leg_tail)
            base_tail = np.repeat(np.asarray(nat.base_q(stance))[None, :], len(neutral), axis=0)
            if walking is not None:
                base_tail = np.concatenate([walking[0], base_tail])
                leg_head = walking[1] if walking[1] is not None else np.repeat(np.asarray(legs)[None, :], len(walk), axis=0)
                leg_tail = np.concatenate([leg_head, leg_tail])
            nat.pending = (base_tail, leg_tail)
            frames = list(walk) + neutral
            if not self._empty_arm_return_path_clear(frames):
                raise ValueError("neutral empty-arm return would newly enter the tabletop footprint")
            for side in "lr":
                body.engaged[side] = None
            self._emit("marsh_empty_return_neutral", retreat_m=retreat, walk_frames=len(walk),
                       neutral_frames=len(neutral), max_joint_speed_rad_s=RELAX_RAD_PER_S,
                       assistance="empty Human only; geometry-derived native backward gait then neutral waist/arms")
            return frames
        except ValueError as exc:
            body.T = transform.copy()
            ik.set_base(transform)
            body.restore(saved)
            nat.pending = pending
            self._emit("withdraw_blocked", reason=str(exc))
            return None

    def _relaxed_retract_frames(self) -> list | None:
        import math

        import mujoco

        from cooke.human import scripted_human as sh

        planned = (self._checked_empty_hand_retract_frames() if getattr(self, "check_empty_hand_withdrawal", False)
                   else super()._retract_frames())
        if planned is None:
            return None
        frames = list(planned)
        body, ik = self.body, self.body.ik
        sides = [s for s in "lr" if body.held[s] is None and not any(v[0] == s for v in self.attached.values())]
        adrs = []
        for s in sides:
            for joint in ARM_JOINTS:
                try:
                    adrs.append(ik._qadr(f"{s}_{joint}"))
                except Exception:
                    continue
        if not adrs:
            return frames
        start = ik.d.qpos.copy()
        goal = start.copy()
        goal[adrs] = ik.rest[adrs]
        delta = float(np.max(np.abs(goal[adrs] - start[adrs])))
        n = int(math.ceil(1.5 * delta / RELAX_RAD_PER_S / sh.IK_DT))
        if n <= 0:
            return frames
        for k in range(1, n + 1):
            u = k / n
            s = u * u * (3 - 2 * u)
            ik.d.qpos[adrs] = start[adrs] + (goal[adrs] - start[adrs]) * s
            mujoco.mj_kinematics(ik.m, ik.d)
            if self._empty_arm_table_intrusions(sides):
                ik.d.qpos[:] = start
                mujoco.mj_kinematics(ik.m, ik.d)
                self._emit("marsh_empty_arm_relax_deferred", hands=sides, rejected_frame=k,
                           reason="empty hand/forearm would enter the tabletop footprint along the arm drop")
                return frames[:len(planned)]
            frames.append(body.joints())
        if self.withdraw_targets(sides, measured=False):
            ik.d.qpos[:] = start
            mujoco.mj_kinematics(ik.m, ik.d)
            self._emit("marsh_empty_arm_relax_deferred", hands=sides,
                       reason="relaxed endpoint would reenter the empty-hand clearance envelope")
            return frames[:-n]
        for s in sides:
            body.engaged[s] = None
        pending = getattr(self.natural, "pending", None)
        if pending is not None and pending[0] is not None and len(pending[0]):
            base, legs = pending
            extra = len(frames) - len(base)
            if extra > 0:
                base = np.concatenate([np.asarray(base), np.repeat(np.asarray(base)[-1:], extra, axis=0)])
                if legs is not None:
                    legs = np.concatenate([np.asarray(legs), np.repeat(np.asarray(legs)[-1:], extra, axis=0)])
                self.natural.pending = (base, legs)
        self._emit("marsh_empty_arm_relax", hands=sides, frames=n, max_joint_delta_rad=delta)
        return frames

    def forced_stance_frames(self, goal) -> list:
        if (getattr(self, "neutral_empty_walk", False) and not self.attached
                and all(self.body.held[s] is None for s in "lr")):
            return self._empty_walk_with_neutral_fallback(goal)
        return self._forced_stance_frames_once(goal)

    def _empty_walk_with_neutral_fallback(self, goal):
        """Flat opt-in: only a fixture-blocked empty walk gets visible neutral body preparation.

        Reuse calibrated rest joints, the existing bounded arm speed and the ordinary native gait/path checks.
        The scene is never changed while planning; the prefix plays through the same human pose driver as the walk.
        """
        import math
        import mujoco
        from cooke.human import scripted_human as sh

        body, nat, ik = self.body, self.natural, self.body.ik
        saved, transform, pending = body.save(), body.T.copy(), deepcopy(nat.pending)

        def restore():
            body.T = transform.copy()
            ik.set_base(transform)
            body.restore(saved)
            nat.pending = deepcopy(pending)

        try:
            try:
                return self._forced_stance_frames_once(goal)
            except ValueError as exc:
                if "human body would intersect a fixture" not in str(exc):
                    raise
                reason = str(exc)
            restore()
            start_stance = np.asarray(nat.stance(), float).copy()
            names = [*sh.WAIST, *(f"{s}_{joint}" for s in "lr" for joint in ARM_JOINTS)]
            adrs = np.array([ik._qadr(name) for name in names], int)
            q0, q1 = ik.d.qpos.copy(), ik.d.qpos.copy()
            q1[adrs] = ik.rest[adrs]
            delta = float(np.max(np.abs(q1[adrs] - q0[adrs])))
            if delta < 1e-3:
                raise ValueError(reason)
            n = max(4, int(math.ceil(1.5 * delta / RELAX_RAD_PER_S / sh.IK_DT)))
            neutral = []
            for k in range(1, n + 1):
                u = k / n
                ik.d.qpos[adrs] = q0[adrs] + (q1[adrs] - q0[adrs]) * (u*u*(3-2*u))
                mujoco.mj_kinematics(ik.m, ik.d)
                neutral.append(body.joints())
            stances = np.repeat(start_stance[None, :], n, axis=0)
            legs = np.repeat(np.asarray(self.hold_legs)[None, :], n, axis=0)
            nat._check_path(stances, neutral, legs)
            neutral_state = body.save()
            try:
                walk = self._forced_stance_frames_once(goal)
            except ValueError as exc:
                if "human body would intersect a fixture" not in str(exc):
                    raise
                body.T = transform.copy()
                ik.set_base(transform)
                body.restore(neutral_state)
                backoff = np.asarray(goal, float).copy()
                backoff[:2] -= 0.05 * np.array([np.cos(nat.home[2]), np.sin(nat.home[2])])
                walk = self._forced_stance_frames_once(backoff)
                self._emit("marsh_empty_walk_backoff", requested=np.asarray(goal).tolist(),
                           attempted=backoff.tolist(), resulting=np.asarray(nat.stance()).tolist(), backoff_m=0.05)
            base = np.repeat(np.asarray(nat.base_q(start_stance))[None, :], n, axis=0)
            walking = nat.pending
            if walk and walking is not None:
                base = np.concatenate([base, walking[0]])
                tail_legs = walking[1] if walking[1] is not None else np.repeat(legs[-1:], len(walk), axis=0)
                legs = np.concatenate([legs, tail_legs])
            nat.pending = (base, legs)
            self._emit("marsh_empty_walk_neutral", frames=n, walk_frames=len(walk),
                       max_joint_delta_rad=delta, max_joint_speed_rad_s=RELAX_RAD_PER_S, reason=reason,
                       assistance="human-only continuous empty arms/waist preparation before checked gait")
            return neutral + list(walk)
        except Exception:
            restore()
            raise

    def _forced_stance_frames_once(self, goal) -> list:
        """Walk to an explicit stance ``goal`` = [x, y, yaw] (H frame) with the arms held at their current
        body-relative pose (held items move with the hands, as in the upstream stance step).

        Same gait, foot solve and path check as ``NaturalMotion.stance_frames``, but the goal is given instead of
        planned: that planner skips the step whenever the target already counts as in reach. A failed foot solve or
        path check at 100/75/50 % of the way raises; it never turns into a base glide.
        """
        from cooke.human.natural_human import min_jerk, step_frames

        nat = self.natural
        start = np.asarray(nat.stance(), float)
        goal = np.asarray(goal, float)
        if len(goal) < len(start):
            goal = np.r_[goal, start[len(goal):]]
        if np.linalg.norm(goal[:2] - start[:2]) < 0.02 and abs(goal[2] - start[2]) < 0.02:
            self._emit("marsh_forced_walk", start=start.tolist(), to=start.tolist(), frames=0, skipped="at goal")
            return []
        nat.pending = None
        last = None
        for fraction in (1.0, 0.75, 0.5):
            candidate = start + fraction * (goal - start)
            n = step_frames(
                float(np.linalg.norm(candidate[:2] - start[:2])),
                float(candidate[2] - start[2]),
                nat.d.slowdown,
                nat.sh.IK_DT,
            )
            stances = start + min_jerk(n + 1)[1:, None] * (candidate - start)
            legs = nat._legs(stances)
            frames = [nat.body.joints() for _ in stances]
            try:
                nat._check_path(stances, frames, legs)
            except ValueError as exc:
                last = exc
                continue
            break
        else:
            raise ValueError(f"no checked walk toward {goal.round(3).tolist()}: {last}")
        nat.pending = (np.array([nat.base_q(s) for s in stances]), legs)
        nat.set_stance(candidate)
        for s in "lr":
            if nat.body.engaged[s] is not None:
                nat.body.engaged[s] = nat.body.pinch(s).copy()
        nat.steps.append(dict(start=start.tolist(), to=candidate.tolist(), frames=n, footsteps=True, forced=True))
        self._emit(
            "marsh_forced_walk",
            start=start.tolist(),
            to=candidate.tolist(),
            goal=goal.tolist(),
            fraction=fraction,
            frames=n,
        )
        return frames

    def force_next_stance(self, goal):
        """Decide the next upstream ``stance`` phase (see :meth:`_start`): walk to ``goal`` (H stance), or stay put
        when ``goal`` is None. Returns the current pelvis point so the phase's own target is never planned."""
        self._forced_goal = None if goal is None else np.asarray(goal, float)
        self._forced_armed = True
        return self.data.xpos[self.model.body("base").id].copy()

    def _start(self, now):
        super()._start(now)
        self._forced_goal, self._forced_armed = None, False
        planned = self.natural.stance_frames

        def stance_frames(target, side, max_step=0.55, goal=None, max_speed=None, *, purpose="reach"):
            if self._forced_armed:
                goal, self._forced_goal, self._forced_armed = self._forced_goal, None, False
                return [] if goal is None else self.forced_stance_frames(goal)
            return planned(target, side, max_step, goal=goal, max_speed=max_speed, purpose=purpose)

        self.natural.stance_frames = stance_frames


class MarshMotionExecution(SmoresMotionExecution):
    """Carry a human-welded marshmallow with its held rod (marsh names; the s'mores version keys on its own).

    ``side`` selects the band's supply names; ``owner`` is the ContactPolicy owner (unique per human in H+H).
    """

    def __init__(self, human, contact_policy, *, side="human", owner="smores_human"):
        from .motion import HumanJointTrajectory

        self.human, self.policy, self.side = human, contact_policy, side
        self.pose = HumanJointTrajectory(human.model, human.data)
        contact_policy.bind(owner, human)

    def carry_mounted_payloads(self):
        import mujoco

        h, m, d = self.human, self.human.model, self.human.data
        side = getattr(self, "side", "human")
        mujoco.mj_kinematics(m, d)
        for eq in range(m.neq):
            if not d.eq_active[eq] or int(m.eq_type[eq]) != int(mujoco.mjtEq.mjEQ_WELD):
                continue
            rod, food = int(m.eq_obj1id[eq]), int(m.eq_obj2id[eq])
            rod_name = (m.body(rod).name or "").removeprefix("prop_")
            food_name = (m.body(food).name or "").removeprefix("prop_")
            sides = getattr(self, "sides", (side,))
            if not any(
                rod_name.startswith(f"{b}_skewer_") and food_name.startswith(f"{b}_marshmallow_") for b in sides
            ):
                continue
            if rod_name not in h.attached or food_name in h.attached:
                continue
            joint = int(m.body_jntadr[food])
            address, dof = int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint])
            rotation = d.xmat[rod].reshape(3, 3)
            relative = Rotation.from_quat(m.eq_data[eq, [7, 8, 9, 6]]).as_matrix()
            quaternion = Rotation.from_matrix(rotation @ relative).as_quat()
            d.qpos[address : address + 3] = d.xpos[rod] + rotation @ m.eq_data[eq, 3:6]
            d.qpos[address + 3 : address + 7] = quaternion[[3, 0, 1, 2]]
            d.qvel[dof : dof + 6] = 0.0


class MarshSkills(SmoresSkills):
    """``band`` (default: the human band, unchanged solo behaviour) parameterises the supply side, the hand roles and
    the facing-dependent offsets; ``mirror_models`` are other name views of the same physics (H+H second human): the
    kinematic weld is written into every view so the stepping model sees it."""

    def __init__(self, model, data, resolved, surface, human, runtime, band: Band | None = None, mirror_models=()):
        self.model, self.data, self.human, self.runtime = model, data, human, runtime
        self.resolved, self.surface = resolved, float(surface)
        self.band = band or HUMAN_BAND
        self.mirror_models = tuple(mirror_models)
        self.config, self.g = {}, {}
        sk = resolved["skewer"]
        self.mount_x = float(sk["local_sites_x_m"]["mount"])
        self.tip_x = float(sk["local_sites_x_m"]["tip"])
        self.half_len = float(sk["length_m"]) / 2
        self.mr = float(resolved["marshmallow"]["radius_m"])
        self.mh = float(resolved["marshmallow"]["height_m"])
        side = self.band.side
        for item in human.items:
            if "_skewer_" in item:
                human.grab_points[item] = lambda item=item: self.site(item + "_grasp")
            elif "_marshmallow_" in item:
                human.grab_points[item] = lambda item=item: self.site(item + "_mount") + [0, 0, 0.004]

    def band_side(self):
        return self.resolved["sides"][self.band.side]

    def w(self, rel):
        return np.array([rel[0], rel[1], rel[2] + self.surface], float)

    def axis(self):
        return R_AXIS[:, 0]

    def board_food_point(self):
        b = self.band_side()["board"]
        top = self.w(b["top_xyz_m"])
        half_y = b["size_xyz_m"][1] / 2
        return top + [0.0, half_y - self.mr - 0.012, self.mh / 2]

    def rod_center_for_mount(self, food_point):
        return np.asarray(food_point) - self.axis() * self.mount_x

    def rack_target(self, groove):
        slot = self.resolved["rack"]["slots"][groove - 1]
        return self.w(slot["skewer_center_xyz_m"])

    def plate_target(self, slot):
        s = self.resolved["plating_slots"][slot - 1]
        return self.w(s["skewer_center_xyz_m"])

    def lane(self, name, skewer, goal, clear=None, legs=3):
        """Carry the held rod along a clear lane: rise vertically to ``clear`` (default: the higher of now and the
        goal), then move laterally in ``legs`` short legs at that height, then to the goal. Short legs keep the
        joint-space playback close to the straight line (one long walking move dipped a rod 10 mm into the counter)."""
        state = {}

        def leg(j, held=False):
            def target(h):
                if "start" not in state:
                    start, end = self.position(skewer), np.asarray(goal(h), float)
                    z = (max(start[2], end[2]) if clear is None else max(start[2], float(clear))) + 0.05
                    state.update(start=start, end=end, z=z)
                s, e, z = state["start"], state["end"], state["z"]
                if j == 0:
                    return np.array([s[0], s[1], z])
                if j <= legs:
                    p = s + (e - s) * j / legs
                    return np.array([p[0], p[1], z])
                return e

            return self.object_to(skewer, target, object_rotation=R_AXIS)

        return self.steps(name, [leg(j) for j in range(legs + 2)], item=skewer)

    def corners(self, item):
        """World corners of the item body's geom bounding boxes (the payload a held item carries)."""
        m, d = self.model, self.data
        body = m.body(PREFIX + item).id
        points = []
        for g in range(int(m.body_geomadr[body]), int(m.body_geomadr[body]) + int(m.body_geomnum[body])):
            centre, half = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
            local = centre + signs * half
            points.append(local @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
        return np.concatenate(points)

    def clear_of(self, step, item, floor_z):
        """Attach the team payload-clearance contract (natural_human.solve_clear) to a step that
        carries ``item``: every solved IK waypoint keeps the item's lowest corner above world ``floor_z``. IK is a
        weighted fit, so a far sideways reach can solve the hand well below the requested height."""

        def wrapped(h):
            out = step(h)
            if out is None:
                return None
            side = h.holding(item)
            if side in out:
                wrist, rotation = h._hand_pose(side)
                out[side] = dict(
                    out[side],
                    payload_clearance=dict(
                        vertices=((self.corners(item) - wrist) @ rotation).tolist(),
                        floor=float(h.frame.point([0.0, 0.0, floor_z])[2]),
                    ),
                )
            return out

        return wrapped

    def pair_lane(self, name, food, skewer, goal, rod_for, legs=4, rise=0.06, floor_z=None):
        """Both hands carry along a raised lane: the left-hand food rises ``rise`` above the higher end, crosses in
        ``legs`` short legs at that height, then lowers onto ``goal``; the rod follows at ``rod_for(food point)``.
        One long sideways carry from the tray to the board ends in a downward swing of the far-reaching left arm:
        8 cm in one run, 12 cm with the faster playback (marshmallow 10.1 mm into the board).

        The food is carried upright (identity rotation). When a leg has no pose that way (``on_unreachable``, used once
        by the executor), the remaining legs carry the food as it is held: a marshmallow is round and the push lines
        the rod up with the food's position, never its rotation. Holding it upright after the walk to the board had no
        left-hand pose (16 cm short, wrist 9 deg off) and the stance search then sent the human 0.53 m to the side
        until no plan was left (hr-final-qwen-001, 174.3-177.3 s, human_motion_failed).
        """
        state = {}

        def leg(j, held=False):
            def food_at(h):
                if "start" not in state:
                    start = self.position(food)
                    lift = rise(h) if callable(rise) else rise
                    goal_now = np.asarray(goal(h) if callable(goal) else goal, float)
                    state.update(start=start, goal=goal_now, z=max(start[2], goal_now[2]) + lift)
                s, e, z = state["start"], state["goal"], state["z"]
                if j == 0:
                    return np.array([s[0], s[1], z])
                if j <= legs:
                    p = s + (e - s) * j / legs
                    return np.array([p[0], p[1], z])
                return e

            carry = self.object_to(food, food_at, object_rotation=(lambda: state["held"]) if held else np.eye(3))
            if floor_z is not None:
                carry = self.clear_of(carry, food, floor_z)
            return both(carry, self.object_to(skewer, lambda h: rod_for(food_at(h)), object_rotation=R_AXIS))

        def on_unreachable(h, remaining):
            state["held"] = self.rotation(food)
            h._emit("marsh_carry_food_as_held", item=food, legs_left=remaining)
            return [leg(j, held=True) for j in range(legs + 2)][-remaining:]

        return dict(self.steps(name, [leg(j) for j in range(legs + 2)], item=food), on_unreachable=on_unreachable)

    def side_of_board(self, name):
        """+1 when this band's ``name`` (holder/tray) lies on the rods' tip side of its board, else -1."""
        s = self.band_side()
        offset = np.subtract(s[name]["center_xy_m"], s["board"]["center_xy_m"])
        return 1.0 if float(np.dot(offset, self.axis()[:2])) > 0 else -1.0

    def beside_offset(self):
        """Rod centre relative to the left hand's tray cell while both hands work at the tray.

        Tray on the rods' handle side of the board (v3): the rod lies across the left hand, centre 2 cm past the
        cell (handle 9 cm on the right-hand side), as validated in solo. Tray on the rods' tip side (v4e, and the
        robot band in a two-person run): that pose puts the right hand across the body holding a rod that points
        away from it (wrist 10 deg off, no standing pose), so the rod stays inboard with its tip
        4 cm short of the cell and the handle beside the body."""
        along = -(self.half_len + 0.04) if self.side_of_board("tray") > 0 else 0.02
        return np.array([-0.05 * self.band.forward, 0.0, 0.17]) + self.axis() * along

    @staticmethod
    def lateral(h, point_h):
        """Signed sideways offset (+ = the human's left) of an H-frame point from the home stance."""
        home = np.asarray(h.natural.home, float)
        left = np.array([-np.sin(home[2]), np.cos(home[2])])
        return float(np.dot(np.asarray(point_h[:2], float) - home[:2], left))

    @staticmethod
    def stance_beside_home(h, lateral, max_shift=0.55):
        """H stance at the home depth and yaw, ``lateral`` to the side (at most ``max_shift``, the upstream step)."""
        home = np.asarray(h.natural.home, float)
        left = np.array([-np.sin(home[2]), np.cos(home[2])])
        xy = home[:2] + float(np.clip(lateral, -max_shift, max_shift)) * left
        return np.r_[xy, home[2:]]

    def walk_if_across(self, goal, work=None, decided=None, reach_hand=None):
        """Stance phase (explicit walk): walk to ``goal(h)`` (H stance) only when the
        current stance and the next work (``work(h)``, an H point; default the goal) lie on opposite sides of the
        home stance, i.e. the next work crosses in front of the body. The upstream planner reaches from the current
        stance first and steps only when that reach fails, so it never walks back across: from a side stance a
        two-hand carry or a far pick then has no pose.

        ``reach_hand`` (side reach, layout v4k): also walk when the work lies on that hand's own side more than one
        shoulder width outside its shoulder, seen from where the human would stand (the goal when walking across,
        else the current stance). Such a pick succeeds at arm's length with the wrist turned ~50 deg, and every later
        pose of the held rod inherits that grasp: the push through the marshmallow then had no right-hand pose
        (0.9 cm short). A person steps toward it instead; the walk puts that shoulder in line with the
        work at home depth and yaw. Layouts whose holder lies in front of the body (v3, v4f, v4h) never trigger it.
        The same holds for the food hand at the tray (``goal`` None: side reach only, no walk across): a marshmallow
        taken 0.41 m beside the pelvis left the left wrist 5 deg short on the two-hand carry; v3,
        v4f and v4h keep their tray on the other hand's side and never trigger it."""

        def point(h):
            target = None if goal is None else np.asarray(goal(h), float)
            now = self.lateral(h, h.natural.stance())
            to = self.lateral(h, target if work is None else work(h))
            across = target is not None and now * to < 0 and abs(now) > 0.02
            walk, extra = across, {}
            if reach_hand is not None:
                sign = 1.0 if reach_hand == "l" else -1.0
                stand = self.lateral(h, target) if across else now
                outside = sign * (to - stand) - SHOULDER_X
                extra = dict(side_reach_outside_m=outside)
                if outside > 2 * SHOULDER_X:
                    target, walk = self.stance_beside_home(h, to - sign * SHOULDER_X), True
                    extra["side_reach_stance_lateral_m"] = self.lateral(h, target)
            h._emit("marsh_walk_rule", stance_lateral_m=now, goal_lateral_m=to, walk=bool(walk), **extra)
            if decided is not None:
                decided(bool(walk))
            return h.force_next_stance(target if walk else None)

        return dict(kind="stance", side=lambda h: self.band.rod_hand, max_step=0.55, point=point)

    def walk_to_work(self, work, item=None, hand=None, also=None, side_reach=True, grasp=False):
        """Stance decision before a one-hand move (rules 1 and 3; in place of a groove-6 rule).

        ``work(h)``: the H point the hand goes to (where it holds ``item``, or grasps for an empty ``hand``). Walk
        sideways (home depth and yaw) until that hand's shoulder is in line with the work when the work lies across
        the body midline from the hand, or more than two shoulder widths outside its shoulder (the v4k side reach).
        ``also`` = (hand, work) of the other hand, whose work is the precise one at this station (the food hand at the
        tray): its side reach also triggers the walk, and any walk stands with that hand's shoulder in line with its
        work (one decision before the carry instead of a walk after it). Reaching across the body
        made the IK twist the waist to GR1's limits with the arm over the head (4.9-9.2 s, every rack
        placement), and human A's right hand ended 29 mm off a groove-6 rod in a two-person run.

        Rule 3: a held ``item`` is first brought to a neutral front pose (:meth:`neutral_point`), so the walk never
        carries the last reach pose along.

        ``side_reach=False``: for this hand only the across rule (the tray carry: the food hand's side reach decides;
        walking out to the rod hand's side-reach stance at v4h's tray left a 0.95 m two-hand walk to the
        board whose foot solve failed)."""
        plan = {}

        def lateral_need(h, side, at, stand):
            sign = 1.0 if side == "l" else -1.0
            to = self.lateral(h, at)
            across = sign * (to - stand) < 0.0
            outside = sign * (to - stand) - SHOULDER_X > 2 * SHOULDER_X
            return to, sign, across, outside

        def decide(h):
            side = h.holding(item) if item is not None else hand
            now = self.lateral(h, h.natural.stance())
            to, sign, across, outside = lateral_need(h, side, work(h), now)
            walk, stand = across or (side_reach and outside), to - sign * SHOULDER_X
            row = dict(hand=side, stance_lateral_m=now, work_lateral_m=to, across=across, side_reach=outside)
            if grasp:
                outward = sign * (to - (now + sign * SHOULDER_X))
                comfy = outward <= LATERAL_OK if outward >= 0 else -outward <= MEDIAL_OK
                row.update(grasp_outward_m=outward, grasp_in_reach=comfy)
                walk = walk or not comfy
            if also is not None:
                o_to, o_sign, o_across, o_outside = lateral_need(h, also[0], also[1](h), now)
                row.update(also_hand=also[0], also_work_lateral_m=o_to, also_side_reach=o_outside)
                if walk or o_outside:
                    walk, stand = True, o_to - o_sign * SHOULDER_X
            target = self.stance_beside_home(h, stand)
            plan.update(side=side, walk=walk, stance=target)
            h._emit("marsh_work_stance", walk=walk, target_lateral_m=self.lateral(h, target), **row)

        def neutral(h):
            if not plan.get("walk"):
                return None
            return self.object_to(item, lambda hh: self.neutral_point(hh, plan["side"]), object_rotation=R_AXIS)(h)

        phases = [self.call(decide)]
        if item is not None:
            phases.append(self.steps("bring held rod to a neutral front pose", [neutral], item=item))
        phases.append(
            dict(
                kind="stance",
                side=lambda h: plan["side"],
                max_step=0.55,
                point=lambda h: h.force_next_stance(plan["stance"] if plan["walk"] else None),
            )
        )
        return phases

    def neutral_point(self, h, side):
        """Rod centre of the neutral front carry (rule 3): the holding hand in front of its own shoulder, 30 cm
        ahead of the pelvis and 25 cm above the worktop (the hand-over pose of :meth:`turn_in_hand`), rod along the
        rack axis."""
        base = h.data.xpos[h.model.body("base").id]
        fwd = np.array([self.band.forward, 0.0, 0.0])
        right = np.array([0.0, -self.band.forward, 0.0])
        hand = np.array([base[0], base[1], self.surface + 0.25]) + fwd * 0.30
        hand = hand + (right if side == "r" else -right) * SHOULDER_X
        grasp_x = float(self.resolved["skewer"]["local_sites_x_m"]["grasp"])
        return hand - self.axis() * grasp_x

    def grasp_point(self, center):
        """World point where the rod hand holds a rod whose centre is ``center`` (rack, plate, board)."""
        grasp_x = float(self.resolved["skewer"]["local_sites_x_m"]["grasp"])
        return np.asarray(center, float) + self.axis() * grasp_x

    def carry_stance(self, h, work):
        """Stance for the two-hand carry and the push at the board: pelvis sideways midway between the food at
        ``work`` and the right hand's handle grasp once the rod is pushed through, home depth and yaw, so each hand
        ends in front of its own shoulder. Midway at the start of the push (in a two-person run) left the right
        hand 7 cm from the body midline at the end of the push, 1.8 cm short."""
        grasp_x = float(self.resolved["skewer"]["local_sites_x_m"]["grasp"])
        handle = np.asarray(work) - self.axis() * (self.mount_x - grasp_x)
        return self.stance_beside_home(h, self.lateral(h, h.frame.point((np.asarray(work) + handle) / 2)))

    def turn_in_hand(self, skewer, end=None, reach=0.30, height=0.25):
        """Hand-over turn of a bare rod taken from a flipped holder (v4h, human approximation).

        The take hand holds the grip with the rod pointing along the holder axis, i.e. away from the rack axis. A
        person turns it in two quarter turns: (1) the take hand swings the rod to point straight ahead in front of
        the chest, (2) the rod hand closes on the shaft beside the take hand, the grasp passes to it (kinematic
        re-bind at the measured pinch, both hands on the rod) and the take hand opens and withdraws, (3) the rod
        hand swings the rod the remaining quarter turn onto the rack axis. Each wrist turns 90 deg, never 180."""
        take, rod = self.band.take_hand, self.band.rod_hand
        fwd = np.array([self.band.forward, 0.0, 0.0])
        yaw_fwd = float(np.arctan2(fwd[1], fwd[0]))
        yaw_hold = float(np.arctan2(*self.band_side()["holder"]["axis_xy"][::-1]))
        yaw_rack = float(np.arctan2(self.axis()[1], self.axis()[0]))
        grasp_x = float(self.resolved["skewer"]["local_sites_x_m"]["grasp"])
        hand_x = grasp_x + 0.07
        state = {}

        def rz(yaw):
            return Rotation.from_euler("z", yaw).as_matrix()

        def wrap(a):
            return float((a + np.pi) % (2 * np.pi) - np.pi)

        def grip_point(h):
            if "p" not in state:
                base = h.data.xpos[h.model.body("base").id]
                state["p"] = np.array([base[0], base[1], self.surface + height]) + fwd * reach
            return state["p"]

        def present(fraction):
            yaw = yaw_hold + wrap(yaw_fwd - yaw_hold) * fraction
            return self.object_to(skewer, lambda h: grip_point(h) - rz(yaw)[:, 0] * grasp_x, object_rotation=rz(yaw))

        def handoff_point(h):
            return self.position(skewer) + self.rotation(skewer)[:, 0] * hand_x

        def transfer(h):
            if h.holding(skewer) != take:
                raise SkillError(f"turn in hand: {skewer} is not held by the take hand ({take})")
            h._detach(skewer)
            h.body.held[take] = None
            saved = h.grab_points.get(skewer)
            h.grab_points[skewer] = lambda: h.measured_pinch(rod)
            try:
                h._attach(rod, skewer)
            finally:
                if saved is not None:
                    h.grab_points[skewer] = saved
            h.body.held[rod] = skewer
            h.body.engaged[rod] = h.frame.point(h.measured_pinch(rod))
            h._emit("marsh_hand_over", item=skewer, from_hand=take, to_hand=rod, approximation="kinematic re-bind")

        def finish(fraction):
            def target(h):
                if "c" not in state:
                    state["c"] = self.position(skewer)
                c = state["c"]
                return c if end is None else c + (np.asarray(end(h), float) - c) * fraction

            yaw = yaw_fwd + wrap(yaw_rack - yaw_fwd) * fraction
            return self.object_to(skewer, target, object_rotation=rz(yaw))

        return [
            self.steps("swing rod to point ahead", [present(0.5), present(1.0)], item=skewer),
            self.call(self.no_contact),
            self.steps(
                "other hand to the rod",
                [
                    to_point(lambda h: handoff_point(h) + [0, 0, 0.04], lambda h: rod, gripper=1.0),
                    to_point(handoff_point, lambda h: rod),
                    grip(lambda h: rod, 0.0),
                ],
            ),
            self.call(transfer),
            self.steps("release the take hand", [grip(lambda h: take, 1.0)]),
            self.steps("withdraw the take hand", [up(lambda h: take, 0.06)]),
            self.steps("turn rod onto the rack axis", [finish(0.5), finish(1.0)], item=skewer),
        ]

    def carry_beside(self, skewer, anchor):
        """Right hand keeps the rod beside the left hand's target (world point), raised over the tray rim."""
        return self.object_to(skewer, lambda h: np.asarray(anchor(h)) + self.beside_offset(), object_rotation=R_AXIS)

    def weld(self, h, skewer, marsh, k):
        """Human approximation: snap the food onto the rod's mount site and weld it there."""
        m, d = self.model, self.data
        site = self.site(skewer + "_mount")
        gap = float(np.linalg.norm(self.position(marsh) - site))
        h._emit(
            "marsh_skewer_weld_geometry",
            skewer=skewer,
            marshmallow=marsh,
            gap_m=gap,
            food=self.position(marsh).tolist(),
            mount_site=site.tolist(),
        )
        if gap > 0.030:
            raise SkillError(f"skewer tip did not reach the marshmallow: gap {gap:.4f} m > 0.030 m")
        food = m.body("prop_" + marsh).id
        rod = m.body("prop_" + skewer).id
        joint = int(m.body_jntadr[food])
        address, dof = int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint])
        d.qpos[address : address + 3] = site
        d.qvel[dof : dof + 6] = 0.0
        import mujoco

        mujoco.mj_kinematics(m, d)
        eq = m.equality(f"prop_{self.band.side}_mount_weld_{k:02d}").id
        if d.eq_active[eq]:
            raise SkillError("skewer already carries a marshmallow")
        rot_rod, rot_food = d.xmat[rod].reshape(3, 3), d.xmat[food].reshape(3, 3)
        for view in (m, *self.mirror_models):
            view.eq_obj1id[eq], view.eq_obj2id[eq] = rod, food
            view.eq_data[eq, :] = 0.0
            view.eq_data[eq, 3:6] = rot_rod.T @ (d.xpos[food] - d.xpos[rod])
            view.eq_data[eq, 6:10] = Rotation.from_matrix(rot_rod.T @ rot_food).as_quat()[[3, 0, 1, 2]]
            view.eq_data[eq, 10] = 1.0
        d.eq_active[eq] = 1
        welds = self.runtime.doneness.welds
        for eqs in welds.values():
            if eq in eqs:
                eqs.remove(eq)
        welds.setdefault(marsh, []).append(eq)
        h._emit(
            "marsh_skewer_weld",
            skewer=skewer,
            marshmallow=marsh,
            equality=int(eq),
            snap_m=gap,
            approximation="human kinematic weld; robot uses the physical insertion model",
        )

    def dwell(self, name, check, seconds=0.8, timeout=3.0):
        state = dict(since=None, pause_generation=None)

        def until(h):
            generation = getattr(h, "_marsh_pause_generation", 0)
            if generation != state["pause_generation"]:
                state.update(since=None, pause_generation=generation)
            if not check(h):
                state["since"] = None
                return False
            if state["since"] is None:
                state["since"] = float(getattr(h, "_marsh_execution_now", self.data.time))
            return float(getattr(h, "_marsh_execution_now", self.data.time)) - state["since"] >= seconds

        return dict(
            kind="hold",
            name=name,
            until=until,
            timeout=timeout,
            required=True,
            timeout_error=f"{name}: not observed for {seconds} s within {timeout} s",
        )

    def satisfied(self, task, item, binding):
        return lambda h: self.runtime.satisfied(task, item, set(h.attached), binding)[0]

    def tolerance(self, value):
        return self.call(lambda h: setattr(h, "placement_tolerance_m", value))

    def plan(self, task, item, binding):
        """Hands touch nothing outside a grasp: permitted hand contacts are cleared at the start and after every
        release, so an empty or withdrawing hand cannot knock a released item."""
        out = [self.call(self.no_contact)]
        for phase in self._plan(task, item, binding):
            out.append(phase)
            if phase.get("kind") == "steps" and phase.get("name", "").startswith(("release", "drop")):
                out.append(self.call(self.no_contact))
        return out

    @staticmethod
    def no_contact(h):
        h.allowed = []
        h.force_side = None

    def _plan(self, task, item, binding):
        it = self.runtime.items[item]
        skewer, marsh, k = it["skewer"], it["marshmallow"], it["k"]
        R, L, f = self.band.rod_hand, self.band.food_hand, self.band.forward
        if task == "TakeSkewer":
            carry = self.w(self.band_side()["board"]["top_xyz_m"]) + [
                -0.03 * f,
                0.12 * self.side_of_board("holder") * self.axis()[1],
                0.16,
            ]
            grasp = lambda h: h.frame.point(self.site(skewer + "_grasp"))  # noqa: E731
            take = self.band.take_hand
            turn = self.turn_in_hand(skewer, end=lambda h: carry) if self.band.holder_flipped else []
            walk = self.walk_if_across(lambda h: h.natural.home, work=grasp, reach_hand=take)
            return (
                [walk]
                + self.safe_pick(skewer, take)
                + [
                    self.steps("lift skewer out of the holder", [up(holder(skewer), 0.08)], item=skewer),
                    *turn,
                    *self.walk_to_work(lambda h: h.frame.point(self.grasp_point(carry)), item=skewer),
                    self.lane("bring skewer to the board", skewer, lambda h: carry, clear=carry[2]),
                ]
            )
        if task == "SkewerMarshmallow":
            cell = lambda h: self.site(marsh + "_mount")  # noqa: E731
            food = self.board_food_point()
            work = food + [0.0, -0.10, 0.12]
            above = food + [0.0, 0.0, 0.12]
            board_top = self.w(self.band_side()["board"]["top_xyz_m"])[2]
            lead = self.tip_x - self.mount_x + self.mr + 0.014

            def setup(h):
                h.allowed, h.force_side = [marsh], L
                h.natural.classify(L, marsh)
                if self.band.step_to_rack:
                    h.placement_stance_limit_m, h.placement_home_radius_m = 0.80, 0.90

            def held(h):
                if marsh not in h.attached or h.holding(marsh) != L:
                    raise SkillError(f"food hand ({L}) closed but did not hold {marsh}")
                h.force_side = None

            def inserted(h):
                return self.position(marsh) - self.axis() * self.mount_x

            def approach(h):
                return inserted(h) - self.axis() * lead

            def weld_from_hand(h):
                h._detach(marsh)
                self.weld(h, skewer, marsh, k)

            def admit(h):
                low = self.position(marsh)[2] - self.mh / 2
                board_top = self.w(self.band_side()["board"]["top_xyz_m"])[2]
                gap = float(low - board_top)
                h._emit("marsh_board_release_clearance", gap_m=gap)
                if not -0.002 <= gap <= 0.03:
                    raise SkillError(f"board release gap {gap:.4f} m outside -2..30 mm")

            rest = lambda h: food + [0.0, 0.0, 0.012] - self.axis() * self.mount_x  # noqa: E731
            walked = []
            return [
                self.call(setup),
                *self.walk_to_work(
                    lambda h: h.frame.point(self.grasp_point(cell(h) + self.beside_offset())),
                    item=skewer,
                    also=(L, lambda h: h.frame.point(cell(h))),
                    side_reach=False,
                ),
                self.lane("carry rod beside the tray", skewer, lambda h: cell(h) + self.beside_offset(), legs=4),
                self.steps(
                    "reach marshmallow with the food hand, rod carried along",
                    [
                        both(
                            to_point(lambda h: cell(h) + [0, 0, 0.10], lambda h: L, gripper=1.0),
                            self.carry_beside(skewer, cell),
                        ),
                        both(to_point(lambda h: cell(h) + [0, 0, 0.012], lambda h: L)),
                        grip(lambda h: L, 0.0),
                    ],
                    item=marsh,
                ),
                self.call(held),
                self.steps(
                    "lift marshmallow clear of the tray",
                    [both(up(lambda h: L, 0.12), self.carry_beside(skewer, cell))],
                    item=marsh,
                ),
                *(
                    [
                        self.call(
                            lambda h: (
                                setattr(h, "placement_stance_limit_m", None),
                                setattr(h, "placement_home_radius_m", None),
                            )
                        )
                    ]
                    if self.band.step_to_rack
                    else []
                ),
                self.walk_if_across(
                    lambda h: self.carry_stance(h, above),
                    work=lambda h: self.carry_stance(h, work),
                    decided=walked.append,
                ),
                self.pair_lane(
                    "carry marshmallow and skewer over the board",
                    marsh,
                    skewer,
                    lambda h: above if any(walked) else work,
                    lambda p: p - self.axis() * (self.mount_x + lead) + [0, 0, 0.02],
                    rise=lambda h: 0.0 if any(walked) else 0.06,
                    floor_z=board_top + 0.012,
                ),
                self.tolerance(0.008),
                self.steps(
                    "bring skewer tip to the held marshmallow",
                    [self.object_to(skewer, approach, object_rotation=R_AXIS)],
                    item=skewer,
                ),
                self.steps(
                    "push skewer through the marshmallow",
                    [self.object_to(skewer, inserted, object_rotation=R_AXIS)],
                    item=skewer,
                ),
                self.tolerance(None),
                self.call(weld_from_hand),
                self.steps("release marshmallow", [grip(lambda h: L, 1.0)], item=marsh),
                self.steps("withdraw food hand", [up(lambda h: L, 0.06)]),
                self.steps(
                    "lower loaded skewer over the board",
                    [
                        self.object_to(skewer, lambda h: rest(h) + [0, 0, 0.05], object_rotation=R_AXIS),
                        self.object_to(skewer, rest, object_rotation=R_AXIS),
                    ],
                    item=skewer,
                ),
                self.call(admit),
                self.call(lambda h: setattr(h, "retract", False)),
                self.steps("release loaded skewer on the board", [grip(holder(skewer), 1.0)], item=skewer),
                self.steps("withdraw open rod hand", [up(lambda h: R, 0.08)]),
                self.call(lambda h: setattr(h, "retract", True)),
                self.dwell("loaded skewer rests on the board", self.satisfied(task, item, binding)),
            ]
        if task == "PlaceOnRack":
            g = binding["groove"]
            target = self.rack_target(g)
            corr = dict(bias=np.zeros(3), n=0)

            def correct(h):
                error = target - self.position(skewer)
                corr["n"] += 1
                if np.linalg.norm(error) > 0.025:
                    raise SkillError(
                        f"rack pose error {np.linalg.norm(error):.4f} m exceeds the 25 mm correction bound"
                    )
                corr["bias"] = corr["bias"] + error
                if np.linalg.norm(corr["bias"]) > 0.03:
                    raise SkillError("rack pose correction bias exceeds 30 mm")
                h._emit(
                    "marsh_rack_pose_correction",
                    attempt=corr["n"],
                    error_m=error.tolist(),
                    bias_m=corr["bias"].tolist(),
                )

            def witness(h):
                p = self.position(skewer)
                axis = self.rotation(skewer)[:, 0]
                u = np.asarray(self.resolved["heater"]["long_axis_xy"] + [0.0], float)
                lateral = float(np.dot(p - target, u))
                along = float(np.dot(p - target, self.axis()))
                height = float(p[2] - target[2])
                h._emit(
                    "marsh_rack_release_witness",
                    groove=g,
                    lateral_m=lateral,
                    along_m=along,
                    height_above_tangent_m=height,
                    axis_dot=float(abs(np.dot(axis, self.axis()))),
                    position=p.tolist(),
                    target=target.tolist(),
                )
                if (
                    abs(lateral) > 0.007
                    or abs(along) > 0.02
                    or not -0.004 <= height <= 0.012
                    or abs(np.dot(axis, self.axis())) < 0.98
                ):
                    raise SkillError("rack release requires the rod inside the V notch mouth with a short drop")
                h.retract = False

            above = target + [0, 0, 0.006]
            back = [dict(kind="stance", point=lambda h: self.site(skewer + "_grasp"), side=lambda h: R, max_step=0.55)]
            pick = self.walk_to_work(lambda h: h.frame.point(self.site(skewer + "_grasp")), hand=R, grasp=True)
            return (
                (back if self.band.step_to_rack else [])
                + pick
                + self.safe_pick(skewer, R)
                + [
                    self.steps("lift loaded skewer", [up(holder(skewer), 0.08)], item=skewer),
                    *self.walk_to_work(lambda h: h.frame.point(self.grasp_point(target)), item=skewer),
                    self.lane("carry skewer over the rack notch", skewer, lambda h: target + [0, 0, 0.10]),
                    self.tolerance(0.005),
                    self.steps(
                        "hover skewer over the notch",
                        [self.object_to(skewer, lambda h: target + [0, 0, 0.03], object_rotation=R_AXIS)],
                        item=skewer,
                    ),
                    self.steps(
                        "lower skewer into the notch",
                        [self.object_to(skewer, lambda h: above, object_rotation=R_AXIS)],
                        item=skewer,
                    ),
                    self.pause(0.15),
                    *[
                        phase
                        for _ in range(2)
                        for phase in (
                            self.call(correct),
                            self.steps(
                                "correct measured rack pose",
                                [self.object_to(skewer, lambda h: above + corr["bias"], object_rotation=R_AXIS)],
                                item=skewer,
                            ),
                        )
                    ],
                    self.tolerance(None),
                    self.pause(0.15),
                    self.call(witness),
                    self.steps("release skewer on the rack", [grip(holder(skewer), 1.0)], item=skewer),
                    self.steps("withdraw open hand vertically", [up(lambda h: R, 0.10)]),
                    self.call(lambda h: setattr(h, "retract", True)),
                    self.dwell("skewer supported by both rails", self.satisfied(task, item, binding), 0.8, 2.5),
                ]
            )
        if task == "RemoveFromRack":
            start = {}

            def mark(h):
                start["p"] = self.position(skewer)

            grasp = self.grasp_point(self.rack_target(binding["groove"]))
            reach = self.walk_to_work(lambda h: h.frame.point(grasp), hand=R, grasp=True)
            return (
                [self.call(mark)]
                + reach
                + self.safe_pick(skewer, R)
                + [
                    self.steps(
                        "lift skewer straight out of the notch",
                        [up(holder(skewer), 0.03), up(holder(skewer), 0.04)],
                        item=skewer,
                    ),
                    self.steps(
                        "take marshmallow out of the heat",
                        [self.object_to(skewer, lambda h: start["p"] + [0.0, -0.20, 0.09], object_rotation=R_AXIS)],
                        item=skewer,
                    ),
                    self.dwell("marshmallow outside the heat", self.satisfied(task, item, binding), 0.1, 1.0),
                ]
            )
        if task == "PlateSkewer":
            target = self.plate_target(binding["plate"])

            def admit(h):
                low = self.position(marsh)[2] - self.mh / 2
                floor = self.surface + self.resolved["plating"]["top_m"]
                gap = float(low - floor)
                h._emit("marsh_plate_release_clearance", gap_m=gap, slot=binding["plate"])
                if not 0.0 <= gap <= 0.03:
                    raise SkillError(f"plating release gap {gap:.4f} m outside 0-30 mm")
                h.retract = False

            return [
                *self.walk_to_work(lambda h: h.frame.point(self.grasp_point(target)), item=skewer),
                self.lane("carry skewer over the plating slot", skewer, lambda h: target + [0, 0, 0.08]),
                self.tolerance(0.008),
                self.steps(
                    "lower skewer onto the plate",
                    [self.object_to(skewer, lambda h: target + [0, 0, 0.010], object_rotation=R_AXIS)],
                    item=skewer,
                ),
                self.tolerance(None),
                self.call(admit),
                self.steps("release skewer on the plate", [grip(holder(skewer), 1.0)], item=skewer),
                self.steps("withdraw open hand", [up(lambda h: R, 0.08)]),
                self.call(lambda h: setattr(h, "retract", True)),
                self.dwell("skewer rests on the plate", self.satisfied(task, item, binding)),
            ]
        if task == "DiscardSkewer":
            D = self.resolved["discard"]
            if D is None:
                raise SkillError("DiscardSkewer: this layout has no discard bin; burnt handling is not decided")
            if D["size_xyz_m"][2] < self.half_len * np.sin(np.radians(TILT_DISCARD_DEG)):
                shift = max(0.0, 2 * self.half_len - D["size_xyz_m"][1]) / 2 + 0.02
                rod_r = float(self.resolved["skewer"]["radius_m"])
                lay = self.w([*D["center_xy_m"], D["size_xyz_m"][2] + rod_r + 0.015]) - self.axis() * shift
                return [
                    *self.walk_to_work(lambda h: h.frame.point(self.grasp_point(lay)), item=skewer),
                    self.lane("carry skewer over the discard tray", skewer, lambda h: lay + [0, 0, 0.12]),
                    self.steps(
                        "lay skewer into the tray",
                        [self.object_to(skewer, lambda h: lay, object_rotation=R_AXIS)],
                        item=skewer,
                    ),
                    self.call(lambda h: setattr(h, "retract", False)),
                    self.steps("release skewer in the tray", [grip(holder(skewer), 1.0)], item=skewer),
                    self.steps("withdraw open hand", [up(lambda h: R, 0.08)]),
                    self.call(lambda h: setattr(h, "retract", True)),
                    self.dwell("skewer inside the tray", self.satisfied(task, item, binding), 0.5, 3.0),
                ]
            centre = self.w([D["center_xy_m"][0], D["center_xy_m"][1] - 0.04, D["size_xyz_m"][2]])
            tilt = Rotation.from_euler("x", -TILT_DISCARD_DEG, degrees=True).as_matrix() @ R_AXIS
            drop = centre + [0, 0, 0.02 + self.half_len * np.sin(np.radians(TILT_DISCARD_DEG))]
            return [
                self.lane("carry burnt skewer over the bin", skewer, lambda h: centre + [0, 0, 0.22]),
                self.steps(
                    "tip skewer into the bin",
                    [self.object_to(skewer, lambda h: drop, object_rotation=tilt)],
                    item=skewer,
                ),
                self.call(lambda h: setattr(h, "retract", False)),
                self.steps("drop skewer", [grip(holder(skewer), 1.0)], item=skewer),
                self.steps("withdraw open hand", [up(lambda h: R, 0.08)]),
                self.call(lambda h: setattr(h, "retract", True)),
                self.dwell("skewer inside the bin", self.satisfied(task, item, binding), 0.5, 3.0),
            ]
        raise SkillError("unsupported marsh skill: " + task)
