"""Measured human-only assistance for the s'mores skill trajectories.

Positions are world metres; native MuJoCo quaternions are wxyz. Human joint
targets come from the upstream checked IK trajectory at its original clock.
The evaluated robot and unheld objects are never written by this adapter.
"""

import json
from copy import deepcopy
from contextlib import contextmanager
from itertools import product

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cooke.human.human_skills import HumanMotionController, SkillError
from cooke.human.scripted_human import InteractionBlocked

MEASURED_LIFT_PHASES = None
MEASURED_START_ATOL_RAD = 1e-3
ROD_MEASURED_LIFT_PHASES = ("lift single recovery target clear of its support",)
ROD_MEASURED_LIFT_OFFSET_M = .001
HELD_HEIGHT_FLOOR = dict(enabled=True, tolerance_m=.005)
HELD_STANCE_CLEARANCE_M = 0.


def clear_smores_motion_helpers(human, reason):
    """Close the two explicit Human carry helpers at an actor boundary."""
    from cooke.human.human_recovery_pair_lease import close_original_action_pairs
    close_original_action_pairs(human, reason)
    finalization = human.__dict__.pop("smores_finalization", None)
    compliance = human.__dict__.pop("smores_grasp_compliance", None)
    try:
        if finalization is not None:
            finalization.close(reason)
    finally:
        if compliance is not None:
            compliance.close(reason)


@contextmanager
def retained_trunk_solve(human, weight):
    """For one carried-rest solve, bias the native arm IK toward its measured trunk and retain the stance.

    Use the backend's existing posture residual, restoring it immediately on return/rejection/exception. Equal
    joint bounds are unsupported by this backend. No model limits, grasp transforms or persistent fields change.
    Like the existing native posture adapter, this assumes synchronous solves: no actor work interleaves the scope.
    """
    if not weight:
        yield
        return
    from cooke.human import human_retarget as hr

    ik = human.body.ik
    names = ("torso_waist_yaw", "torso_waist_pitch", "torso_waist_roll")
    addresses = np.array([ik._qadr(name) for name in names], int)
    previous_rest = ik.rest[addresses].copy()
    previous_weights, previous_stance = hr.IK_POSTURE, human.hold_stance
    ik.rest[addresses] = [human.data.qpos[human.model.joint(name).qposadr[0]] for name in names]
    hr.IK_POSTURE = previous_weights.copy()
    hr.IK_POSTURE[:3] = np.maximum(hr.IK_POSTURE[:3], float(weight))
    human.hold_stance = True
    try:
        yield
    finally:
        ik.rest[addresses] = previous_rest
        hr.IK_POSTURE, human.hold_stance = previous_weights, previous_stance


@contextmanager
def continuous_waypoint_solve(trust_rad):
    """For one planned move, keep each native IK waypoint fit within ``trust_rad`` of the pose it starts from.

    Gr1Ik.step fits each waypoint with an unbounded least-squares warm start, then moves the joints toward that fit
    at the per-waypoint speed cap. When the warm start sits on joint stops the fit can land on a distant posture;
    the capped per-joint interpolation toward it is then not a solution of the pose goal. H+H second person, ingredient-mat
    PlaceOnRack carry (a diagnostic run): the folded rod arm (shoulder roll 0 and wrist roll -0.45 on their
    stops) re-postured by ~1 rad inside one carry leg and the held rod's wrist turned 30 deg away from the rack axis
    and back; the retained-grasp compliance took that as in-hand rotation (20/25 deg bound, three runs).
    Bounding the fit to the step the joints may take per waypoint makes the same re-posture continuous: every played
    frame is a fit of its own pose goal (diagnostic: 2.2 deg). Joint ranges, weights, seeds, speed cap and every
    arrival/collision check are unchanged. Synchronous solves only, like ``retained_trunk_solve``.
    """
    if not trust_rad:
        yield
        return
    from cooke.human import human_retarget as hr

    native = hr.least_squares
    trust = float(trust_rad)

    def bounded(fun, x0, *args, **kwargs):
        if "bounds" in kwargs:
            x0 = np.asarray(x0, float)
            lo, hi = (np.asarray(b, float) for b in kwargs["bounds"])
            kwargs["bounds"] = (np.maximum(lo, x0 - trust), np.minimum(hi, x0 + trust))
        return native(fun, x0, *args, **kwargs)

    hr.least_squares = bounded
    try:
        yield
    finally:
        hr.least_squares = native


def finite_shaft_grasp_geometry(pinch, center, axis, half_length, food):
    pinch, center, axis, food = map(lambda value: np.asarray(value, dtype=float),
                                   (pinch, center, axis, food))
    offset = float(np.dot(pinch - center, axis))
    nearest = center + axis * np.clip(offset, -half_length, half_length)
    return dict(axial_offset_m=offset, end_margin_m=float(half_length - abs(offset)),
                centerline_distance_m=float(np.linalg.norm(pinch - nearest)),
                food_separation_m=float(np.linalg.norm(pinch - food)))


def finite_segment_box_overlap(start, end, half_extents):
    """Intersect a finite shaft centerline with a geometry-derived bore corridor."""
    start, end, half_extents = map(lambda value: np.asarray(value, dtype=float), (start, end, half_extents))
    if not all(np.all(np.isfinite(value)) for value in (start, end, half_extents)):
        return False
    lower, upper = 0., 1.
    for origin, delta, half in zip(start, end - start, half_extents):
        if delta == 0:
            if abs(origin) > half:
                return False
        else:
            a, b = sorted(((-half - origin) / delta, (half - origin) / delta))
            lower, upper = max(lower, a), min(upper, b)
            if lower > upper:
                return False
    return True


def clamp_native_support_evidence(model, data, support):
    """Current native four-contact evidence; call only after mj_forward."""
    ids = {key: model.body("prop_" + support[key]).id for key in ("food", "top", "reference", "base")}
    board = model.geom("prop_" + support.get("board", "assembly_board") + "_geom").id
    pairs, base_on_board = set(), False
    for contact in data.contact:
        if contact.dist <= .001:
            pair = frozenset(map(int, model.geom_bodyid[[contact.geom1, contact.geom2]]))
            pairs.add(pair)
            if board in (contact.geom1, contact.geom2) and ids["base"] in pair:
                base_on_board = True
    valid = base_on_board and all(frozenset((ids[a], ids[b])) in pairs for a, b in (
        ("food", "top"), ("food", "reference"), ("reference", "base")))
    return dict(valid=bool(valid), base_on_board=base_on_board, contact_body_pairs=[sorted(pair) for pair in pairs])


JOINT_RANGE_ERROR_RAD = 0.2


class HumanJointTrajectory:
    """Apply a checked trajectory exclusively to the human joint subtree."""

    def __init__(self, model, data):
        self.model, self.data = model, data
        root = model.body("base").id
        self.joints = {}
        for joint in range(model.njnt):
            body = int(model.jnt_bodyid[joint])
            while body and body != root:
                body = int(model.body_parentid[body])
            if body == root and int(model.jnt_type[joint]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                self.joints[model.joint(joint).name] = joint
        self.previous, self.commands = {}, []
        self.last_time = None

    def prepare(self, targets, now):
        now = float(now)
        dt = 0.0 if self.last_time is None else now - self.last_time
        if dt < -1e-9:
            raise ValueError("human trajectory clock moved backwards")
        commands, bounded = [], {}
        for name, value in targets.items():
            if name not in self.joints:
                raise ValueError(f"target outside human joint tree: {name}")
            joint, value = self.joints[name], float(value)
            if not np.isfinite(value):
                raise ValueError(f"nonfinite human joint target: {name}")
            if self.model.jnt_limited[joint]:
                lo, hi = self.model.jnt_range[joint]
                over = max(float(lo) - value, value - float(hi))
                if over > JOINT_RANGE_ERROR_RAD:
                    raise ValueError(f"human joint range exceeded: {name}={value}, [{lo}, {hi}]")
                self._excursion(name, over, now)
                value = float(np.clip(value, lo, hi))
            velocity = (value - self.previous.get(name, value)) / dt if dt > 1e-9 else 0.0
            commands.append((int(self.model.jnt_qposadr[joint]), int(self.model.jnt_dofadr[joint]), value, velocity))
            bounded[name] = value
        self.commands, self.previous, self.last_time = commands, bounded, now

    def _excursion(self, name, over, now):
        """A target 1e-4..JOINT_RANGE_ERROR_RAD outside the range is clipped (the line after the call); each such
        excursion is printed once when it ends (joint, start, duration, largest overshoot) and kept in
        ``self.excursions``. A target within 1e-4 was always clipped silently and still is."""
        open_ = self.__dict__.setdefault("_open_excursions", {})
        if over > 1e-4:
            row = open_.setdefault(name, dict(joint=name, start_s=now, max_over_rad=0.0))
            row["max_over_rad"], row["last_s"] = max(row["max_over_rad"], over), now
        elif name in open_:
            row = open_.pop(name)
            row["duration_s"] = row.pop("last_s") - row["start_s"]
            self.__dict__.setdefault("excursions", []).append(row)
            print(json.dumps(dict(human_joint_range_clipped=row)), flush=True)

    def enforce(self):
        for address, dof, position, velocity in self.commands:
            self.data.qpos[address] = position
            self.data.qvel[dof] = velocity


class SmoresMotionController(HumanMotionController):
    """Keep measured grasps through atomic boundaries and log native capture gaps."""

    def _decide(self, now):
        super()._decide(now)
        if not self.queue:
            return
        phase = self.queue[0]
        if (phase["kind"] == "hold" and phase.get("source_attachment_correction")
                and "t_start" in phase):
            self.next_ask = min(self.next_ask, phase["t_start"] + phase["timeout"])

    def _play(self, now, frames, events, state):
        pending = self.__dict__.pop("_smores_stack_lift_pending", None)
        if pending is not None and frames is not None and pending["frames"] is frames and self.attached:
            from .recovery_geometry import begin_stack_lift_lease
            begin_stack_lift_lease(self, pending, now)
        return super()._play(now, frames, events, state)

    def _start(self, now):
        super()._start(now)
        normal_path = getattr(self.natural, "_smores_original_check_path", self.natural._check_path)
        self.natural._smores_original_check_path = normal_path
        def held_path(stances, frames, legs, pitches=None, *, payload=False):
            adapter = (getattr(self, "_smores_payload_adapter", None)
                       or (getattr(self, "original_action_pair_scope", None) or {}).get("adapter"))
            owned = getattr(self, "_smores_payload_scratch_owner", False)
            if not owned:
                from cooke.human.human_recovery_pair_lease import activate_original_action_pairs
                activate_original_action_pairs(self)
            if owned or adapter is not None:
                result = normal_path(stances, frames, legs, pitches, payload=False)
                if not owned and not getattr(self, "_smores_in_move", False) and self.attached:
                    from .recovery_geometry import check_held_clip
                    base = np.asarray([self.natural.base_q(s, None if pitches is None else pitches[k])
                                       for k, s in enumerate(stances)])
                    check_held_clip(adapter, frames, (base, legs), require_departure=False)
                    self.held_stance_clearance(adapter, frames, base, legs)
                return result
            return normal_path(stances, frames, legs, pitches, payload=payload)
        self.natural._check_path = held_path
        def native_legs(stances):
            from cooke.human import human_retarget
            from cooke.human.human_retarget import base_transform, gait

            natural, ik = self.natural, self.body.ik
            z = float(natural.home_T[2, 3])
            stride = human_retarget.STEP_LENGTH
            human_retarget.STEP_LENGTH = .08
            try:
                feet, _ = gait(np.asarray(stances)[:, :3], self.body.model, natural.sh.IK_DT, z)
            finally:
                human_retarget.STEP_LENGTH = stride
            addresses = [ik._qadr(name) for name in self.leg_names]
            joints = [self.model.joint(name).id for name in self.leg_names]
            ranges = self.model.jnt_range[joints]
            limited = self.model.jnt_limited[joints].astype(bool)
            lower = np.where(limited, ranges[:, 0], -np.inf)
            upper = np.where(limited, ranges[:, 1], np.inf)
            saved, transform, result = ik.d.qpos.copy(), self.body.T.copy(), []
            max_error, max_correction = 0.0, 0.0
            try:
                for k, pose in enumerate(stances):
                    ik.set_base(base_transform(pose[0], pose[1], z, pose[2]))
                    ik.legs({side: feet[side][k] for side in "lr"})
                    raw = ik.d.qpos[addresses].copy()
                    bounded = np.clip(raw, lower, upper)
                    max_correction = max(max_correction, float(np.max(np.abs(raw - bounded))))
                    if max_correction > 1e-4:
                        raise ValueError(f"native leg IK exceeded scene bounds by {max_correction:.6f}rad")
                    ik.d.qpos[addresses] = bounded
                    mujoco.mj_kinematics(ik.m, ik.d)
                    for side in "lr":
                        actual = ik.R_wb @ ik.d.xpos[ik.m.body(side + "_foot_roll").id] + ik.t_wb
                        max_error = max(max_error, float(np.linalg.norm(actual - feet[side][k, :3])))
                    if max_error > .025:
                        raise ValueError(f"native gait foot target missed by {max_error:.6f}m")
                    result.append(bounded)
            finally:
                ik.d.qpos[:] = saved
                ik.set_base(transform)
                mujoco.mj_kinematics(ik.m, ik.d)
            self._emit("smores_native_gait_solve", max_foot_target_error_m=max_error,
                       max_joint_correction_rad=max_correction, frames=len(result),
                       pelvis_height_m=z, reference_subtraction=False)
            return np.asarray(result)

        self.natural._legs = native_legs

    def _move(self, by_hand, objects):
        from cooke.human.human_recovery_pair_lease import activate_original_action_pairs
        activate_original_action_pairs(self)
        from cooke.human import human_skills
        from cooke.human import natural_human
        from cooke.human import human_eef

        from .far_base import strip_board_reach
        by_hand, board_reach = strip_board_reach(by_hand)
        previous_moving = getattr(self, "_smores_in_move", None)
        previous_stance = self.hold_stance
        by_hand = self.material_lower_clearance(by_hand)
        retain_stance = any(axes.get("retain_stance", False) for axes in by_hand.values())
        if retain_stance:
            by_hand = {side: {key: value for key, value in axes.items() if key != "retain_stance"}
                       for side, axes in by_hand.items()}

        close_only = self.pick_close_pose_hold_sides(by_hand)
        saved_solve = None
        redundant_open = self.redundant_empty_open_hands(by_hand)
        saved_grip_seconds = human_eef.GRIP_SECONDS
        if redundant_open:
            human_eef.GRIP_SECONDS = 0.

        saved = (human_skills.SKILL_MAX_STEP, natural_human.HOME_RADIUS,
                 human_skills.SKILL_MISS_M, human_skills.SKILL_MAX_LEAN_DEG)
        human_skills.SKILL_MAX_STEP = getattr(self, "placement_stance_limit_m", None) or .55
        natural_human.HOME_RADIUS = getattr(self, "placement_home_radius_m", None) or .65
        if getattr(self, "placement_tolerance_m", None) is not None:
            human_skills.SKILL_MISS_M = self.placement_tolerance_m
        if getattr(self, "placement_lean_limit_deg", None) is not None:
            human_skills.SKILL_MAX_LEAN_DEG = self.placement_lean_limit_deg
        try:
            self._smores_in_move = True
            if retain_stance:
                self.hold_stance = True
            if close_only:
                self.sync_pose()
                material = self.material_pick_close_target()
                if material is not None:
                    self._emit("smores_material_pick_close_tracking", item=material, hands=close_only,
                               measured_pinch_world={side: self.measured_pinch(side).tolist() for side in close_only},
                               object_pose_changed=False)
                else:
                    saved_solve = self.body.solve
                    def fingers_only(goals, *, rotations=()):
                        for side in close_only:
                            self.body.ik.set_fingers(side, self.body._fingers(side))
                        mujoco.mj_kinematics(self.body.ik.m, self.body.ik.d)
                    self.body.solve = fingers_only
                    self._emit("smores_pick_close_pose_hold", hands=close_only,
                               measured_wrist_world={side: self._hand_pose(side)[0].tolist() for side in close_only},
                               measured_pinch_world={side: self.measured_pinch(side).tolist() for side in close_only},
                               posture="actual arms/waist/base held; existing natural finger closure only")
            rest_weight = max([0.0] + [float(axes.get("rest_trunk_weight", 0.0)) for axes in by_hand.values()])
            if rest_weight:
                by_hand = {side: {k: v for k, v in axes.items() if k != "rest_trunk_weight"}
                           for side, axes in by_hand.items()}
            trust_rad = max([0.0] + [float(axes.get("waypoint_trust_rad", 0.0)) for axes in by_hand.values()])
            if trust_rad:
                by_hand = {side: {k: v for k, v in axes.items() if k != "waypoint_trust_rad"}
                           for side, axes in by_hand.items()}
            start_joints = np.asarray(self.body.joints(), float).copy()
            measured = np.allclose(start_joints, self.data.qpos[[int(self.model.joint(n).qposadr[0]) for n in self.body.names]], atol=MEASURED_START_ATOL_RAD)
            floored, floor = self.held_height_floor(by_hand, measured_start=measured)
            adapter = (getattr(self, "_smores_payload_adapter", None)
                       or (getattr(self, "original_action_pair_scope", None) or {}).get("adapter"))

            def plan(commands):
                with retained_trunk_solve(self, rest_weight), continuous_waypoint_solve(trust_rad):
                    planned = super(SmoresMotionController, self)._move(commands, objects)
                planned = self.material_lift_measured_start(planned, adapter, start_joints=start_joints)
                if (planned[0] is not None and adapter is not None and self.attached
                        and not getattr(self, "_smores_payload_scratch_owner", False)):
                    from .recovery_geometry import check_held_clip
                    try:
                        check_held_clip(adapter, planned[0], self.natural.pending, planned[1])
                    except (SkillError, ValueError, RuntimeError) as exc:
                        self.sync_pose()
                        planned = None, None, str(exc)
                return planned

            result = plan(floored)
            if floor is not None:
                met = result[0] is not None
                refusal = None if met else str(result[2])
                self._emit("smores_held_height_floor" if met else "smores_held_height_floor_unmet",
                           reason=refusal, **floor)
                if not met:
                    result = plan(by_hand)
                if adapter is not None and not getattr(self, "_smores_payload_scratch_owner", False):
                    adapter.runtime.events.append(dict(kind="human_held_height_floor", actor=adapter.actor,
                        t=float(self.data.time), met=met, native_fallback_ok=None if met else result[0] is not None,
                        floored_refusal=refusal, **floor))
            if result[0] is None and board_reach:
                result = self.far_board_reach(plan, [floored] if floor is None else [floored, by_hand],
                                              board_reach, result)
            self.last_smores_preview = dict(reason=result[2], native_failure=deepcopy(self.natural.reach_failure))
            if result[0] is not None:
                if redundant_open:
                    self._emit('smores_redundant_empty_open_skipped', hands=redundant_open,
                               phase=self.phase_name, grip_events=result[1],
                               nominal_duplicate_hold_s=saved_grip_seconds * self.slowdown)
                residuals = {side: float(np.linalg.norm(self.body.pinch(side) -
                    np.array([axes[k] for k in ("x", "y", "z")])))
                    for side, axes in by_hand.items() if all(k in axes for k in ("x", "y", "z"))}
                self.last_smores_preview["accepted_fk_residual_m"] = residuals
                self.last_smores_preview["accepted_body_transform"] = self.body.T.tolist()
                self.last_smores_preview["accepted_hand_rotation_h"] = {
                    side: self.body.hand_rotation(side).tolist() for side in by_hand}
                self.last_smores_preview["accepted_pinch_h"] = {
                    side: self.body.pinch(side).tolist() for side in by_hand}
                self.last_smores_preview["accepted_native_qpos"] = self.body.ik.d.qpos.tolist()
                self.last_smores_preview["accepted_lean_deg"] = self.body.lean_deg()
                self.last_smores_preview["accepted_orientation_error_deg"] = {
                    side: float(np.degrees(Rotation.from_matrix(np.asarray(target).T @
                                             self.body.hand_rotation(side)).magnitude()))
                    for side, target in self.wrist_rotation.items() if target is not None and side in by_hand}
                ik = self.body.ik
                self.last_smores_preview["accepted_native_joint_excess_rad"] = max([0.] + [
                    max(float(ik.m.jnt_range[j, 0] - ik.d.qpos[ik.m.jnt_qposadr[j]]),
                        float(ik.d.qpos[ik.m.jnt_qposadr[j]] - ik.m.jnt_range[j, 1]), 0.)
                    for j in range(ik.m.njnt) if ik.m.jnt_limited[j]])
            if result[0] is None:
                self._emit("smores_reach_failure", phase=self.phase_name,
                           commanded_hands=by_hand, native_failure=self.natural.reach_failure,
                           reason=result[2])
            return result
        finally:
            self.hold_stance = previous_stance
            if previous_moving is None:
                self.__dict__.pop("_smores_in_move", None)
            else:
                self._smores_in_move = previous_moving
            if saved_solve is not None:
                self.body.solve = saved_solve
            human_eef.GRIP_SECONDS = saved_grip_seconds
            (human_skills.SKILL_MAX_STEP, natural_human.HOME_RADIUS,
             human_skills.SKILL_MISS_M, human_skills.SKILL_MAX_LEAN_DEG) = saved

    def far_board_reach(self, plan, candidates, tags, refused):
        """Extended reach for a move tagged ``board_reach`` (smores.far_base).

        Only after the ordinary plan was refused for distance (the hand short of
        its target or the trunk past its lean) by at most ``max_extra_m``. An
        in-air carry via point is tried with arrival within ``via_tolerance_m``
        with its commanded wrist turn soft, then also shortened toward the
        hand by the reported miss (a lower lift; the payload sweep still checks
        it), all at the ordinary lean; every move is finally tried with the
        trunk allowed to ``lean_deg`` (a placement keeps its tolerance and hard
        wrist turn and gets only this). Native foot, fixture, payload and
        partner checks are unchanged. Otherwise the original refusal and its
        native failure are returned unchanged.
        """
        from cooke.human import human_skills
        from .far_base import distance_refusal, relaxed_commands, shortened_via
        text = str(refused[2] or "")
        failure = deepcopy(self.natural.reach_failure)
        misses = (failure or {}).get("residual_m") or {}
        miss = max([float(v) for v in misses.values()] or [0.])
        limit = max(float(tag.get("max_extra_m", 0.)) for tag in tags.values())
        if not failure or not distance_refusal([text]) or miss > limit:
            self._emit("smores_far_board_reach_skipped", phase=self.phase_name, refused=text, refused_miss_m=miss,
                       native_failure=bool(failure), max_extra_m=limit)
            return refused
        lean = max(float(tag.get("lean_deg", 0.)) for tag in tags.values())
        via = any(tag.get("via") for tag in tags.values())
        pinch = {side: np.asarray(self.body.pinch(side), float).copy() for side in tags}
        relaxed = lambda c: relaxed_commands(c, tags)  # noqa: E731
        ladder = ([("via tolerance, soft wrist", None, True, relaxed),
                   ("shortened via, soft wrist", None, True,
                    lambda c: relaxed_commands(shortened_via(c, tags, pinch, miss), tags))]
                  if via else []) + [("deeper lean", lean, via, relaxed)]
        missing = object()
        saved_lean = getattr(self, "motion_lean_deg", missing)
        saved_soft = getattr(self, "soft_wrist_turns", missing)
        saved_skill_lean = human_skills.SKILL_MAX_LEAN_DEG
        result, used, attempts = refused, None, []
        try:
            for name, envelope, soft, build in ladder:
                if envelope is not None:
                    self.motion_lean_deg = max(envelope, float(getattr(self, "motion_lean_deg", 0.) or 0.))
                    human_skills.SKILL_MAX_LEAN_DEG = max(envelope, saved_skill_lean)
                if soft:
                    self.soft_wrist_turns = True
                elif saved_soft is missing:
                    self.__dict__.pop("soft_wrist_turns", None)
                else:
                    self.soft_wrist_turns = saved_soft
                for commands in candidates:
                    result = plan(build(commands))
                    attempts.append(dict(attempt=name, ok=result[0] is not None,
                                         reason=None if result[0] is not None else str(result[2])[:200]))
                    if result[0] is not None:
                        break
                if result[0] is not None:
                    used = name
                    break
        finally:
            if saved_lean is missing:
                self.__dict__.pop("motion_lean_deg", None)
            else:
                self.motion_lean_deg = saved_lean
            if saved_soft is missing:
                self.__dict__.pop("soft_wrist_turns", None)
            else:
                self.soft_wrist_turns = saved_soft
            human_skills.SKILL_MAX_LEAN_DEG = saved_skill_lean
        row = dict(phase=self.phase_name, refused=text, refused_miss_m=miss, lean_limit_deg=lean, accepted_by=used,
                   attempts=attempts, via={side: bool(tag.get("via")) for side, tag in tags.items()},
                   ok=result[0] is not None, goal_credit=False)
        if result[0] is None:
            retry_failure = deepcopy(self.natural.reach_failure)
            self.natural.reach_failure = failure
            self._emit("smores_far_board_reach_refused", retry_reason=str(result[2]), retry_failure=retry_failure,
                       **row)
            return refused
        row.update(accepted_lean_deg=float(self.body.lean_deg()),
                   accepted_residual_m={side: float(np.linalg.norm(self.body.pinch(side) - np.array(
                       [axes[k] for k in ("x", "y", "z")]))) for side, axes in candidates[0].items()
                       if all(k in axes for k in ("x", "y", "z"))})
        self._emit("smores_far_board_reach", **row)
        return result

    def held_stance_clearance(self, adapter, frames, base, legs):
        """Refuse a stance step that carries one held material close to fixed geometry.

        A step moves the held piece with the body. Ending it within
        HELD_STANCE_CLEARANCE_M of a static fixture (one run: the cracker came
        to rest on the edge of a heater stand foot) leaves the next arm clip no
        room. Only a step that ends closer than both the bound and its own
        start (by 2 mm) is refused; stance_frames then tries a shorter step or reaches
        from the current stance. Native distances, no masks, no credit.
        """
        if adapter is None or len(self.attached) != 1 or not len(frames):
            return
        name, (hand, relative, relative_rotation) = next(iter(self.attached.items()))
        rt = adapter.runtime
        if name not in getattr(rt, "materials", {}):
            return
        config = (getattr(self, "smores_motion_config", None) or {})
        required = float(config.get("held_stance_clearance_m", HELD_STANCE_CLEARANCE_M))
        if required <= 0.:
            return
        from .recovery_geometry import fixed_geometry
        model = self.model
        addresses = [int(model.joint(n).qposadr[0]) for n in self.body.names]
        own = [int(g) for g in adapter.geoms(name)]
        collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        body = rt.body(name)
        joint = int(model.body_jntadr[body])
        if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            return
        address = int(model.jnt_qposadr[joint])
        scratch = mujoco.MjData(model)

        def clearance(index):
            scratch.qpos[:] = self.data.qpos
            scratch.qpos[addresses] = frames[index]
            if base is not None:
                scratch.qpos[self.base_adr] = base[index]
                if legs is not None:
                    scratch.qpos[self.leg_adr] = legs[index]
            mujoco.mj_kinematics(model, scratch)
            wrist = self.hand_body[hand]
            rotation = scratch.xmat[wrist].reshape(3, 3)
            quaternion = np.empty(4)
            mujoco.mju_mat2Quat(quaternion, (rotation@relative_rotation).reshape(9))
            scratch.qpos[address:address+3] = scratch.xpos[wrist]+rotation@relative
            scratch.qpos[address+3:address+7] = quaternion
            mujoco.mj_kinematics(model, scratch)
            centre = scratch.geom_xpos+np.einsum("nij,nj->ni", scratch.geom_xmat.reshape(-1, 3, 3), model.geom_aabb[:, :3])
            extent = np.einsum("nij,nj->ni", np.abs(scratch.geom_xmat.reshape(-1, 3, 3)), model.geom_aabb[:, 3:])
            lo, hi = (centre-extent)[own].min(axis=0)-required, (centre+extent)[own].max(axis=0)+required
            near = np.flatnonzero(collidable & np.all(centre+extent > lo, axis=1) & np.all(centre-extent < hi, axis=1))
            best, witness = required, None
            for other in near:
                if int(other) in own or not fixed_geometry(adapter, int(other)):
                    continue
                for geom in own:
                    gap = float(mujoco.mj_geomDistance(model, scratch, geom, int(other), required, None))
                    if gap < best:
                        best, witness = gap, int(other)
            return best, witness

        start, _ = clearance(0)
        end, witness = clearance(len(frames)-1)
        if end < required and end < start-.002:
            self._emit("smores_held_stance_clearance_refused", item=name, start_clearance_m=start,
                       end_clearance_m=end, required_m=required, witness_geom=witness)
            raise ValueError(f"the step would bring the held {name} within {required:.3f}m of fixed geometry "
                             f"@geom:{witness} ({end:.4f}m)")

    def held_height_floor(self, by_hand, *, measured_start=True):
        """Keep one held material from dipping below where its clip starts and ends.

        From a far, low reach the weighted IK fit drops the first frames of a
        held clip well below the measured piece (one run at 62 s: 68 mm, into a
        heater stand foot beside the piece; every reroute started with the same
        dip). The native per-frame payload floor (solve_clear) raises any
        solved frame whose carried box would fall below min(start, end) payload
        height - tolerance. A clip ending lower (a placement) still descends to
        its endpoint; nothing is ever lowered. Geometry, held state and the
        clip's own endpoints only. Human-only plausibility aid, no goal credit.
        Returns (commands, audit row) or (commands, None) when out of scope.
        """
        config = dict(HELD_HEIGHT_FLOOR, **dict(
            (getattr(self, "smores_motion_config", None) or {}).get("held_height_floor") or {}))
        adapter = (getattr(self, "_smores_payload_adapter", None)
                   or (getattr(self, "original_action_pair_scope", None) or {}).get("adapter"))
        if not config.get("enabled") or not measured_start or adapter is None or len(self.attached) != 1:
            return by_hand, None
        name, (hand, _, _) = next(iter(self.attached.items()))
        axes = by_hand.get(hand) or {}
        if (name not in getattr(adapter.runtime, "materials", {}) or "payload_clearance" in axes
                or not any(axis in axes for axis in ("x", "y", "z"))):
            return by_hand, None
        boxes = adapter.boxes(name)
        if not boxes:
            return by_hand, None
        signs = np.asarray(list(product((-1., 1.), repeat=3)))
        points = np.vstack([box.center+(signs*box.half)@box.rotation.T for box in boxes])
        wrist, rotation = self._hand_pose(hand)
        vertices = (points-wrist)@rotation
        body = self.body
        ik_rotation = body.hand_rotation(hand)
        pinch = np.asarray(body.pinch(hand), float)
        ik_wrist = pinch-ik_rotation@body.grasp_offset(hand)
        start_low = float((vertices@ik_rotation.T)[:, 2].min()+ik_wrist[2])
        end_low = start_low+(float(axes["z"])-float(pinch[2]) if "z" in axes else 0.)
        floor = min(start_low, end_low)-float(config["tolerance_m"])
        targets = {side: dict(value) for side, value in by_hand.items()}
        targets[hand]["payload_clearance"] = dict(vertices=vertices.tolist(), floor=floor)
        return targets, dict(item=name, hand=hand, phase=getattr(self, "phase_name", None),
                             start_payload_low_h=start_low, end_payload_low_h=end_low, floor_h=floor,
                             tolerance_m=float(config["tolerance_m"]), goal_credit=False)

    def material_lift_measured_start(self, result, adapter, *, start_joints=None):
        """Start a held material clip from the measured Human pose.

        The weighted IK fit can place the first frame's wrist well below the
        measured wrist (27 mm in one fixture, 60 mm in one run), so the held piece
        is predicted, and commanded, to dip into what lies under it. For a
        clip of one registered held material that starts at the measured pose
        (start_joints, the solver state before planning, equals the measured
        joints), the joint/base/leg offset between the measured pose and the
        first planned frame decays with a min-jerk weight over the clip: frame
        0 equals the measured pose and the planned endpoint is unchanged. It is
        kept only when no blended frame carries the piece below the lower of
        its measured and planned end heights. All admission and clip checks
        then run on the blended frames. Human-only cosmetic help, no credit.
        """
        frames, events, _ = result
        config = (getattr(self, "smores_motion_config", None) or {}).get("measured_lift_start", {})
        phases = config.get("phases", MEASURED_LIFT_PHASES)
        if (frames is None or events or len(frames) < 3 or (phases is not None and self.phase_name not in phases)
                or adapter is None or len(self.attached) != 1):
            return result
        name, (hand, relative, _) = next(iter(self.attached.items()))
        rod = (self.phase_name in ROD_MEASURED_LIFT_PHASES
               and any(it.get("skewer") == name for it in (getattr(adapter.runtime, "items", None) or {}).values()))
        if name not in getattr(adapter.runtime, "materials", {}) and not rod:
            return result
        model, data = self.model, self.data
        addresses = [int(model.joint(n).qposadr[0]) for n in self.body.names]
        if (start_joints is not None and not np.allclose(start_joints, data.qpos[addresses], atol=MEASURED_START_ATOL_RAD)
                and not rod):
            return result
        pending = self.natural.pending
        wrist = self.hand_body[hand]
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = data.qpos
        scratch.mocap_pos[:] = data.mocap_pos
        scratch.mocap_quat[:] = data.mocap_quat

        def pose(index, rows, base, legs):
            scratch.qpos[addresses] = rows[index]
            if base is not None:
                scratch.qpos[self.base_adr] = base[index]
                if legs is not None:
                    scratch.qpos[self.leg_adr] = legs[index]
            mujoco.mj_kinematics(model, scratch)
            rotation = scratch.xmat[wrist].reshape(3, 3).copy()
            return scratch.xpos[wrist].copy(), rotation, scratch.xpos[wrist]+rotation@relative

        measured_wrist, measured_rotation = self._hand_pose(hand)
        measured_payload = measured_wrist+measured_rotation@relative
        base = None if pending is None else np.asarray(pending[0], float)
        legs = None if pending is None or pending[1] is None else np.asarray(pending[1], float)
        rows = [np.asarray(f, float) for f in frames]
        first_wrist, first_rotation, first_payload = pose(0, rows, base, legs)
        end_wrist = pose(len(rows)-1, rows, base, legs)[0]
        row = dict(item=name, hand=hand, phase=self.phase_name, frames=len(rows),
                   planned_first_wrist_offset_m=float(np.linalg.norm(measured_wrist-first_wrist)),
                   planned_first_wrist_dz_m=float(first_wrist[2]-measured_wrist[2]),
                   planned_first_wrist_angle_deg=float(np.degrees(
                       Rotation.from_matrix(first_rotation@measured_rotation.T).magnitude())),
                   planned_first_payload_drop_m=float(measured_payload[2]-first_payload[2]),
                   planned_endpoint_rise_m=float(end_wrist[2]-measured_wrist[2]), goal_credit=False)
        live = not getattr(self, "_smores_payload_scratch_owner", False)

        def declined(reason):
            self._emit("smores_material_lift_measured_start_declined", reason=reason, **row)
            if live:
                adapter.runtime.events.append(dict(kind="human_source_lift_measured_start_declined",
                    actor=adapter.actor, t=float(data.time), reason=reason, **row))
            return result
        row["planned_first_payload_offset_m"] = float(np.linalg.norm(measured_payload-first_payload))
        if row["planned_first_payload_drop_m"] <= float(config.get("min_drop_m", .003)) and not (
                rod and row["planned_first_payload_offset_m"] > ROD_MEASURED_LIFT_OFFSET_M):
            return result
        row["rod"] = bool(rod)
        if (row["planned_first_wrist_offset_m"] > float(config.get("max_offset_m", .06))
                or row["planned_first_wrist_angle_deg"] > float(config.get("max_angle_deg", 15.))):
            return declined("first-frame mismatch exceeds bound")
        u = np.linspace(0., 1., len(rows))
        weight = 1.-u**3*(10.-15.*u+6.*u*u)
        delta = data.qpos[addresses]-rows[0]
        blended = [r+w*delta for r, w in zip(rows, weight)]
        new_base = new_legs = None
        if base is not None:
            new_base = base+weight[:, None]*(data.qpos[self.base_adr]-base[0])
            if legs is not None:
                new_legs = legs+weight[:, None]*(data.qpos[self.leg_adr]-legs[0])
        lows = [pose(k, blended, new_base, new_legs)[2][2] for k in range(len(blended))]
        row.update(blended_first_payload_residual_m=float(np.linalg.norm(
                       pose(0, blended, new_base, new_legs)[2]-measured_payload)),
                   blended_min_payload_rise_m=float(min(lows)-measured_payload[2]),
                   blended_endpoint_payload_rise_m=float(lows[-1]-measured_payload[2]))
        if row["blended_first_payload_residual_m"] > .002:
            return declined("blended first frame does not reproduce the measured pose")
        planned_end = pose(len(rows)-1, rows, base, legs)[2][2]
        row.update(blended_dip_below_lower_end_m=float(min(measured_payload[2], planned_end)-min(lows)))
        if row["blended_dip_below_lower_end_m"] > .001:
            return declined("blended clip still dips below its measured start and planned end")
        if pending is not None:
            self.natural.pending = (new_base, new_legs)
        row.update(endpoint_unchanged=True,
                   scope="Human lift frames start at the measured pose; endpoint and all checks unchanged")
        self._emit("smores_material_lift_measured_start", **row)
        if live:
            adapter.runtime.events.append(dict(kind="human_source_lift_measured_start", actor=adapter.actor,
                                               t=float(data.time), **row))
        return blended, events, result[2]

    def material_lower_clearance(self, by_hand):
        """Use the native per-waypoint FK correction for one Human base descent.

        A clear requested endpoint can still produce an unsafe intermediate IK
        frame. The existing solver corrects its payload floor before retaining
        each frame; the ordinary complete collision checks still admit the clip.
        """
        adapter = getattr(self, "_smores_payload_adapter", None)
        if (self.phase_name != "lower ingredient onto measured receiving support"
                or adapter is None or adapter.task != "PlaceBottomCracker"
                or getattr(adapter.skills.band, "side", None) != "human"):
            return by_hand
        name = adapter.binding.get("material")
        if name not in self.attached or name not in adapter.runtime.materials:
            return by_hand
        hand = self.attached[name][0]
        if hand not in by_hand or not all(axis in by_hand[hand] for axis in ("x", "y", "z")):
            return by_hand
        floors = [adapter.receiving_floor(geom) for geom in adapter.intended()[1]]
        if len(floors) != 1 or floors[0] is None:
            return by_hand
        wrist, rotation = self._hand_pose(hand)
        signs = np.asarray(list(product((-1., 1.), repeat=3)))
        boxes = adapter.boxes(name)
        if not boxes:
            return by_hand
        points = np.vstack([box.center+(signs*box.half)@box.rotation.T for box in boxes])
        targets = {side: dict(axes) for side, axes in by_hand.items()}
        targets[hand]["payload_clearance"] = dict(vertices=((points-wrist)@rotation).tolist(),
            floor=float(self.frame.point([0., 0., floors[0][2]+.001])[2]))
        return targets

    def pick_close_pose_hold_sides(self, by_hand):
        """Only an actual empty-hand, grip-only acquisition latches posture."""
        if len(by_hand) != 1 or any(set(axes) != {"gripper"} for axes in by_hand.values()):
            return []
        return [side for side, axes in by_hand.items() if float(axes["gripper"]) < .5
                and self.body.held[side] is None and not any(entry[0] == side for entry in self.attached.values())]

    def material_pick_close_target(self):
        """Opt in only for the selected registered material's actual capture."""
        adapter = getattr(self, "_smores_payload_adapter", None)
        selected = getattr(self, "allowed", None)
        if adapter is not None and selected is not None and len(selected) == 1:
            return selected[0] if selected[0] in adapter.runtime.materials else None
        return None

    def redundant_empty_open_hands(self, by_hand):
        """Skip only duplicate finger holds, never real opening or closing."""
        if not getattr(self, 'smores_motion_config', {}).get('skip_redundant_empty_open', False):
            return []
        grips = {side: axes['gripper'] for side, axes in by_hand.items() if 'gripper' in axes}
        if not grips:
            return []
        for side, value in grips.items():
            if (not np.isfinite(value) or value < .5 or self.body.held[side] is not None
                    or any(entry[0] == side for entry in self.attached.values())
                    or self.body.closure[side] != 0. or side in self.natural.bowl_grasps):
                return []
        return sorted(grips)

    def release_empty_engagements(self):
        """Discard stale task targets only for physically unoccupied hands."""
        for side in ('l', 'r'):
            attachments = [item for item, value in self.attached.items() if value[0] == side]
            if self.body.held[side] is not None or attachments:
                continue
            previous = self.body.engaged[side]
            self.body.engaged[side] = None
            self._emit('smores_atomic_empty_hand_relaxed', hand=side,
                       previous_engaged_h=None if previous is None else previous.tolist(),
                       held=None, attachments=[], physical_pose_unchanged=True)

    def begin(self, phases, now):
        clear_smores_motion_helpers(self, "new atomic action")
        self.__dict__.pop("_smores_payload_adapter", None)
        self.restore_clamp_pair_position_weight()
        self.restore_rail_placement_tolerance()
        self.clear_clamp_support("new atomic action")
        self.finite_shaft_grasp = None
        self.retract = True
        self.placement_tolerance_m = None
        self.placement_position_weight = None
        self.placement_lean_limit_deg = None
        self.placement_stance_limit_m = None
        self.placement_home_radius_m = None
        continued = []
        if self.natural is not None:
            for item, (side, _, _) in self.attached.items():
                continued.append((side, item, deepcopy(self.natural.bowl_grasps.get(side)),
                                  deepcopy(self.natural.carried_grasps.get(side))))
        super().begin(phases, now)
        self.release_empty_engagements()
        for side, item, bowl, carried in continued:
            if bowl is not None:
                self.natural.bowl_grasps[side] = bowl
            if carried is not None:
                self.natural.carried_grasps[side] = carried
            self.natural.adopt_grasp(side, item)
            self._emit("smores_grasp_continued", hand=side, item=item)

    def clear_clamp_support(self, reason):
        self.clear_shaft_support(reason)
        support = getattr(self, "clamp_support", None)
        if support is not None:
            top = support["top"]
            if (support.get("top_compliance") and top in self.attached
                    and self.attached[top][0] == "l" and self.body.held["l"] == top):
                mujoco.mj_kinematics(self.model, self.data)
                wrist_position, wrist_rotation = self._hand_pose("l")
                top_id = self.model.body("prop_" + top).id
                position = self.data.xpos[top_id].copy()
                rotation = self.data.xmat[top_id].reshape(3, 3).copy()
                self.attached[top] = ("l", wrist_rotation.T @ (position - wrist_position),
                                      wrist_rotation.T @ rotation)
                self._emit("smores_human_clamp_grasp_rebase", top=top, reason=reason,
                           position=position.tolist(), rotation=rotation.tolist(), new_attachment=False)
            self._emit("smores_human_clamp_support_end", reason=reason,
                       top=top, food=support["food"], held=dict(self.body.held),
                       maximum_wrist_deviation_m=support.get("maximum_wrist_deviation_m"),
                       maximum_wrist_deviation_deg=support.get("maximum_wrist_deviation_deg"),
                       maximum_top_corner_deviation_m=support.get("maximum_top_corner_deviation_m"),
                       maximum_pinch_grasp_gap_m=support.get("maximum_pinch_grasp_gap_m"))
            self.clamp_support = None

    def clear_shaft_support(self, reason):
        guide = getattr(self, "shaft_support", None)
        if guide is not None:
            self._emit("smores_human_shaft_guide_end", reason=reason, skewer=guide["skewer"],
                       food=guide["food"], actual_attached=guide["skewer"] in self.attached)
        self.shaft_support = None
        self.shaft_support_pending = None

    def block(self, reason, now=None):
        clear_smores_motion_helpers(self, "motion blocked: " + reason)
        self.__dict__.pop("_smores_payload_adapter", None)
        self.restore_clamp_pair_position_weight()
        self.restore_rail_placement_tolerance()
        self.clear_clamp_support("motion blocked: " + reason)
        return super().block(reason, now)

    def set_clamp_pair_position_weight(self, weight):
        if weight is None:
            return
        weight = float(weight)
        if not np.isfinite(weight) or weight != 50.:
            raise SkillError("experimental clamp pair position weight must be 50")
        if not hasattr(self, "clamp_pair_saved_position_weight"):
            self.clamp_pair_saved_position_weight = getattr(self, "placement_position_weight", None)
        self.placement_position_weight = weight
        self._emit("smores_clamp_pair_position_weight", stage="begin", weight=weight,
                   previous=self.clamp_pair_saved_position_weight)

    def restore_clamp_pair_position_weight(self):
        if hasattr(self, "clamp_pair_saved_position_weight"):
            self.placement_position_weight = self.clamp_pair_saved_position_weight
            del self.clamp_pair_saved_position_weight
            self._emit("smores_clamp_pair_position_weight", stage="restore",
                       weight=self.placement_position_weight)

    def restore_rail_placement_tolerance(self):
        if hasattr(self, "rail_saved_placement_tolerance"):
            self.placement_tolerance_m = self.rail_saved_placement_tolerance
            del self.rail_saved_placement_tolerance

    def set_clamp_capture_stance(self, planned_stance, task_variant):
        self.stance_goal = None if task_variant == "smores_preloaded_v2" else np.asarray(planned_stance).copy()
        self._emit("smores_clamp_capture_stance", task_variant=task_variant,
                   preview_stance=np.asarray(planned_stance).tolist(),
                   forced_lift_stance=None if self.stance_goal is None else self.stance_goal.tolist())

    def has_left_pressing_grasp(self, top):
        grip, closure = float(self.body.gripper["l"]), float(self.body.closure["l"])
        return (self.attached.get(top, (None,))[0] == "l" and self.body.held["l"] == top
                and np.all(np.isfinite([grip, closure])) and grip < .5 and 0. <= closure <= 1.)

    def _detach(self, label):
        pending = getattr(self, "shaft_support_pending", None)
        support = getattr(self, "clamp_support", None)
        if support is not None and label == support["top"]:
            self.clear_clamp_support("actual left pressing grasp released")
        guide = None
        if pending is not None and label == pending["skewer"]:
            support = getattr(self, "clamp_support", None)
            if (support is None or any(support[key] != pending[key] for key in ("skewer", "food", "top"))
                    or self.attached.get(label, (None,))[0] != "r"
                    or not self.has_left_pressing_grasp(support["top"])):
                raise InteractionBlocked("shaft guide requires the declared right rod and actual left pressing grasp")
            m, d = self.model, self.data
            mujoco.mj_forward(m, d)
            evidence = clamp_native_support_evidence(m, d, support)
            if not evidence["valid"]:
                raise InteractionBlocked("shaft guide admission requires actual four support contacts")
            rod, food = m.body("prop_" + label).id, m.body("prop_" + support["food"]).id
            shaft = m.geom("prop_" + label + "_shaft").id
            wall = m.geom("prop_" + support["food"] + "_wall_z_-1").id
            walls = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith(
                     "prop_" + support["food"] + "_wall_") and (m.geom_contype[g] or m.geom_conaffinity[g])]
            distances = [float(mujoco.mj_geomDistance(m, d, shaft, g, .1, None)) for g in walls]
            rotation = d.xmat[food].reshape(3, 3).copy()
            center, axis = d.geom_xpos[shaft], d.geom_xmat[shaft].reshape(3, 3)[:, 2]
            radius, half = m.geom_size[shaft, :2]
            corridor = np.array([m.geom_size[wall, 0], m.geom_size[wall, 1] + radius,
                                 m.geom_size[wall, 1] + radius])
            endpoints = [rotation.T @ (center + sign * half * axis - d.xpos[food]) for sign in (-1., 1.)]
            active = bool(d.eq_active[m.equality("prop_" + label + "_marshmallow_weld").id])
            engaged = finite_segment_box_overlap(*endpoints, corridor)
            shaft_contacts = [dict(other_geom=m.geom(int(c.geom2 if c.geom1 == shaft else c.geom1)).name,
                                   distance_m=float(c.dist)) for c in d.contact if shaft in (c.geom1, c.geom2)]
            self._emit("smores_human_shaft_guide_admission", skewer=label, food=support["food"],
                       finite_bore_engaged=engaged, corridor_half_extents_m=corridor.tolist(),
                       shaft_endpoints_food=endpoints[0].tolist() + endpoints[1].tolist(),
                       minimum_shaft_wall_gap_m=min(distances, default=None), actual_shaft_contacts=shaft_contacts,
                       mount_active=active, **evidence)
            if active or not engaged or not distances or min(distances) < -.002:
                raise InteractionBlocked("shaft guide requires finite bore engagement and existing2mm penetration limit")
            guide = dict(skewer=label, food=support["food"], top=support["top"],
                         relative_position=rotation.T @ (d.xpos[rod] - d.xpos[food]),
                         relative_rotation=rotation.T @ d.xmat[rod].reshape(3, 3),
                         reference_position=d.xpos[food].copy(), reference_rotation=rotation,
                         max_displacement_m=support["max_displacement_m"], max_rotation_deg=support["max_rotation_deg"])
        super()._detach(label)
        if guide is not None:
            if label in self.attached or self.body.held["r"] is not None:
                raise InteractionBlocked("shaft guide cannot activate until the actual right release")
            self.shaft_support, self.shaft_support_pending = guide, None
            self._emit("smores_human_shaft_guide_begin", skewer=label, food=guide["food"],
                       frame="measured food frame", relative_position=guide["relative_position"].tolist(),
                       relative_rotation=guide["relative_rotation"].tolist(), initial_pose_changed=False,
                       axial_advance_relative_food_m=0., model="human sliding support/channel friction proxy; rod not freely simulated")

    def apply_shaft_support(self):
        guide = getattr(self, "shaft_support", None)
        if guide is None:
            return True
        top, rod = guide["top"], guide["skewer"]
        support = getattr(self, "clamp_support", None)
        if (support is None or any(support[key] != guide[key] for key in ("skewer", "food", "top"))
                or not self.has_left_pressing_grasp(top)
                or any(entry[0] == "r" for entry in self.attached.values())
                or self.body.held["r"] not in (None, rod)):
            self._fail(float(self.data.time), "shaft guide lost its left pressing grasp or free right-hand interval")
            return False
        m, d = self.model, self.data
        mujoco.mj_kinematics(m, d)
        food = m.body("prop_" + guide["food"]).id
        rotation, position = d.xmat[food].reshape(3, 3), d.xpos[food]
        displacement = float(np.linalg.norm(position - guide["reference_position"]))
        angle = float(np.degrees(Rotation.from_matrix(guide["reference_rotation"].T @ rotation).magnitude()))
        if (not np.all(np.isfinite([displacement, angle])) or displacement > guide["max_displacement_m"]
                or angle > guide["max_rotation_deg"]
                or d.eq_active[m.equality("prop_" + rod + "_marshmallow_weld").id]):
            self._fail(float(d.time), "shaft guide reference pose or inactive-mount bound violated")
            return False
        body = m.body("prop_" + rod).id
        joint = int(m.body_jntadr[body])
        if int(m.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_FREE):
            self._fail(float(d.time), "shaft guide requires the existing native rod free joint")
            return False
        address, dof = int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint])
        quaternion = Rotation.from_matrix(rotation @ guide["relative_rotation"]).as_quat()
        d.qpos[address:address + 3] = position + rotation @ guide["relative_position"]
        d.qpos[address + 3:address + 7] = quaternion[[3, 0, 1, 2]]
        d.qvel[dof:dof + 6] = 0.
        return True

    def _fail(self, now, reason):
        clear_smores_motion_helpers(self, "motion failed: " + reason)
        self.restore_clamp_pair_position_weight()
        self.restore_rail_placement_tolerance()
        self.clear_clamp_support("motion failed: " + reason)
        self.finite_shaft_grasp = None
        return super()._fail(now, reason)

    def _finish(self, now):
        clear_smores_motion_helpers(self, "atomic motion ended")
        self.restore_clamp_pair_position_weight()
        self.restore_rail_placement_tolerance()
        self.clear_clamp_support("atomic motion ended")
        self.finite_shaft_grasp = None
        try:
            return super()._finish(now)
        finally:
            self.__dict__.pop("_smores_payload_adapter", None)

    def validate_release(self, label):
        from cooke.human.human_recovery_pair_lease import close_original_action_pairs
        if not getattr(self, "_smores_payload_scratch_owner", False):
            close_original_action_pairs(self, "before unchanged native release/support checks")
        return super().validate_release(label)

    def validate_attach(self, side, label):
        region = getattr(self, 'finite_shaft_grasp', None)
        if region is None or side != 'r' or label != region['item']:
            return super().validate_attach(side, label)
        rod = self.model.body('prop_' + label).id
        food = self.model.body('prop_' + region['food']).id
        geometry = finite_shaft_grasp_geometry(self.measured_pinch(side), self.data.xpos[rod],
            self.data.xmat[rod].reshape(3, 3)[:, 0], region['half_length_m'], self.data.xpos[food])
        self._emit('smores_finite_shaft_admission', item=label, hand=side, **geometry)
        if (not all(np.isfinite(value) for value in geometry.values())
                or geometry['centerline_distance_m'] > .010 or geometry['end_margin_m'] < 0.
                or geometry['food_separation_m'] < .05):
            raise InteractionBlocked('grasp rejected: finite shaft requires radial10mm/end bounds/food50mm')
        self.validate_attachment_access(side, label)

    def _nearest(self, side, objects):
        selected = super()._nearest(side, objects)
        allowed = getattr(self, 'allowed', None)
        region = getattr(self, 'finite_shaft_grasp', None)
        if (selected is None and region is not None and side == 'r'
                and allowed is not None and region['item'] in allowed
                and region['item'] in objects and self.body.held[side] is None
                and region['item'] not in self.attached):
            rod = self.model.body('prop_' + region['item']).id
            food = self.model.body('prop_' + region['food']).id
            geometry = finite_shaft_grasp_geometry(self.frame.world_point(self.body.pinch(side)),
                self.data.xpos[rod], self.data.xmat[rod].reshape(3, 3)[:, 0],
                region['half_length_m'], self.data.xpos[food])
            admitted = (all(np.isfinite(value) for value in geometry.values())
                        and geometry['centerline_distance_m'] <= .010
                        and geometry['end_margin_m'] >= 0.
                        and geometry['food_separation_m'] >= .05)
            self._emit('smores_finite_shaft_selection', item=region['item'], hand=side,
                       admitted=bool(admitted), **geometry)
            if admitted:
                selected = region['item']
        if allowed is not None:
            pinch = self.body.pinch(side)
            self._emit('smores_grasp_candidate_distances', hand=side, phase=self.phase_name,
                       selected=selected, predicted_pinch_h=pinch.tolist(),
                       actual_pinch_world=self.measured_pinch(side).tolist(),
                       targets_h={item: np.asarray(objects[item]).tolist()
                                  for item in allowed if item in objects},
                       distances_m={item: float(np.linalg.norm(np.asarray(objects[item]) - pinch))
                                    for item in allowed if item in objects},
                       closure=float(self.body.closure[side]))
        return selected

    def _attach(self, side, label, *, manage_contacts=True):
        guide = getattr(self, "shaft_support", None)
        if guide is not None and label == guide["skewer"]:
            if side != "r" or not self.apply_shaft_support():
                raise InteractionBlocked("shaft guide requires the declared actual right regrasp")
            mujoco.mj_kinematics(self.model, self.data)
            self.clear_shaft_support("before actual right regrasp admission/bind")
        target = self.frame.world_point(self.objects_h()[label])
        actual = self.measured_pinch(side)
        self._emit("smores_grasp_measurement", item=label, hand=side,
                   actual_pinch=actual.tolist(), target=target.tolist(),
                   gap_m=float(np.linalg.norm(actual - target)))
        super()._attach(side, label, manage_contacts=manage_contacts)
        adapter = getattr(self, "_smores_payload_adapter", None)
        if (adapter is not None and label in adapter.runtime.materials
                and self.natural is not None):
            self.natural.adopt_grasp(side, label)
            self._emit("smores_material_grasp_retained", item=label, hand=side,
                       pinch_world=self.measured_pinch(side).tolist(),
                       wrist_rotation_world=self._hand_pose(side)[1].tolist(),
                       grasp_offset=self.natural.carried_grasps[side]["offset"].tolist(),
                       attachment_changed=False, object_pose_changed=False)


class SmoresMotionExecution:
    """A single human executor; ContactPolicy remains the contact owner."""

    def __init__(self, human, contact_policy):
        self.human, self.policy = human, contact_policy
        self.pose = HumanJointTrajectory(human.model, human.data)
        contact_policy.bind("smores_human", human)

    def carry_mounted_payloads(self):
        """Carry only already-admitted welded food with a human-held rod.

        Preserve the measured weld transform; cease immediately when the rod
        is released. Native constraints own every unheld assembly.
        """
        h, m, d = self.human, self.human.model, self.human.data
        mujoco.mj_kinematics(m, d)
        for eq in range(m.neq):
            if not d.eq_active[eq] or int(m.eq_type[eq]) != int(mujoco.mjtEq.mjEQ_WELD):
                continue
            rod, food = int(m.eq_obj1id[eq]), int(m.eq_obj2id[eq])
            rod_name = (m.body(rod).name or "").removeprefix("prop_")
            food_name = (m.body(food).name or "").removeprefix("prop_")
            if not rod_name.startswith("skewer_") or not food_name.startswith("marshmallow_"):
                continue
            if rod_name not in h.attached or food_name in h.attached:
                continue
            joint = int(m.body_jntadr[food])
            if int(m.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_FREE):
                raise ValueError("mounted human payload must retain its native free joint")
            address, dof = int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint])
            rotation = d.xmat[rod].reshape(3, 3)
            relative = Rotation.from_quat(m.eq_data[eq, [7, 8, 9, 6]]).as_matrix()
            quaternion = Rotation.from_matrix(rotation @ relative).as_quat()
            d.qpos[address:address + 3] = d.xpos[rod] + rotation @ m.eq_data[eq, 3:6]
            d.qpos[address + 3:address + 7] = quaternion[[3, 0, 1, 2]]
            d.qvel[dof:dof + 6] = 0.

    def before_physics(self, now):
        h = self.human
        h.prepare(now)
        targets = h.preview(now)
        self.pose.prepare(targets, now)
        self.pose.enforce()
        mujoco.mj_forward(h.model, h.data)
        hold = {}
        h.update(hold, execution_time=now)
        self.carry_mounted_payloads()
        self.carry_clamped_food()
        h.apply_shaft_support()
        self.policy.refresh()
        if (getattr(h, "clamp_support", None) or {}).get("frame") == "chocolate":
            mujoco.mj_forward(h.model, h.data)
            self.validate_clamp_contacts()
        return hold

    def after_physics(self):
        h = self.human
        pose = self.response_pose if getattr(self, "response_active", False) else self.pose
        pose.enforce()
        mujoco.mj_kinematics(h.model, h.data)
        h._carry()
        self.carry_mounted_payloads()
        self.carry_clamped_food()
        h.apply_shaft_support()
        mujoco.mj_forward(h.model, h.data)
        self.validate_clamp_contacts()

    def reject_clamp_support(self, reason, **details):
        h = self.human
        h._emit("smores_human_clamp_support_guard_failure", reason=reason, **details)
        h._fail(float(h.data.time), "human clamp support: " + reason)

    def validate_clamp_contacts(self):
        """Read native contacts only after a full forward refresh."""
        h, m, d = self.human, self.human.model, self.human.data
        support = getattr(h, "clamp_support", None)
        if support is None or support.get("frame") != "chocolate":
            return
        evidence = clamp_native_support_evidence(m, d, support)
        if not evidence["valid"]:
            self.reject_clamp_support(
                "actual food/top/chocolate/base/board support contact missing after forward refresh",
                **evidence)

    def carry_clamped_food(self):
        """Declared human compression proxy; never attaches or freezes the rod."""
        h, m, d = self.human, self.human.model, self.human.data
        support = getattr(h, "clamp_support", None)
        if support is None:
            return
        top, food = support["top"], support["food"]
        if top not in h.attached or h.attached[top][0] != "l" or h.body.held["l"] != top:
            if support.get("frame") == "chocolate":
                self.reject_clamp_support("left hand no longer holds upper cookie")
                return
            h.clear_clamp_support("left hand no longer holds upper cookie")
            return
        mujoco.mj_kinematics(m, d)
        top_id, food_id = m.body("prop_" + top).id, m.body("prop_" + food).id
        joint = int(m.body_jntadr[food_id])
        if int(m.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_FREE):
            raise ValueError("clamped food must retain its native free joint")
        rotation = d.xmat[top_id].reshape(3, 3)
        relative_position, relative_rotation = support["relative_position"], support["relative_rotation"]
        origin = d.xpos[top_id]
        top_target = None
        if support.get("frame") == "chocolate":
            reference_id = m.body("prop_" + support["reference"]).id
            origin = d.xpos[reference_id]
            rotation = d.xmat[reference_id].reshape(3, 3)
            top_rotation = d.xmat[top_id].reshape(3, 3)
            top_position = d.xpos[top_id]
            if support.get("top_compliance"):
                grip, closure = float(h.body.gripper["l"]), float(h.body.closure["l"])
                if not np.all(np.isfinite([grip, closure])) or grip >= .5 or not 0. <= closure <= 1.:
                    self.reject_clamp_support("compliant top requires close intent and normalized measured closure",
                                              gripper=grip, closure=closure)
                    return
                wrist_position, wrist_rotation = h._hand_pose("l")
                grasp_position = support["original_grasp_position"]
                grasp_rotation = support["original_grasp_rotation"]
                top_position = wrist_position + wrist_rotation @ grasp_position
                top_rotation = wrist_rotation @ grasp_rotation
                if not np.all(np.isfinite(top_position)) or not np.all(np.isfinite(top_rotation)):
                    self.reject_clamp_support("nonfinite wrist-predicted top pose")
                    return
                top_target = (origin + rotation @ support["top_relative_position"],
                              rotation @ support["top_relative_rotation"])
            displacement = float(np.linalg.norm(origin - support["reference_position"]))
            top_displacement = float(np.linalg.norm(
                rotation.T @ (top_position - origin) - support["top_relative_position"]))
            angle = float(np.degrees(Rotation.from_matrix(
                support["reference_rotation"].T @ rotation).magnitude()))
            top_angle = float(np.degrees(Rotation.from_matrix(
                support["top_relative_rotation"].T @ rotation.T @ top_rotation).magnitude()))
            weld = m.equality("prop_" + support["skewer"] + "_marshmallow_weld").id
            if (food in h.attached or support["reference"] in h.attached or d.eq_active[weld]
                    or not np.all(np.isfinite([displacement, top_displacement, angle, top_angle]))
                    or max(displacement, top_displacement) > support["max_displacement_m"]
                    or max(angle, top_angle) > support["max_rotation_deg"]):
                self.reject_clamp_support(
                    "ownership, inactive rod weld or bounded reference/top pose violated",
                    reference_displacement_m=displacement, top_relative_displacement_m=top_displacement,
                    reference_rotation_deg=angle, top_relative_rotation_deg=top_angle,
                    mount_active=bool(d.eq_active[weld]))
                return
            relative_position = support["support_relative_position"]
            relative_rotation = support["support_relative_rotation"]
            if support.get("top_compliance"):
                support["maximum_wrist_deviation_m"] = max(support.get("maximum_wrist_deviation_m", 0.), top_displacement)
                support["maximum_wrist_deviation_deg"] = max(support.get("maximum_wrist_deviation_deg", 0.), top_angle)
                geom = m.geom("prop_" + top + "_geom").id
                if "top_local_corners" not in support:
                    corners = np.array([[x, y, z] for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)])
                    corners *= m.geom_size[geom, :3]
                    geom_rotation = Rotation.from_quat(m.geom_quat[geom, [1, 2, 3, 0]]).as_matrix()
                    support["top_local_corners"] = m.geom_pos[geom] + corners @ geom_rotation.T
                corners = support["top_local_corners"]
                predicted_corners = top_position + corners @ top_rotation.T
                supported_corners = top_target[0] + corners @ top_target[1].T
                corner_deviation = float(np.max(np.linalg.norm(predicted_corners - supported_corners, axis=1)))
                support["maximum_top_corner_deviation_m"] = max(
                    support.get("maximum_top_corner_deviation_m", 0.), corner_deviation)
            if not support.get("application_logged"):
                h._emit("smores_human_clamp_support_apply", frame="chocolate",
                        reference_displacement_m=displacement, top_relative_displacement_m=top_displacement,
                        reference_rotation_deg=angle, top_relative_rotation_deg=top_angle,
                        food_correction_m=float(np.linalg.norm(origin + rotation @ relative_position - d.xpos[food_id])))
                support["application_logged"] = True
        writes = [(food_id, origin + rotation @ relative_position, rotation @ relative_rotation)]
        if top_target is not None:
            writes.append((top_id, *top_target))
        for body_id, _, _ in writes:
            if int(m.jnt_type[int(m.body_jntadr[body_id])]) != int(mujoco.mjtJoint.mjJNT_FREE):
                self.reject_clamp_support("assisted objects must retain native free joints")
                return
        for body_id, position, orientation in writes:
            joint = int(m.body_jntadr[body_id])
            address, dof = int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint])
            quaternion = Rotation.from_matrix(orientation).as_quat()
            d.qpos[address:address + 3] = position
            d.qpos[address + 3:address + 7] = quaternion[[3, 0, 1, 2]]
            d.qvel[dof:dof + 6] = 0.
        if top_target is not None:
            mujoco.mj_kinematics(m, d)
            pinch_gap = float(np.linalg.norm(h.measured_pinch("l") - h.grab_points[top]()))
            support["maximum_pinch_grasp_gap_m"] = max(support.get("maximum_pinch_grasp_gap_m", 0.), pinch_gap)
            if not support.get("top_application_logged"):
                h._emit("smores_human_compliant_clamp_apply", top=top,
                        wrist_predicted_position=top_position.tolist(), supported_position=top_target[0].tolist(),
                        wrist_deviation_m=top_displacement, wrist_deviation_deg=top_angle,
                        maximum_top_corner_deviation_m=corner_deviation,
                        actual_pinch_grasp_gap_m=pinch_gap, closure=closure, gripper=grip)
                support["top_application_logged"] = True
