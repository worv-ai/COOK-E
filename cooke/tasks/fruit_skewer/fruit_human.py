from __future__ import annotations

import math
import os
from copy import deepcopy
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from cooke.human import human_skills as sk

from cooke.tasks.fruit_skewer import motion_settings
from cooke.tasks.fruit_skewer.motion_settings import (
    APPROACH_ROUTE_SEARCH, ASSIST_AXIAL, ASSIST_FOOT_SPACING, ASSIST_TIP_GUIDE, ASSIST_TIP_ORIENTATION,
    CARRY_DT, CARRY_SNAP_M, FIXES, GEOMETRIC_STANCE, HELD_MASS_SCALE, HELD_PUTDOWN,
    POSE_RELAXED_CLOSURE, PREFIX, RELAX_OVER_M, RELEASE_RAMP_TICKS, SKEWER_ORIENTATION,
    SKEWER_SLOWDOWN, SYNC_POSE, TRAJECTORY_GUARD, TURN_ROUTE_SEARCH, WITHDRAW_HELD,
)
from cooke.tasks.fruit_skewer import grasp_search
from cooke.tasks.fruit_skewer.grasp_search import (
    assisted_pose_scope, carry_grasps_through_turn, guarded_fruit_phase, hybrid_transit, pace_scope,
    pre_audit_stance_rule, precise_thread_recovery, walk_phases,
)
from cooke.tasks.fruit_skewer import scene_queries
from cooke.tasks.fruit_skewer.scene_queries import other
from cooke.tasks.fruit_skewer.pick_plans import withdraw_steps
from cooke.tasks.fruit_skewer.transfer_plans import board_spot, lower_and_release


class FruitHuman(sk.HumanMotionController):
    """The shared human with Fruit's carry details (module docstring). Its approved exceptions are in FruitAdapter."""

    def update(self, *args, **kwargs):
        with grasp_search._Pose(self), assisted_pose_scope(self), pace_scope():
            return super().update(*args, **kwargs)

    def _move(self, by_hand, objects):
        with precise_thread_recovery(self):
            return self._move_fruit(by_hand, objects)

    def _move_fruit(self, by_hand, objects):
        old = self.body.ik.max_step
        old_transit = getattr(self, "hybrid_free_transit", False)
        self.hybrid_free_transit = hybrid_transit(self, by_hand)
        screen = (TRAJECTORY_GUARD and not getattr(self, "fruit_previewing", False)
                  and any(set(axes) & {"x", "y", "z"} for axes in by_hand.values())
                  and guarded_fruit_phase(self))
        saved = self.body.save() if screen else None
        base = self.body.T.copy() if screen else None
        try:
            if getattr(self, "smooth_grasp_motion", False) and not motion_settings.LIVE_PACE:
                faster = getattr(self, "natural_motion_pace", False) and not getattr(self, "precision_reach", False)
                speed = (1.0 if self.slow_approach else 1.4) if faster else (0.8 if self.slow_approach else 1.2)
                if self.hybrid_free_transit:
                    speed = 1.8
                self.body.ik.max_step = min(old, speed * sk.sh.IK_DT)
            move = self._move_skewer(by_hand, objects)
            if not screen:
                return move
            frames, events, result = move
            if frames is not None:
                from cooke.tasks.fruit_skewer.grasp_clearance import PinchClearance

                scene = self.fruit_scene
                held = scene_queries.held_skewer(scene, self)
                query = PinchClearance(scene, self, other(held[1]))
                allowed = [held[0]] if self.phase_name in (
                    "align both hands at the tip", "withdraw the tip before retrying") else []
                check = query.trajectory_gap(frames, self.body.names, [held[0], *scene.on(held[0])], held[1],
                                              allow_hand_contact=allowed)
                self.fruit_motion_diagnostics.append(dict(phase=self.phase_name, **check))
                if check["gap_mm"] < 1.:
                    self.body.restore(saved)
                    self.body.T = base
                    self.body.ik.set_base(base)
                    self.natural.pending = None
                    if (APPROACH_ROUTE_SEARCH and self.phase_name.endswith(
                            (": raise toward it", ": directly above", ": align above"))):
                        recovery = self._clear_skewer_for_approach(by_hand, objects, held)
                        if recovery is not None:
                            return recovery
                    if TURN_ROUTE_SEARCH and self.phase_name == "turn the skewer toward the fruit":
                        recovery = self._clear_fruit_for_skewer_turn(by_hand, objects, held)
                        if recovery is not None:
                            return recovery
                    return None, None, f"predicted transfer clearance {check['gap_mm']:.2f} mm at {check['geometry']}"
            return frames, events, result
        finally:
            self.body.ik.max_step = old
            self.hybrid_free_transit = old_transit

    def _clear_skewer_for_approach(self, by_hand, objects, held):
        """Preview a small holding-hand drop before a blocked empty-hand reach."""
        from cooke.tasks.fruit_skewer.grasp_clearance import PinchClearance

        if getattr(self, "fruit_approach_restore", None) is not None:
            return None
        scene = self.fruit_scene
        saved, base = self.body.save(), self.body.T.copy()
        grasps = dict(self.natural.bowl_grasps)
        previous_preview = getattr(self, "fruit_previewing", False)
        here = self.frame.world_point(self.body.pinch(held[1]))
        pending = self.natural.pending
        phase = self.phase_name
        query = PinchClearance(scene, self, other(held[1]))
        runtime = {name: (hasattr(self.natural, name), getattr(self.natural, name, None))
                   for name in ("refused", "loose")}

        def restore():
            self.body.T = base.copy()
            self.body.ik.set_base(base)
            self.body.restore(deepcopy(saved))
            self.natural.bowl_grasps = dict(grasps)
            self.natural.pending = pending
            for name, (existed, value) in runtime.items():
                if existed:
                    setattr(self.natural, name, value)
                else:
                    vars(self.natural).pop(name, None)

        accepted = False
        try:
            self.fruit_previewing = True
            for drop in (.03, .06):
                restore()
                target = dict(zip(("x", "y", "z"), self.frame.point(here - [0., 0., drop])))
                first, events1, error = self._move({held[1]: target}, objects)
                pending1 = self.natural.pending
                if first is None or events1:
                    continue
                second, events2, error = self._move(by_hand, objects)
                pending2 = self.natural.pending
                if second is None or events2:
                    continue
                if any(p is None or np.ptp(p[0], axis=0).max() > 1e-4 for p in (pending1, pending2)):
                    continue
                if np.max(np.abs(pending1[0][-1] - pending2[0][0])) > 1e-4:
                    continue
                frames = [*first, *second]
                check = query.trajectory_gap(frames, self.body.names, [held[0], *scene.on(held[0])], held[1],
                                             check_carried_environment=True)
                self.fruit_motion_diagnostics.append(dict(phase=phase, holding_drop_m=drop, **check))
                if check["gap_mm"] < 1.:
                    continue
                self.natural.pending = (np.concatenate([pending1[0], pending2[0]]), None)
                self.fruit_approach_restore = here.copy()
                accepted = True
                return frames, [], error
            return None
        finally:
            if not accepted:
                restore()
            self.phase_name = phase
            self.fruit_previewing = previous_preview

    def _clear_fruit_for_skewer_turn(self, by_hand, objects, held):
        """Preview a bounded fruit-hand clearance move, then the refused turn."""
        from cooke.tasks.fruit_skewer.grasp_clearance import PinchClearance

        scene, side = self.fruit_scene, other(held[1])
        saved, base = self.body.save(), self.body.T.copy()
        grasps, pending = dict(self.natural.bowl_grasps), self.natural.pending
        phase, previous_preview = self.phase_name, getattr(self, "fruit_previewing", False)
        holding_rotation = grasp_search.actual_wrist(self, held[1]).copy()
        here = self.frame.world_point(self.body.pinch(side))
        forward = self.frame.world_rotation(base[:3, :3])[:, 0].copy()
        forward[2] = 0.
        forward /= max(np.linalg.norm(forward), 1e-9)
        query = PinchClearance(scene, self, side)
        runtime = {name: (hasattr(self.natural, name), getattr(self.natural, name, None))
                   for name in ("refused", "loose")}

        def restore():
            self.body.T = base.copy()
            self.body.ik.set_base(base)
            self.body.restore(deepcopy(saved))
            self.natural.bowl_grasps = dict(grasps)
            self.natural.pending = pending
            for name, (existed, value) in runtime.items():
                if existed:
                    setattr(self.natural, name, value)
                else:
                    vars(self.natural).pop(name, None)

        accepted = False
        try:
            self.fruit_previewing = True
            for rise, retreat in ((.03, 0.), (.06, 0.), (.03, .04)):
                restore()
                grasp_search.set_grasp(self, held[1], holding_rotation, grasps[held[1]][1])
                target = here + [0., 0., rise] - retreat * forward
                command = dict(zip(("x", "y", "z"), self.frame.point(target)))
                self.phase_name = "clear the fruit hand before turning the skewer"
                first, events1, error = self._move({side: command}, objects)
                pending1 = self.natural.pending
                if first is None or events1:
                    continue
                if np.linalg.norm(self.frame.world_point(self.body.pinch(side)) - target) >= .004:
                    continue
                self.natural.bowl_grasps[held[1]] = grasps[held[1]]
                self.phase_name = phase
                second, events2, error = self._move(by_hand, objects)
                pending2 = self.natural.pending
                if second is None or events2:
                    continue
                if any(p is None or np.ptp(p[0], axis=0).max() > 1e-4 for p in (pending1, pending2)):
                    continue
                if np.max(np.abs(pending1[0][-1] - pending2[0][0])) > 1e-4:
                    continue
                frames = [*first, *second]
                check = query.trajectory_gap(frames, self.body.names, [held[0], *scene.on(held[0])], held[1],
                                             check_carried_environment=True)
                self.fruit_motion_diagnostics.append(dict(phase=phase, extra_fruit_rise_m=rise,
                                                          fruit_retreat_m=retreat, **check))
                if check["gap_mm"] < 1.:
                    continue
                self.natural.pending = (np.concatenate([pending1[0], pending2[0]]), None)
                accepted = True
                return frames, [], error
            return None
        finally:
            if not accepted:
                restore()
            self.phase_name = phase
            self.fruit_previewing = previous_preview

    def __init__(self, model, data, items, container, *, rule, specs=None, slowdown: float = 1.0, controller=None):
        self.live_pace = motion_settings.LIVE_PACE
        if not motion_settings.LIVE_PACE:
            self.motion_rate = 1.0
            self.legacy_reach_timing = True
        self.assist_foot_spacing = ASSIST_FOOT_SPACING
        self.foot_swing_outward_m = (float(np.clip(float(os.environ.get(
            "FRUIT_PERSON_FOOT_SWING_OUTWARD_M", ".02")), .02, .06))
            if os.environ.get("FRUIT_PERSON_FOOT_CLEARANCE", "0") == "1" else 0.)
        self.compact_bowl_fingers = os.environ.get("FRUIT_PERSON_COMPACT_FINGERS", "0") == "1"
        self._mass: dict[int, tuple] = {}
        self._ramp: dict[int, tuple] = {}
        self.robot_touched = None
        super().__init__(model, data, items, container, engine=None, specs=specs, slowdown=slowdown,
                         controller=controller)  # fmt: skip
        self.rule = rule
        plugs = {p.plug for p in rule.pieces}
        self.item_geoms = {n: np.array([g for g in geoms if int(g) not in plugs], dtype=int)
                           for n, geoms in self.item_geoms.items()}  # fmt: skip
        self._hand_vel = np.zeros(6)

    def _start(self, now: float) -> None:
        super()._start(now)
        self._uniform_speed_cap()
        self._wrist_rate_cap()
        if not GEOMETRIC_STANCE:
            pre_audit_stance_rule(self.natural)
        stance_frames = self.natural.stance_frames

        def careful_step(target, side, max_step=sk.SKILL_MAX_STEP, **kwargs):
            """A stance step is as careful as an arm move while he holds a skewer (a full-speed side step shook a
            grape off the stick). A skill's own stance (``forced_stance``, H: x, y, yaw; he turns his
            hips toward a far bowl, steps only if he still needs to, and turns back) replaces the planner's."""
            from cooke.human import natural_human as nh

            forced, self.forced_stance = getattr(self, "forced_stance", None), None
            planner = nh.plan_stance
            if forced is not None:
                nh.plan_stance = lambda *a, **k: np.asarray(forced, float).copy()
            saved = self.slowdown
            if any(lbl.startswith("skewer_") for lbl in self.attached) and not motion_settings.LIVE_PACE:
                self.slowdown = saved * SKEWER_SLOWDOWN
            try:
                start_yaw = float(self.natural.stance()[2])
                frames = stance_frames(target, side, max_step, **kwargs)
                if motion_settings.NATURAL_SELF_CLEARANCE:
                    carry_grasps_through_turn(self.natural, start_yaw)
                return frames
            finally:
                self.slowdown = saved
                nh.plan_stance = planner

        self.natural.stance_frames = careful_step

    def _wrist_rate_cap(self) -> None:
        """While ``wrist_rate_dps`` is set (the serve's turns), the wrist rotation the solver aims at moves toward the
        grasp's new rotation at most that fast, frame by frame, from where the hand points now. A grasp rotation is
        otherwise set at once: the solver flicked the wrist there and the loaded stick whipped (pitch 7 -> 23 deg in
        0.3 s), sliding the first piece 2-3 cm down the stick into his fingers, which pushed it off."""
        base = self.body.grasp_frame
        self._wrist_last: dict = {}

        def grasp_frame(side, point):
            R, offset = base(side, point)
            rate = getattr(self, "wrist_rate_dps", None)
            if rate is None:
                self._wrist_last.pop(side, None)
                return R, offset
            last = self._wrist_last.get(side)
            if last is None:
                last = self.body.hand_rotation(side)
            rel = Rotation.from_matrix(R @ last.T).as_rotvec()
            angle, step = float(np.linalg.norm(rel)), math.radians(float(rate)) * sk.sh.IK_DT
            if motion_settings.LIVE_PACE:
                step = 2.5 * self.frame_interval("moving")
            if angle > step:
                R = Rotation.from_rotvec(rel * (step / angle)).as_matrix() @ last
            self._wrist_last[side] = R
            return R, offset

        self.body.grasp_frame = grasp_frame

    def _uniform_speed_cap(self) -> None:
        """While both hands work (one holds the skewer still, the other reaches), the solver's joint speed cap scales
        the whole waist+arms update instead of clipping each joint: clipped joint by joint, the waist's lean and the
        holding arm's compensation were cut differently and the held skewer swung 2-8 cm per frame (it flung pieces off);
        scaled together, the update keeps its direction and the held hand stays put. A one-hand solve while he
        holds a skewer is scaled the same way (with the free arm hanging at his side, the serve's turns are
        one-hand solves; clipped joint by joint they shook the apple off the tip, where the two-hand solves of a free
        hand kept in the air had not; tried, not kept). One-hand solves are unchanged (the sandwich behaviour)."""
        from cooke.human.human_retarget import ARM, WAIST

        ik = self.body.ik
        original = ik.step
        qa = np.array([ik._qadr(n) for n in [*WAIST, *(f"{s}_{j}" for s in "lr" for j in ARM)]])

        span = float(max(np.ptp(ik.m.jnt_range[ik.m.joint(n).id]) for n in [*WAIST, *(f"{s}_{j}" for s in "lr"
                                                                                    for j in ARM)]))  # fmt: skip

        def step(side, target_world, R_target_world, offset, closure, also=None, **kw):
            if also is None:
                return original(side, target_world, R_target_world, offset, closure, also=also, **kw)
            q0, cap = ik.d.qpos[qa].copy(), ik.max_step
            ik.max_step = np.inf
            try:
                original(side, target_world, R_target_world, offset, closure, also=also, **kw)
            finally:
                ik.max_step = cap
            dq = ik.d.qpos[qa] - q0
            biggest = float(np.abs(dq).max())
            if motion_settings.LIVE_PACE:
                ik.step_limited = biggest > cap + 1e-9
                ik.settle_limit = int(np.ceil(span / cap)) if cap > 0 else 0
            if biggest > cap:
                ik.d.qpos[qa] = q0 + dq * (cap / biggest)
                mujoco.mj_kinematics(ik.m, ik.d)

        ik.step = step

    def _move_skewer(self, by_hand: dict, objects: dict):
        """HumanMotionController._move, played SKEWER_SLOWDOWN slower while he holds a skewer (a person moves carefully with a
        loaded skewer in hand; at normal speed the drives' lag swung the held stick at 0.75 m/s, and the soft contact
        let it slice through a piece's ring wall)."""
        if not any(lbl.startswith("skewer_") for lbl in self.attached):
            return super()._move(by_hand, objects)
        from cooke.human import human_retarget as hr

        saved, natural_move = self.slowdown, self.natural.move

        def firm(by, objs):
            old = hr.IK_ORIENTATION
            hr.IK_ORIENTATION = max(old, SKEWER_ORIENTATION)
            try:
                return natural_move(by, objs)
            finally:
                hr.IK_ORIENTATION = old

        if not motion_settings.LIVE_PACE:
            self.slowdown = saved * SKEWER_SLOWDOWN
        self.natural.move = firm
        try:
            return super()._move(by_hand, objects)
        finally:
            self.slowdown = saved
            del self.natural.move

    def block(self, reason: str, now: float | None = None) -> None:
        """FIXES: a failed skill ends as a person's would: the hand lets go of the piece it holds (where it is;
        the skewer stays in his other hand) and the skill ends failed. human_skills (integrate) instead freezes the
        body holding everything ("blocked_holding") until a recovery the fruit person does not have: the next skill could
        not start (a check run crashed 8 of 50 episodes on it) and a person-alone episode stood still."""
        self.reach_failure = None
        if motion_settings.HOLD_ON_FAILURE:
            super().block(reason, now)
            self._finish(float(self.data.time) if now is None else float(now))
            return
        if not FIXES:
            return super().block(reason, now)
        now = float(self.data.time) if now is None else float(now)
        retry = getattr(self, "retry_skill", None)
        if self.failed is None and retry is not None and retry(reason, now):
            return
        if self._put_down_held(reason, now):
            return
        first = self.failed is None
        self.failed = self.failed or reason
        self.queue = []
        self.frames, self.events = [], []
        if self.t0 is not None and first:
            self._result(now - self.t0, "skill failed", reason)
        pieces = [n for n in self.attached if not n.startswith("skewer_")]
        if self.body is not None:
            for s_ in "lr":
                if not any(v[0] == s_ for v in self.attached.values()):
                    self.body.held[s_] = None
        if first and pieces:
            side = self.attached[pieces[0]][0]
            self._sync_for_recovery()
            frames, events, _ = self._move({side: {"gripper": 1.0}}, self.objects_h())
            if frames:
                self._play(now, frames, events, "gripping")
                return
        self._finish(now)

    def withdraw_targets(self, sides=("l", "r"), *, measured=False) -> dict:
        """scripted_human's; its measured form is the after-return clearance check, which the fruit
        person runs only with FRUIT_PERSON_WITHDRAW_HELD=1 (before: a return ends when its frames end)."""
        if measured and not WITHDRAW_HELD:
            return {}
        return super().withdraw_targets(sides, measured=measured)

    def sync_pose(self) -> None:
        """the human_skills.sync_pose: replanning starts from the measured joints, stance and hand
        positions (after a refused or interrupted move the solver still sits at the planned target). Used on failure
        paths only (FRUIT_PERSON_SYNC_POSE=1), so the validated motions of skills that succeed are unchanged."""
        self.hold_base = self.data.qpos[self.base_adr].copy()
        self.hold_legs = self.data.qpos[self.leg_adr].copy()
        self.target = np.array([self.data.qpos[self.model.joint(n).qposadr[0]] for n in self.body.names])
        self.body.ik.d.qpos[self.body.qadr] = self.target
        leg_adr = [self.body.ik._qadr(n) for n in self.leg_names]
        self.body.ik.d.qpos[leg_adr] = self.hold_legs
        base = self.model.body("base").id
        point = self.frame.point(self.data.xpos[base])
        rot = self.frame.rotation(self.data.xmat[base].reshape(3, 3))
        self.natural.set_stance([point[0], point[1], math.atan2(rot[1, 0], rot[0, 0]), point[2]])
        mujoco.mj_kinematics(self.body.ik.m, self.body.ik.d)
        for side in "lr":
            if self.body.engaged[side] is not None or self.body.held[side] is not None:
                self.body.engaged[side] = self.frame.point(self.measured_pinch(side))

    def _sync_for_recovery(self) -> None:
        """sync_pose when FRUIT_PERSON_SYNC_POSE=1; a failure to sync leaves the planned state as before."""
        if SYNC_POSE and self.body is not None and self.natural is not None:
            try:
                self.sync_pose()
            except (AttributeError, ValueError, RuntimeError, KeyError) as exc:
                self.fruit_motion_diagnostics = [*getattr(self, "fruit_motion_diagnostics", []),
                                                 dict(kind="sync_pose_failed", error=str(exc))]  # fmt: skip

    def _put_down_held(self, reason: str, now: float) -> bool:
        """Opt-in (FRUIT_PERSON_HELD_PUTDOWN=1, after the held put-down in human_skills._fail): a
        skill that fails while his hand holds a piece lowers it onto a free spot of his board and lets go there
        (lower_and_release, the TakeOffTop put-down), then withdraws the hand and ends failed, instead of opening the
        hand where it is: an opened pinch over the table dropped seed 8's kiwi out of his use. Once per failure: if the
        put-down fails too, the FIXES let-go below runs as before. True: the put-down is queued."""
        if not HELD_PUTDOWN or self.failed is not None or getattr(self, "putting_down", False):
            return False
        pieces = [n for n in self.attached if not n.startswith("skewer_")]
        scene = getattr(self, "fruit_scene", None)
        if not pieces or scene is None or self.body is None:
            return False
        piece = pieces[0]
        side = self.attached[piece][0]
        held = scene_queries.held_skewer(scene, self)
        spot: dict = {}

        def end(hh):
            hh.putting_down = False
            hh.failed = f"{reason} (the {scene.pieces.get(piece, 'piece')} was put down on your board)"

        self.putting_down = True
        self.frames, self.events = [], []
        self._sync_for_recovery()
        self.queue = [*lower_and_release(scene, piece, side,
                                         lambda hh: spot.setdefault("p", board_spot(scene, held[0] if held else None)),
                                         0.006, lambda hh: [piece], "the skill failed: onto your board"),
                      *withdraw_steps(scene, side),
                      dict(kind="call", fn=end, name="put down")]  # fmt: skip
        if self.t0 is not None:
            self._result(now - self.t0, "put the held piece down", reason)
        self.state, self.next_ask = "idle", now
        return True

    def _disable_contacts(self, side, label):
        """The body's contact switch: the shared human leaves this to ContactPolicy alone, Fruit also marks the geoms."""
        sk.sh.ScriptedPickPlaceHuman._disable_contacts(self, side, label)

    def _enable_contacts(self, side, label):
        sk.sh.ScriptedPickPlaceHuman._enable_contacts(self, side, label)

    def _decide(self, now: float) -> None:
        """The shared _decide. FIXES: a failed skill whose let-go has played ends."""
        if FIXES and self.failed is not None:
            self._finish(now)
            return
        super()._decide(now)

    def relax_frames(self, side: str) -> list:
        """Frames that take an empty, engaged hand (resting on the worktop, rest_steps) back off the worktop
        and let that arm hang relaxed beside his thigh (human_retarget.REST, fingers open; body.engaged None after),
        the trunk and the other hand (the skewer) kept where they are: the stand-in's end-of-script relax
        (ScriptedPickPlaceHuman._retract_frames) for one arm. Back over the worktop past its edge, then down beside
        the hip (relaxed in joint space from over the table, a hand swept through what lies there), then the arm's
        joints to rest by minimum jerk. [] if the hand holds something or already hangs. Later moves of the other
        hand keep it hanging (the solver relaxes a free arm to REST)."""
        from cooke.human.human_planner import EDGE_CLEARANCE, _off_table, hand_path, reach_duration
        from cooke.human.human_retarget import ARM

        body, nat = self.body, self.natural
        if body is None or body.held[side] is not None or body.engaged[side] is None:
            return []
        before = body.save(), None if nat is None else (nat.bowl_grasps.get(side), nat.kind[side], nat.item[side],
                                                        nat.upright[side])  # fmt: skip
        if nat is not None:
            nat.bowl_grasps.pop(side, None)
            nat.kind[side], nat.item[side], nat.upright[side] = "top", None, False
        ik = body.ik
        arm = np.array([ik._qadr(f"{side}_{j}") for j in ARM])
        saved, closure = ik.d.qpos.copy(), float(body.closure[side])
        ik.d.qpos[arm] = ik.rest[arm]
        relaxed = POSE_RELAXED_CLOSURE if motion_settings.POSE else 0.0
        ik.set_fingers(side, relaxed)
        body.closure[side] = relaxed
        mujoco.mj_kinematics(ik.m, ik.d)
        rest_q, rest_pinch = body.joints(), body.pinch(side)
        body.closure[side] = closure
        ik.d.qpos[:] = saved
        mujoco.mj_kinematics(ik.m, ik.d)
        top, edge = body.table
        hang = _off_table(rest_pinch, body.table)
        here = body.pinch(side)
        legs = [(here, hang)]
        if here[1] < edge + EDGE_CLEARANCE or here[2] > top + RELAX_OVER_M:
            back = np.array([hang[0], max(hang[1], edge + EDGE_CLEARANCE), top + RELAX_OVER_M])
            legs = [(here, back), (back, hang)]
        frames = []
        saved_withdraw = getattr(nat, "withdraw_side", None)
        if nat is not None:
            nat.withdraw_side = side
        try:
            pace = 0.5 if motion_settings.LIVE_PACE else 1.0
            n_all = [max(2, int(math.ceil(pace * reach_duration(float(np.linalg.norm(b - a))) * self.slowdown
                                          / sk.sh.IK_DT)))
                     for a, b in legs]  # fmt: skip
            total, k = sum(n_all), 0
            for (a, b), n in zip(legs, n_all):
                for point in hand_path(a, b, n + 1, body.table)[1:]:
                    k += 1
                    body.closure[side] = relaxed + (closure - relaxed) * (1.0 - k / total)
                    body.solve({side: point})
                    frames.append(body.joints())
        finally:
            if nat is not None:
                nat.withdraw_side = saved_withdraw
        body.engaged[side] = None
        body.closure[side] = relaxed
        q0 = body.joints()
        idx = [k for k, name in enumerate(body.names)
               if (name[:2] == f"{side}_" and name[2:] in ARM) or name.startswith(f"{side}h_")]  # fmt: skip
        q1 = q0.copy()
        q1[idx] = rest_q[idx]
        n = max(2, int(math.ceil((0.5 if motion_settings.LIVE_PACE else 1.0) * reach_duration(0.2) * self.slowdown
                                 / sk.sh.IK_DT)))
        for k in range(1, n + 1):
            u = k / n
            u = 10 * u**3 - 15 * u**4 + 6 * u**5
            frames.append(q0 + (q1 - q0) * u)
        ik.d.qpos[body.qadr] = q1
        mujoco.mj_kinematics(ik.m, ik.d)
        if nat is not None:
            try:
                nat._set_pending([nat.stance()] * len(frames), None, frames)
            except ValueError:
                body.restore(before[0])
                if before[1] is not None:
                    grasp, nat.kind[side], nat.item[side], nat.upright[side] = before[1]
                    if grasp is not None:
                        nat.bowl_grasps[side] = grasp
                return []
        return frames

    def _finish(self, now: float) -> None:
        """The end of a skill; POSE: an empty hand's fingers stay loosely curled (not flat and spread).
        FRUIT_PERSON_WITHDRAW_HELD (per hand): while one hand still holds (the skewer), the empty
        hand's wrist targets and bowl grasp are reset and, if it is still engaged on the worktop, it relaxes beside him
        (:meth:`relax_frames`, the fruit person's one-arm retract); the held hand keeps its grasp and pose."""
        if WITHDRAW_HELD and self.attached and self.body is not None:
            self.queue = []
            for s_ in "lr":
                if self.body.held[s_] is None:
                    self.extra_rot[s_] = self.wrist_rotation[s_] = None
            frames = []
            if self.retract:
                for s_ in "lr":
                    if self.body.held[s_] is None and self.body.engaged[s_] is not None:
                        try:
                            self.sync_pose()
                        except (AttributeError, ValueError, RuntimeError, KeyError):
                            pass
                        frames = self.relax_frames(s_)
                        break
            for s_ in "lr":
                if self.body.held[s_] is None and self.body.engaged[s_] is None and self.natural is not None:
                    if self.natural.bowl_grasps.pop(s_, None) is not None:
                        self.natural.kind[s_], self.natural.item[s_], self.natural.upright[s_] = "top", None, False
            if frames:
                self._play(now, frames, [], "returning")
            else:
                self.state = "done"
        else:
            self.queue = []
            self.extra_rot = {"l": None, "r": None}
            self.wrist_rotation = {"l": None, "r": None}
            if not self.attached and self.natural is not None and self.natural.bowl_grasps:
                for s_ in list(self.natural.bowl_grasps):
                    del self.natural.bowl_grasps[s_]
                    self.natural.kind[s_], self.natural.item[s_] = "top", None
                    self.natural.upright[s_] = False
                    self.body.closure[s_] = 0.0
                self.precise_motion = True
            if self.retract and not self.attached and any(e is not None for e in self.body.engaged.values()):
                self._play(now, self._retract_frames(), [], "returning")
            else:
                self.state = "done"
        if motion_settings.POSE and self.body is not None:
            for s_ in "lr":
                if self.body.held[s_] is None and s_ not in getattr(self.natural, "bowl_grasps", {}):
                    self.body.closure[s_] = max(float(self.body.closure[s_]), POSE_RELAXED_CLOSURE)

    def begin(self, phases: list[dict], now: float) -> None:
        """The shared begin, keeping the grasp of a hand that still holds something (the skewer between skills):
        the shared begin clears every grasp, and the solver would then turn the held skewer to a new frame."""
        self.natural_motion_pace = False
        self.precision_reach = False
        keep, carried, posture = {}, {}, {}
        if self.natural is not None:
            keep = {s: g for s, g in self.natural.bowl_grasps.items()
                    if self.body.held[s] is not None
                    or (motion_settings.NATURAL_SELF_CLEARANCE and self.body.engaged[s] is not None)}
            carried = {s: g for s, g in self.natural.carried_grasps.items() if self.body.held[s] is not None}
            posture = {s: (self.natural.kind[s], self.natural.item[s], self.natural.upright[s]) for s in keep}
        self.wrist_rate_dps = None
        if motion_settings.WALK:
            phases = walk_phases(phases)
        super().begin(phases, now)
        self.natural.bowl_grasps.update(keep)
        self.natural.carried_grasps.update(carried)
        for s_, (kind, item, upright) in posture.items():
            self.natural.kind[s_], self.natural.item[s_], self.natural.upright[s_] = kind, item, upright

    def _attach(self, side: str, label: str) -> None:
        super()._attach(side, label)
        for b in sk.sh._subtree(self.model, self.body_id[label]).tolist():
            if b not in self._mass:
                self._mass[b] = (float(self.model.body_mass[b]), self.model.body_inertia[b].copy())
                self.model.body_mass[b] *= HELD_MASS_SCALE
                self.model.body_inertia[b] *= HELD_MASS_SCALE
                self.data.xfrc_applied[b, :] = 0.0
                self.data.xfrc_applied[b, 2] = float(self.model.body_mass[b]) * -float(self.model.opt.gravity[2])

    def _detach(self, label: str) -> None:
        super()._detach(label)
        if label not in self.attached:
            for b in sk.sh._subtree(self.model, self.body_id[label]).tolist():
                if b in self._mass:
                    if label.startswith("skewer_"):
                        self._ramp[b] = (*self._mass.pop(b), 0)
                    else:
                        self.model.body_mass[b], self.model.body_inertia[b] = self._mass.pop(b)
                    self.data.xfrc_applied[b, :] = 0.0

    def _ease_masses(self) -> None:
        for b, (m0, i0, k) in list(self._ramp.items()):
            k += 1
            if k >= RELEASE_RAMP_TICKS or b in self._mass:
                del self._ramp[b]
                if b not in self._mass:
                    self.model.body_mass[b], self.model.body_inertia[b] = m0, i0
                continue
            f = HELD_MASS_SCALE ** (1.0 - k / RELEASE_RAMP_TICKS)
            self.model.body_mass[b], self.model.body_inertia[b] = m0 * f, i0 * f
            self._ramp[b] = (m0, i0, k)

    def _piece_contacts(self) -> set:
        """Carried pieces that touch another (not carried) piece now (one vectorised pass over the contacts)."""
        if not hasattr(self, "_piece_geom_owner"):
            owner = {}
            for n, geoms in self.item_geoms.items():
                if not n.startswith("skewer_"):
                    for g in np.asarray(geoms, int).tolist():
                        owner[g] = n
            self._piece_geom_owner = owner
            self._piece_geom_ids = np.array(sorted(owner), dtype=int)
        held = [n for n in self.attached if not n.startswith("skewer_")]
        n = int(self.data.ncon)
        if not held or not n:
            return set()
        g = self.data.contact.geom[:n]
        both = np.isin(g[:, 0], self._piece_geom_ids) & np.isin(g[:, 1], self._piece_geom_ids)
        out = set()
        for c in np.nonzero(both)[0]:
            a, b = self._piece_geom_owner[int(g[c, 0])], self._piece_geom_owner[int(g[c, 1])]
            if a != b:
                if a in self.attached and b not in self.attached:
                    out.add(a)
                if b in self.attached and a not in self.attached:
                    out.add(b)
        return out

    def _shared_masses(self) -> None:
        """An item the robot's jaw also touches keeps its own mass (its weight still carried): squeezed by the jaw
        while x1000 heavy, a held skewer or piece drove the jaw and his stiffened arm unstable. So does a
        carried piece while it touches another piece: x1000 heavy, a piece pushed down the stick onto the
        piece before it forced that one's ring sideways through the stick and knocked it off (the person-alone runs lost
        a piece this way in 5 of 6 losses); a hand-held grape pushes a melon with a hand's force, not a ton's."""
        touched = self.robot_touched() if self.robot_touched is not None else set()
        touched = touched | self._piece_contacts()
        for label in self.attached:
            scale = 1.0 if label in touched else HELD_MASS_SCALE
            for b in sk.sh._subtree(self.model, self.body_id[label]).tolist():
                if b in self._mass:
                    m0, i0 = self._mass[b]
                    self.model.body_mass[b], self.model.body_inertia[b] = m0 * scale, i0 * scale
                    self.data.xfrc_applied[b, 2] = m0 * scale * -float(self.model.opt.gravity[2])

    def _carry(self) -> None:
        """The stand-in's weld, with the hand's velocity on the carried item (scripted_human writes zero).

        v3: a held skewer that carries pieces is not set to the hand's pose each control tick: it is
        given the velocity that takes it there over the tick (its pose is set only when it is more than
        CARRY_SNAP_M off). Setting the pose each tick moved the stick in small jumps; the pieces on it rattled
        (spinning about the stick at 8-20 rad/s while his body leaned for the next pick) until one worked off the
        stick (v3 check, 5 of 10 core episodes lost their first piece)."""
        guide = getattr(self, "tip_guide", None)
        if (ASSIST_TIP_GUIDE or ASSIST_TIP_ORIENTATION) and guide is None:
            from cooke.tasks.fruit_skewer.person_assistance import HumanTipGuide
            guide = self.tip_guide = HumanTipGuide(lateral=ASSIST_TIP_GUIDE, orientation=ASSIST_TIP_ORIENTATION)
        if guide is not None and (ASSIST_TIP_GUIDE or ASSIST_TIP_ORIENTATION):
            guide.update(self.fruit_scene, self, CARRY_DT)
        support = getattr(self, "axial_support", None)
        if ASSIST_AXIAL and support is None:
            from cooke.tasks.fruit_skewer.person_assistance import HumanAxialSupport
            support = self.axial_support = HumanAxialSupport()
        if support is not None:
            support.clear_forces(self.data)
        self._ease_masses()
        self._shared_masses()
        for label, (side, rel_p, rel_R) in self.attached.items():
            p, R = self._hand_pose(side)
            adr, dof = self.free[label]
            pos = p + R @ rel_p
            rot = R @ rel_R
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.hand_body[side],
                                     self._hand_vel, 0)  # fmt: skip
            w, v = self._hand_vel[:3], self._hand_vel[3:]
            loaded = label in self.rule_skewer_names and self._pieces_on(label)
            cur = self.data.qpos[adr : adr + 3].copy()
            if loaded and np.linalg.norm(pos - cur) < CARRY_SNAP_M:
                R_cur = np.empty(9)
                mujoco.mju_quat2Mat(R_cur, self.data.qpos[adr + 3 : adr + 7])
                R_cur = R_cur.reshape(3, 3)
                err = Rotation.from_matrix(rot @ R_cur.T).as_rotvec()
                self.data.qvel[dof : dof + 3] = (pos - cur) / CARRY_DT
                self.data.qvel[dof + 3 : dof + 6] = R_cur.T @ (err / CARRY_DT)
                continue
            self.data.qpos[adr : adr + 3] = pos
            self.data.qpos[adr + 3 : adr + 7] = sk.sh._quat_wxyz(rot)
            self.data.qvel[dof : dof + 3] = v + np.cross(w, pos - p)
            self.data.qvel[dof + 3 : dof + 6] = rot.T @ w

        if support is not None and ASSIST_AXIAL:
            support.update(self.fruit_scene, self)

    @property
    def rule_skewer_names(self) -> set:
        if not hasattr(self, "_rule_skewers"):
            self._rule_skewers = {sw.name.removeprefix(PREFIX) for sw in self.rule.skewers}
        return self._rule_skewers

    def _pieces_on(self, label: str) -> bool:
        k = next(i for i, sw in enumerate(self.rule.skewers) if sw.name.removeprefix(PREFIX) == label)
        return any(pc.pierced_by == k for pc in self.rule.pieces)
