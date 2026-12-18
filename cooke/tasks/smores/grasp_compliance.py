"""Recovery-only flexible Human pinch, without changing the carried object.

The normal wrist and body route are tried first. A short native wrist reset
then keeps the same payload steady while rebasing its measured attachment.
The helper closes before a new carry route is admitted from actual state.
"""
from copy import deepcopy

import mujoco
import numpy as np

from cooke.human.human_skills import SkillError, to_point
from .repair import partner_conflict


def prepare_recovery_pick(skills, name, hand, contact_shift):
    """After walking, prefer the calibrated pinch; then a natural nearby pinch.

    Only the Human's selected contact point/wrist reference changes. The
    ordinary close and actual measured attachment still perform the pickup.
    """
    h = skills.human
    grab = h.grab_points[name]
    step = to_point(lambda driver: grab(), lambda driver: hand, gripper=0.)
    if h.preview_reach(step):
        return
    old_wrist = deepcopy(h.wrist_rotation[hand])
    h.wrist_rotation[hand] = None
    if h.preview_reach(step):
        h._emit("human_recovery_pick_assistance", item=name, hand=hand,
                mode="natural wrist after body reposition", object_pose_changed=False)
        return
    origin, rotation = skills.position(name), skills.rotation(name)
    point = grab().copy()
    toward = h.data.xpos[h.model.body("base").id]-grab()
    local = rotation.T@toward
    local[2] = 0.
    if name in skills.runtime.materials:
        from .material_shape import in_plane_limit
        rt = skills.runtime
        delta = np.r_[in_plane_limit(rt.model, rt.body(name), rt.materials[name]["size_xyz_m"], local[:2], .004), 0.]
    else:
        contact = rotation.T@(point-origin)
        delta = np.array([-np.sign(contact[0])*min(abs(contact[0]), .02), 0., 0.])
    delta *= min(1., .02/max(float(np.linalg.norm(delta)), 1e-9))
    candidate = lambda: point+rotation@delta
    if np.linalg.norm(delta) > .001 and h.preview_reach(
            to_point(lambda driver: candidate(), lambda driver: hand, gripper=0.)):
        contact_shift["delta"] += rotation@delta
        h._emit("human_recovery_pick_assistance", item=name, hand=hand,
                mode="nearby actual pinch after body reposition", pinch_shift_m=float(np.linalg.norm(delta)),
                object_pose_changed=False)
        return
    h.wrist_rotation[hand] = old_wrist


class HumanGraspCompliance:
    """One finite wrist-reset segment, followed by fresh carry admission."""
    lifetime_s, pinch_slide_m = 3., .03

    def __init__(self, motion):
        self.motion, self.s = motion, motion.s
        self.h, self.rt = motion.s.human, motion.s.runtime
        self.active = False
        self.saved = {}

    def phases(self):
        m, s = self.motion, self.s
        from .rod_obstruction import RodPutdownAdapter
        from .recovery_segments import checked_steps
        cfg = self.rt.package["runtime"].get("human_obstruction_recovery", {})
        adapter = RodPutdownAdapter(m, cfg)
        _, route = next(m.candidates())
        last_stance = max(i for i, action in enumerate(route) if "stance_goal" in action)
        phases = []
        for action in route[:last_stance+1]:
            if "stance_goal" in action:
                phases.append(dict(kind="stance", point=lambda h, a=action: h.force_next_stance(a["stance_goal"]),
                                   side=lambda h: m.hand, max_step=.55))
            else:
                point, rotation = action["pose"]
                phases.append(s.steps("recovery departure before flexible grasp", [
                    lambda h, p=point, r=rotation, a=action: m.command_pose(h, p, r,
                        withdraw=a.get("withdraw", False))], item=m.rod))
        return [*checked_steps(adapter, phases, original_task=m.task, original_item=m.item),
                s.call(self.prepare)]

    def prepare(self, h):
        from .recovery_segments import preview_authored_segment
        m, s = self.motion, self.s
        self.pose = tuple(value.copy() for value in m.snapshot())
        self.scene = m.measured_scene()
        self.scene.ids = [g for g in self.scene.ids if int(h.model.geom_bodyid[g]) in self.scene.own_bodies]
        self.scene.external = []
        self.hand = h.holding(m.rod)
        self.grasp = deepcopy(h.attached[m.rod])
        self.history = deepcopy(self.rt.sessions.state[m.item])
        extras = ("soft_wrist_turns", "last_smores_preview", "_forced_goal", "_forced_armed")
        saved_extras = {key: deepcopy(getattr(h, key)) for key in extras if hasattr(h, key)}
        planned, error = {}, []
        def preview(driver):
            h.hold_stance = True
            h.wrist_rotation[self.hand], h.extra_rot[self.hand] = None, None
            h.soft_wrist_turns = True
            pinch = h.frame.world_point(h.body.pinch(self.hand))
            frames, events, text = h._move(to_point(lambda _: pinch, lambda _: self.hand, gripper=0.)(h), h.objects_h())
            if frames is None or events or len(frames)*h.frame_interval("moving") > 2.:
                error.append(str(text) or "wrist reset did not produce a bounded native motion")
                raise SkillError(error[-1])
            scratch = mujoco.MjData(h.model)
            scratch.qpos[:] = h.data.qpos
            scratch.mocap_pos[:], scratch.mocap_quat[:] = h.data.mocap_pos, h.data.mocap_quat
            addresses = [int(h.model.joint(name).qposadr[0]) for name in h.body.names]
            pending = deepcopy(h.natural.pending)
            for k, frame in enumerate(frames):
                scratch.qpos[addresses] = frame
                if pending is not None:
                    scratch.qpos[h.base_adr] = pending[0][k]
                    if pending[1] is not None:
                        scratch.qpos[h.leg_adr] = pending[1][k]
                mujoco.mj_kinematics(h.model, scratch)
                wrist = h.hand_body[self.hand]
                pinch_now = scratch.xpos[wrist]+scratch.xmat[wrist].reshape(3, 3)@h.body.grasp_offset(self.hand)
                if np.linalg.norm(pinch_now-pinch) > self.pinch_slide_m:
                    raise SkillError("flexible Human pinch slides beyond30mm")
                reason = self.scene.obstacle(self.pose, scratch, include_self=True)
                if reason:
                    raise SkillError("flexible grasp payload clearance: "+str(reason))
            planned.update(frames=[np.asarray(frame).copy() for frame in frames], pending=pending)
            return {}
        try:
            ok = preview_authored_segment(h, preview)
        finally:
            for key in extras:
                if key in saved_extras:
                    setattr(h, key, saved_extras[key])
                else:
                    h.__dict__.pop(key, None)
        if not ok:
            raise SkillError("recovery natural wrist reset refused: "+str(error[-1:] or "native geometry"))
        self.planned = planned
        h.queue[:0] = [dict(kind="frames", name="continuous Human flexible grasp", plan=self.play),
                       s.call(self.complete)]

    def play(self, h):
        actor = next((row for row in self.rt.actors if str(row["id"]) == str(self.motion.binding["actor"])), {})
        if actor.get("kind", "human") != "human" or actor.get("human") is not h:
            raise SkillError("flexible grasp requires the actual Human actor")
        if getattr(h, "smores_grasp_compliance", None) is not None or getattr(h, "smores_finalization", None) is not None:
            raise SkillError("another Human grasp/placement scope is active")
        self.started = float(h.data.time)
        self.pinch_start = h.measured_pinch(self.hand).copy()
        self.saved = {key: deepcopy(getattr(h, key)) for key in ("wrist_rotation", "extra_rot")}
        h.wrist_rotation[self.hand], h.extra_rot[self.hand] = None, None
        origin, rotation = self.pose
        self.relative = {name: (rotation.T@(self.s.position(name)-origin), rotation.T@self.s.rotation(name))
                         for name in self.scene.carried}
        self.original_carry = h._carry
        self.had_carry, self.own_carry = "_carry" in h.__dict__, h.__dict__.get("_carry")
        def carry(*args, **kwargs):
            try:
                result = self.original_carry(*args, **kwargs)
                self.tick()
                return result
            except BaseException:
                self.close("carry error")
                raise
        self.carry = carry
        self.active, h.smores_grasp_compliance = True, self
        h._carry = carry
        pending = self.planned["pending"]
        h.natural.pending = pending
        h._emit("human_recovery_grasp_begin", item=self.motion.rod, body_repositioned=True,
                object_pose_changed=False, lifetime_s=self.lifetime_s)
        return self.planned["frames"]

    def tick(self):
        h, m = self.h, self.motion
        if not self.active:
            return
        if (float(h.data.time)-self.started > self.lifetime_s or m.rod not in h.attached
                or h.attached[m.rod][0] != self.hand or h.body.held[self.hand] != m.rod):
            raise SkillError("flexible Human grasp lost its finite owned scope")
        if self.rt.sessions.state[m.item] != self.history or partner_conflict(self.rt, m.binding["actor"], self.scene.carried):
            raise SkillError("flexible Human grasp ownership/history changed")
        if hasattr(self, "pinch_start") and np.linalg.norm(h.measured_pinch(self.hand)-self.pinch_start) > self.pinch_slide_m:
            raise SkillError("live flexible Human pinch slides beyond30mm")
        origin, rotation = self.pose
        for name, (p, r) in self.relative.items():
            address, dof = h.free[name]
            quaternion = np.empty(4)
            mujoco.mju_mat2Quat(quaternion, (rotation@r).reshape(9))
            h.data.qpos[address:address+3], h.data.qpos[address+3:address+7] = origin+rotation@p, quaternion
            h.data.qvel[dof:dof+6] = 0.
        mujoco.mj_kinematics(h.model, h.data)
        reason = self.scene.obstacle(self.pose, h.data, include_self=True)
        if reason:
            raise SkillError("flexible Human grasp live payload clearance: "+str(reason))
        wrist, wrist_r = h._hand_pose(self.hand)
        h.attached[m.rod] = (self.hand, wrist_r.T@(origin-wrist), wrist_r.T@rotation)

    def close(self, reason):
        if not self.active:
            return
        self.active = False
        h = self.h
        if getattr(h, "_carry", None) is self.carry:
            if self.had_carry:
                h._carry = self.own_carry
            else:
                h.__dict__.pop("_carry", None)
        if getattr(h, "smores_grasp_compliance", None) is self:
            h.smores_grasp_compliance = None
        for key, value in self.saved.items():
            setattr(h, key, value)
        h._emit("human_recovery_grasp_end", item=self.motion.rod, reason=reason,
                same_original_held=self.motion.rod in h.attached, fresh_admission_required=True)

    def complete(self, h):
        self.tick()
        self.close("native wrist reset completed before fresh carry admission")
        h.sync_pose()
        self.motion.grasp = deepcopy(h.attached[self.motion.rod])
        self.motion.used.clear()
        from .recovery_motion import SmoresRecoveryMotion
        self.motion.service = SmoresRecoveryMotion(self.motion, h)
        self.motion.service.begin()
        h.queue[:0] = [self.s.call(self.motion.poll_plan)]
