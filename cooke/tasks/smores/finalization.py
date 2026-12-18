"""Finite Human final approach and release support; native placement is checked afterwards.

Use only after an ordinary achievable approach. Targets are motion references,
never Robot/product yaw requirements. No contact masks, claims, success flags,
or permanent constraints are changed.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from cooke.human.human_skills import HumanMotionController, SkillError


class HumanFinalization:
    """B-callable seam: begin/tag/align/close around existing release phases.

    ``target() -> (world_position, world_rotation)`` is read after approach.
    ``payload`` includes every carried free body (including mounted food).
    ``tag(phase)`` marks only this scope's approach/open/short retreat phases.
    Insert begin, ordinary object_to approach, align, tagged hold(until=ready),
    open, short withdrawal, close, then an UNASSISTED native support dwell.
    """

    translation_m, rotation_deg, blend_s = .008, 5., .25
    release_s, lifetime_s = 1.0, 4.0

    def __init__(self, skills, item, target, *, payload=None, restore=None):
        self.skills, self.human, self.item, self.target = skills, skills.human, item, target
        self.payload = tuple(dict.fromkeys(payload or (item,)))
        if item not in self.payload:
            raise ValueError("finalization payload must contain the held item")
        self.active, self.ready, self.mode = False, False, "approach"
        self.hooks, self.saved = {}, {}
        self.restore = dict(restore or {})

    def phases(self, release, withdraw):
        """Wrap existing opening and a short withdrawal; native dwell stays outside.

        The caller still admits its ordinary approach/open/withdraw body path.
        Alignment separately checks the full <=1mm/1deg sampled payload sweep
        in native scratch geometry. Nothing certifies a future pickup or route.
        """
        s = self.skills
        return [self.tag(s.call(self.begin)), self.tag(s.call(self.align)),
                self.tag(dict(kind="hold", name="settle Human final approach", activity="place",
                              until=lambda h: self.ready,
                              timeout=1.1 if getattr(self, "speed_m_s", None) else .5, required=True,
                              timeout_error="Human final approach did not stabilize")),
                self.tag(s.call(lambda h: setattr(self, "mode", "opening"))),
                self.tag(release), self.tag(withdraw),
                s.call(lambda h: self.close("before native support dwell"))]

    def tag(self, phase):
        return dict(phase, human_finalization=self)

    def now(self):
        clock = getattr(self.human, "_clock_time", None)
        return float(self.human.data.time if clock is None else clock)

    def begin(self, h):
        if (not isinstance(h, HumanMotionController) or h is not self.human
                or self.active or self.mode != "approach"):
            raise SkillError("finalization requires its original Human and a fresh scope")
        if self.item not in h.attached or h.body.held[h.attached[self.item][0]] != self.item:
            raise SkillError("finalization requires an actual owned Human grasp")
        if getattr(h, "smores_finalization", None) is not None:
            raise SkillError("a Human finalization scope is already active")
        self.started = self.now()
        self.side = h.attached[self.item][0]
        self.saved = {key: getattr(h, key) for key in
                      ("hold_stance", "retract", "slowdown", "placement_tolerance_m") if hasattr(h, key)}
        self.saved.update(self.restore)
        self.active = True
        h.smores_finalization = self
        for name in ("_carry",):
            original = getattr(h, name, None)
            if original is None:
                continue
            owned = h.__dict__.get(name)
            had_own = name in h.__dict__
            def wrapper(*args, _original=original, **kwargs):
                try:
                    result = _original(*args, **kwargs)
                    self.tick()
                    return result
                except BaseException:
                    self.close("carry/error")
                    raise
            self.hooks[name] = (wrapper, had_own, owned)
            setattr(h, name, wrapper)
        h._emit("human_finalization_begin", item=self.item, payload=list(self.payload),
                max_translation_m=self.translation_m, max_rotation_deg=self.rotation_deg,
                max_release_s=self.release_s, max_lifetime_s=self.lifetime_s)

    def align(self, h):
        """Freeze a tiny correction only after the body's ordinary final approach."""
        if not self.active or self.item not in h.attached:
            raise SkillError("finalization alignment lost its owned Human grasp")
        self.start_p = self.skills.position(self.item).copy()
        self.start_R = self.skills.rotation(self.item).copy()
        self.goal_p, self.goal_R = (np.asarray(value, float).copy() for value in self.target())
        self.turn = Rotation.from_matrix(self.start_R.T @ self.goal_R).as_rotvec()
        distance = float(np.linalg.norm(self.goal_p-self.start_p))
        angle = float(np.degrees(np.linalg.norm(self.turn)))
        if not np.all(np.isfinite([distance, angle])):
            raise SkillError("non-finite Human finalization target")
        self.adjust = (distance <= self.translation_m and angle <= self.rotation_deg
                       and (distance > 1e-8 or angle > 1e-6))
        speed = getattr(self, "speed_m_s", None)
        if speed and self.adjust:
            self.blend_s = float(np.clip(distance/speed, type(self).blend_s, 1.))
        if not self.adjust:
            self.goal_p, self.goal_R = self.start_p.copy(), self.start_R.copy()
            self.turn = np.zeros(3)
        pinch = h.measured_pinch(self.side)
        self.grasp_local = self.start_R.T @ (pinch-self.start_p)
        self.relative = {name: (self.start_R.T @ (self.skills.position(name)-self.start_p),
                               self.start_R.T @ self.skills.rotation(name)) for name in self.payload}
        self.own_geoms = {g for name in self.payload for g in h.item_geoms[name]}
        self.hand_bodies = {h.hand_body[self.side]}
        for body in range(h.model.nbody):
            if int(h.model.body_parentid[body]) in self.hand_bodies:
                self.hand_bodies.add(body)
        self.initial_contacts = {tuple(sorted((int(c.geom1), int(c.geom2)))): float(c.dist)
                                 for c in h.data.contact[:h.data.ncon]}
        self.check_audit = dict(candidate_pairs=0, samples=0, native_queries=0, active_pair_skips=0)
        count = max(1, int(np.ceil(distance/.001)), int(np.ceil(angle))) if self.adjust else 1
        if self.adjust and (distance > 1e-8 or angle > 1e-6):
            accepted = self.check_correction(distance, angle, count)
            if not accepted:
                self.adjust = False
                self.goal_p, self.goal_R = self.start_p.copy(), self.start_R.copy()
                self.turn = np.zeros(3)
        self.align_started, self.mode = self.now(), "align"
        h._emit("human_finalization_alignment", item=self.item, correction_used=self.adjust,
                authored_error_m=distance, authored_error_deg=angle,
                tracking_is_diagnostic=True, blend_s=self.blend_s,
                correction_check=dict(self.check_audit))

    def _scratch(self):
        import mujoco
        scratch = mujoco.MjData(self.human.model)
        return scratch

    def pose(self, fraction):
        u = float(np.clip(fraction, 0., 1.))
        u = u*u*(3.-2.*u)
        return self.start_p+(self.goal_p-self.start_p)*u, self.start_R @ Rotation.from_rotvec(self.turn*u).as_matrix()

    def _poses(self, position, rotation):
        return {name: (position+rotation@p, rotation@R) for name, (p, R) in self.relative.items()}

    def authorized_pair(self, first, second):
        from cooke.human.human_recovery_pair_lease import recovery_pair_excluded
        h = self.human
        lease = getattr(h, "recovery_pair_lease", None)
        pair = tuple(sorted((int(first), int(second))))
        return bool(lease is not None and lease.active and pair in lease.pairs
                    and pair in lease.policy.exclusions.get(lease.owner, ())
                    and recovery_pair_excluded(h, first, second))

    def check_correction(self, distance, angle, count):
        """Once-only, bounded native sweep for the tiny EXTRA motion.

        Conservative swept AABBs select candidate pairs; they never reject.
        Native distances decide only whether to decline this optional residual.
        Ordinary approach and native product criteria remain their owners'.
        """
        import mujoco
        h = self.human
        scratch = self._scratch()
        scratch.qpos[:] = h.data.qpos
        scratch.mocap_pos[:] = h.data.mocap_pos
        scratch.mocap_quat[:] = h.data.mocap_quat
        def bounds(geom):
            R = h.data.geom_xmat[geom].reshape(3, 3)
            center = h.data.geom_xpos[geom]+R@h.model.geom_aabb[geom, :3]
            half = np.abs(R)@h.model.geom_aabb[geom, 3:]
            return center, half
        candidates = []
        for first in sorted(self.own_geoms):
            center, half = bounds(first)
            radius = np.linalg.norm(center-self.start_p)+np.linalg.norm(half)
            pad = distance+2*radius*np.sin(np.deg2rad(angle)/2)+.001
            for second in range(h.model.ngeom):
                if (second in self.own_geoms or int(h.model.geom_bodyid[second]) in self.hand_bodies
                        or not (h.model.geom_contype[second] or h.model.geom_conaffinity[second])):
                    continue
                other, extent = bounds(second)
                plane = int(h.model.geom_type[second]) == int(mujoco.mjtGeom.mjGEOM_PLANE)
                if plane or np.all(np.abs(other-center) <= half+extent+pad):
                    candidates.append((first, second))
        self.check_audit["candidate_pairs"] = len(candidates)
        if getattr(self, "speed_m_s", None) and len(candidates)*(count+1) > 512:
            count = max(2, 512//max(1, len(candidates))-1)
            self.check_audit["samples_reduced_to"] = count
        if len(candidates)*(count+1) > 512:
            self.check_audit["declined"] = "bounded native query budget"
            return False
        for fraction in np.linspace(0., 1., count+1):
            self.check_audit["samples"] += 1
            for name, (p, R) in self._poses(*self.pose(fraction)).items():
                adr, _ = h.free[name]
                scratch.qpos[adr:adr+3] = p
                q = Rotation.from_matrix(R).as_quat()
                scratch.qpos[adr+3:adr+7] = q[[3, 0, 1, 2]]
            mujoco.mj_kinematics(h.model, scratch)
            for first, second in candidates:
                if self.authorized_pair(first, second):
                    self.check_audit["active_pair_skips"] += 1
                    continue
                gap = float(mujoco.mj_geomDistance(h.model, scratch, first, second, .01, None))
                self.check_audit["native_queries"] += 1
                if not np.isfinite(gap) or gap < -.001:
                    self.check_audit["declined"] = "proposed residual native clearance"
                    return False
        return True

    def new_native_contact(self):
        """Cheap actual-contact interruption; never an additional task failure."""
        h = self.human
        for contact in h.data.contact[:h.data.ncon]:
            first, second = int(contact.geom1), int(contact.geom2)
            if first not in self.own_geoms:
                first, second = second, first
            if (first not in self.own_geoms or second in self.own_geoms
                    or int(h.model.geom_bodyid[second]) in self.hand_bodies
                    or self.authorized_pair(first, second)):
                continue
            baseline = self.initial_contacts.get(tuple(sorted((first, second))), 0.)
            if contact.dist < min(-.001, baseline-.0005):
                return True
        return False

    def apply(self, position, rotation):
        """Same free-joint write/rebase pattern as the existing Human clamp."""
        import mujoco
        h = self.human
        for name, (p, R) in self._poses(position, rotation).items():
            adr, dof = h.free[name]
            q = Rotation.from_matrix(R).as_quat()
            h.data.qpos[adr:adr+3], h.data.qpos[adr+3:adr+7] = p, q[[3, 0, 1, 2]]
            h.data.qvel[dof:dof+6] = 0.
        mujoco.mj_kinematics(h.model, h.data)
        if self.item in h.attached:
            wrist, wrist_R = h._hand_pose(self.side)
            h.attached[self.item] = (self.side, wrist_R.T @ (position-wrist), wrist_R.T @ rotation)

    def tick(self):
        if not self.active:
            return
        h, now = self.human, self.now()
        queue = getattr(h, "queue", ())
        physical = next((phase for phase in queue if phase.get("kind") != "call"), None)
        own_phase = bool(queue and queue[0].get("human_finalization") is self)
        own_after_calls = physical is not None and physical.get("human_finalization") is self
        if not own_phase and not own_after_calls:
            self.close("phase ended/cancelled")
            return
        if now-self.started > self.lifetime_s:
            raise SkillError("Human finalization exceeded its finite lifetime")
        if self.mode == "approach":
            return
        held = self.item in h.attached
        if held and h.body.held[self.side] != self.item:
            raise SkillError("Human finalization lost its actual owned grasp")
        if not held and not self.ready:
            raise SkillError("Human release preceded final approach alignment")
        if not held:
            touched = sorted(set(self.payload) & set(self.skills.runtime.attached()))
            if touched:
                h._emit("human_finalization_released_payload_touched", item=self.item, touched=touched)
                self.close("released payload touched by another body; ordinary physics continues")
                return
            if self.mode != "release":
                self.released_at, self.mode = now, "release"
            if now-self.released_at > self.release_s:
                self.close("finite release stabilization complete")
                return
        fraction = (now-self.align_started)/self.blend_s
        position, rotation = self.pose(fraction)
        if self.new_native_contact():
            self.ready = True
            self.close("assistance declined: new native payload contact; ordinary physics continues")
            return
        if held:
            if self.mode == "align":
                native = self.skills.position(self.item)
                native_R = self.skills.rotation(self.item)
                angle = np.degrees(Rotation.from_matrix(native_R.T@rotation).magnitude())
                if np.linalg.norm(position-native) > self.translation_m or angle > self.rotation_deg:
                    self.ready = True
                    self.close("assistance declined: ordinary wrist moved beyond residual bound")
                    return
            pinch_gap = np.linalg.norm(h.measured_pinch(self.side)-(position+rotation@self.grasp_local))
            from cooke.human.human_eef import GRAB_RADIUS_M
            if not np.isfinite(pinch_gap) or pinch_gap > GRAB_RADIUS_M:
                raise SkillError("Human finalization exceeded the original measured grasp radius")
        self.apply(position, rotation)
        if not self.ready and fraction >= 1.:
            h._emit("human_finalization_aligned", item=self.item, payload=list(self.payload),
                    position_world_m=position.tolist(), rotation_world=rotation.tolist(),
                    actual_held=self.item in h.attached, correction_used=self.adjust)
            self.ready = True

    def close(self, reason="before native support dwell"):
        if not self.active:
            return
        self.active = False
        human = self.human
        if getattr(human, "smores_finalization", None) is self:
            human.smores_finalization = None
        for name, (wrapper, had_own, owned) in self.hooks.items():
            if getattr(human, name, None) is wrapper:
                if had_own:
                    setattr(human, name, owned)
                else:
                    human.__dict__.pop(name, None)
        for key, value in self.saved.items():
            setattr(human, key, value)
        human._emit("human_finalization_end", item=self.item, reason=reason,
                    elapsed_s=self.now()-self.started, released=self.item not in human.attached,
                    assistance_removed=True, native_support_pending=True)
