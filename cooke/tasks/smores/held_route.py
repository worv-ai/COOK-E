"""Finite normal-first Human held-segment rerouting through the shared service.

Routes keep the currently measured grasp. They do not cross a future capture
or release and cannot grant recipe effects. Exact-pair extraction remains a
separate short capability after all zero-lease alternatives are refused.
"""
from copy import deepcopy
from time import monotonic

import mujoco
import numpy as np

from cooke.human.human_recovery_motion import HumanRecoveryMotion, PlanningBudget, RecoveryIntent
from cooke.human.human_skills import SkillError
from .recovery_motion import digest


class HeldSegmentRoute:
    minor = False

    def __init__(self, adapter, commands, phase, normal_failure, resume, witnessed, skip, *,
                 original_task, minor=False):
        self.adapter, self.human, self.runtime = adapter, adapter.human, adapter.runtime
        self.skills, self.commands, self.phase = adapter.skills, commands, phase
        self.normal_failure, self.resume, self.witnessed, self.skip = normal_failure, resume, witnessed, skip
        self.controller = HumanRecoveryMotion(self)
        self.name = next(iter(self.human.attached))
        self.grasp = deepcopy(self.human.attached[self.name])
        self.start_pos = self.runtime.pos(self.name).copy()
        self.rotation = self.skills.rotation(self.name).copy()
        self.goal = self.goal_rotation = None
        self.audit = []
        self.task = original_task
        self.minor = minor
        self.config = adapter.config.get("held_routes", {})
        if not (0 < self.config.get("rise_m", .12) <= .2 and 0 < self.config.get("retreat_m", .06) <= .12):
            raise ValueError("held route rise/retreat must be finite within .2/.12m")
        payload = set(adapter.payload(self.name))
        self.history = {key: deepcopy(self.runtime.sessions.state[key]) for key, row in self.runtime.items.items()
                        if payload & {row["skewer"], row["marshmallow"]}}

    def observation(self):
        rt, h = self.runtime, self.human
        fingerprint = dict(world=digest((rt.data.qpos, rt.data.eq_active)), grasp=digest(h.attached),
                           claims=digest(rt.claims.snapshot()), controller=digest((h.body.save(), h.body.T)))
        token = digest(fingerprint)
        return dict(scene_token=token, snapshot_id=token, fingerprint=fingerprint,
                    certificate_scope="current_segment", segment_kind=self.phase.get("name"))

    capture_observation = observation

    def begin(self, h):
        from .recovery_segments import command_sequence, preview_authored_segment
        scratch = mujoco.MjData(h.model)
        scratch.qpos[:] = h.data.qpos
        addresses = [int(h.model.joint(name).qposadr[0]) for name in h.body.names]
        def endpoint(driver):
            for _, frames, events in command_sequence(h, self.commands):
                if events:
                    raise SkillError("held rerouting cannot cross native capture or release")
                scratch.qpos[addresses] = frames[-1]
                pending = h.natural.pending
                if pending is not None:
                    scratch.qpos[h.base_adr] = pending[0][-1]
                    if pending[1] is not None:
                        scratch.qpos[h.leg_adr] = pending[1][-1]
                mujoco.mj_kinematics(h.model, scratch)
                wrist = h.hand_body[self.grasp[0]]
                rotation = scratch.xmat[wrist].reshape(3, 3)
                self.goal = scratch.xpos[wrist]+rotation@self.grasp[1]
                self.goal_rotation = rotation@self.grasp[2]
            return {}
        endpoint_ok = preview_authored_segment(h, endpoint) and self.goal is not None
        self.adapter.binding["held_route_endpoint_preview"] = dict(ok=bool(endpoint_ok),
            scope="scratch endpoint generation only; every candidate still needs complete held sweep")
        if not endpoint_ok:
            return False
        self.controller.begin(RecoveryIntent(self.task, self.name, self.adapter.actor, "clear_route",
            dict(normal_failure=self.normal_failure), self.adapter.binding.get("attempt_id")),
            budget=PlanningBudget(normal_previews=1, assisted_previews=1 if self.minor else 4,
                                  candidates=3 if self.minor else 6, wall_s=20., execution_s=60.))
        h.recovery_motion_service = self.controller
        h.queue[:0] = [self.skills.call(self.poll)]
        return True

    def normal_candidates(self, obs):
        yield "original_refused"

    def assisted_candidates(self, obs, failures):
        delta = self.goal[:2]-self.start_pos[:2]
        norm = np.linalg.norm(delta)
        forward = delta/norm if norm > 1e-6 else np.array([1., 0.])
        left = np.array([-forward[1], forward[0]])
        routes = []
        cfg = getattr(self, "config", {})
        retreat_m, rise_m = float(cfg.get("retreat_m", .06)), float(cfg.get("rise_m", .12))
        for label, retreat, rise in (("higher", np.zeros(2), rise_m), ("forward_then_rise", forward*retreat_m, .08),
                                      ("left_then_rise", left*retreat_m, .08), ("right_then_rise", -left*retreat_m, .08)):
            first = self.start_pos+np.r_[retreat, 0.]
            height = max(self.start_pos[2], self.goal[2])+rise
            waypoints = [(first, self.rotation), (np.r_[first[:2], height], self.rotation),
                         (np.r_[self.goal[:2], height], self.goal_rotation), (self.goal, self.goal_rotation)]
            length = sum(float(np.linalg.norm(b[0]-a[0])) for a, b in zip([(self.start_pos, self.rotation), *waypoints], waypoints))
            routes.append(dict(label=label, waypoints=waypoints, length_m=length, leased_pairs=0))
        ordered = sorted(routes, key=lambda row: (row["leased_pairs"], row["length_m"], row["label"]))
        if self.minor:
            yield dict(choices=[dict(label="authored", authored=True, length_m=float(
                np.linalg.norm(self.goal-self.start_pos))), *ordered])
        else:
            yield from ordered

    def preview(self, candidate, mode):
        if candidate == "original_refused":
            return dict(ok=False, reason="original current-segment normal preview refused", evidence=self.normal_failure)
        if "choices" in candidate:
            accepted = []
            for choice in candidate["choices"]:
                if monotonic() >= self.controller.handle.deadline:
                    break
                outcome = self.preview(choice, mode)
                if outcome.get("ok"):
                    accepted.append(outcome)
            if not accepted:
                return dict(ok=False, reason="no bounded minor-relief route")
            return min(accepted, key=lambda row: (
                row["route"]["minor_preview"]["maximum_overlap_m"],
                row["route"]["minor_preview"]["last_close_s"], row["route"]["length_m"],
                row["route"]["candidate"]))
        from .recovery_segments import checked_steps
        h = self.human
        commands = (self.commands if candidate.get("authored") else
                    [self.skills.object_to(self.name, lambda driver, p=p: np.asarray(p), object_rotation=r)
                     for p, r in candidate["waypoints"]])
        clips = []
        original, present = h._move, "_move" in h.__dict__
        def traced(*args, **kwargs):
            frames, events, text = original(*args, **kwargs)
            if frames is not None and args and args[0]:
                if events:
                    raise SkillError("held alternative attempted a capture or release")
                clips.append(dict(frames=deepcopy(frames), pending=deepcopy(h.natural.pending)))
            return frames, events, text
        phase = dict(self.phase, name="held route "+candidate["label"], steps=commands)
        before = digest((h.data.qpos, h.data.qvel, h.data.eq_active, h.attached,
                         h.model.geom_contype, h.model.geom_conaffinity, self.runtime.claims.snapshot()))
        error = None
        try:
            h._move = traced
            checks = checked_steps(self.adapter, [phase], original_task=self.task,
                                   original_item=self.adapter.binding["item"], allow_fallback=False)
            checks[0]["fn"](h)
        except (SkillError, ValueError, RuntimeError) as exc:
            error = str(exc)
        finally:
            if present:
                h._move = original
            else:
                h.__dict__.pop("_move", None)
        restored = before == digest((h.data.qpos, h.data.qvel, h.data.eq_active, h.attached,
                         h.model.geom_contype, h.model.geom_conaffinity, self.runtime.claims.snapshot()))
        duration = sum(len(clip["frames"])*h.frame_interval("moving") for clip in clips)
        scope = getattr(h, "original_action_pair_scope", None)
        proof = deepcopy(scope.get("native_preview")) if self.minor and scope and error is None else None
        leased = ([row["geoms"] for row in proof["pairs"].values() if row["needed"]] if proof else [])
        self.audit.append(dict(candidate=candidate["label"], error=error, scratch_restored=restored,
                               duration_s=duration, leased_pairs=leased, length_m=candidate["length_m"]))
        self.adapter.binding["held_route_candidates"] = deepcopy(self.audit)
        return dict(ok=error is None and bool(clips) and restored and (not self.minor or bool(proof)),
                    reason=error, candidate=candidate["label"],
                    full_route=True, scratch_restored=restored, estimated_remaining_s=duration,
                    estimate_basis="actual admitted Human joint/base/leg clips", route=dict(clips=clips,
                    candidate=candidate["label"], leased_pairs=leased, minor_preview=proof,
                    length_m=candidate["length_m"], goal=self.goal.tolist(), goal_rotation=self.goal_rotation.tolist()))

    def poll(self, h):
        handle = self.controller.advance(self.controller.handle)
        if handle.status == "pending":
            h.queue[:0] = [self.skills.call(self.poll)]
        elif handle.certificate is None:
            if self.minor:
                self.restore("bounded minor route exhausted")
                raise SkillError("ordinary Human maneuver and bounded minor relief exhausted")
            h.recovery_motion_service = None
            h.queue[:0] = [self.skills.call(self.resume)]
        elif not self.controller.start(handle.certificate):
            raise SkillError("held recovery route certificate became stale")

    def start(self, certificate):
        h = self.human
        guards = self.skip(h)
        if self.minor:
            from cooke.human.human_recovery_pair_lease import activate_original_action_pairs, close_original_action_pairs
            proof = certificate.route["minor_preview"]
            scope = h.original_action_pair_scope
            if not proof or not proof["complete"]:
                raise SkillError("minor route lacks its complete native proof")
            pairs = {tuple(row["geoms"]) for row in proof["pairs"].values() if row["needed"]}
            if pairs:
                scope["pairs"] = pairs
                scope["native_preview"] = proof
                scope["duration_s"] = min(scope["time_limit_s"], max(.01, proof["last_close_s"]+.01))
                own = set(self.adapter.geoms(self.name))
                scope["blockers"].clear()
                scope["blockers"].update(self.adapter._geom_owners[g] for pair in pairs for g in pair if g not in own)
                scope.pop("separation", None)
                self.adapter.binding["direct_original_pairs"].update(
                    blockers=sorted(scope["blockers"]), exact_pairs=[list(pair) for pair in sorted(pairs)],
                    selected_native_preview=deepcopy(proof))
                activate_original_action_pairs(h)
            else:
                close_original_action_pairs(h, "selected route has positive native clearance")
        phases = []
        for clip in certificate.route["clips"]:
            def plan(driver, clip=clip):
                driver.natural.pending = deepcopy(clip["pending"])
                return deepcopy(clip["frames"])
            phases.append(dict(kind="frames", name="certified held route", plan=plan))
        h.queue[:0] = [*guards, *phases, self.skills.call(self.complete)]

    def complete(self, h):
        h.sync_pose()
        hand = self.grasp[0]
        h.wrist_rotation[hand] = h.frame.rotation(h._hand_pose(hand)[1])
        if self.controller.verify()["status"] != "done":
            raise SkillError("held alternative missed its measured segment endpoint")
        self.witnessed(h)

    def world_time(self):
        return float(self.runtime.data.time)

    def execution_guard(self, measured=None):
        from .repair import partner_conflict
        actual = self.human.attached.get(self.name)
        if (actual is None or actual[0] != self.grasp[0]
                or not np.allclose(actual[1], self.grasp[1], atol=1e-8)
                or not np.allclose(actual[2], self.grasp[2], atol=1e-8)):
            return "held route measured grasp changed"
        return partner_conflict(self.runtime, self.adapter.actor, self.adapter.payload(self.name))

    def native_effect(self):
        from .pose_contract import object_tracking
        track = object_tracking(self.runtime.pos(self.name), self.skills.rotation(self.name), self.goal, self.goal_rotation)
        ok = self.execution_guard() is None and track["position_error_m"] < .02 and track["rotation_error_deg"] < 10.
        history = all(self.runtime.sessions.state[key] == before for key, before in self.history.items())
        return dict(motion_ok=ok, segment_satisfied=ok, task_satisfied=False, support_valid=ok, history_preserved=history,
                    scope="current held segment only; recipe effect pending", object_tracking=track)

    def restore(self, reason):
        if self.minor:
            from cooke.human.human_recovery_pair_lease import close_original_action_pairs
            close_original_action_pairs(self.human, reason)

    def cancel(self, reason):
        self.human.queue.clear()
        self.human.frames, self.human.events = [], []

    def emit(self, event):
        scope = getattr(self.human, "original_action_pair_scope", None)
        pairs = [list(pair) for pair in sorted(scope["pairs"])] if self.minor and scope else []
        self.runtime.events.append(dict(event, t=self.world_time(), final_effect_pending=True,
                                        scope="current_segment", leased_pairs=pairs))
