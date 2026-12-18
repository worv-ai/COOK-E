"""Bounded Human motion admission, execution and native effect accounting.

Adapters own geometry, scratch IK and motion. This controller never writes
world state, advances physics, assigns task success, or grants Robot help.
One advance performs at most one adapter preview; no hidden search loop.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from time import monotonic

from cooke.runtime import wall_clock

@dataclass(frozen=True)
class RecoveryIntent:
    original_task: str
    item: str
    actor: str
    requested_effect: str
    cause_evidence: dict = field(default_factory=dict)
    attempt_id: object = None


@dataclass(frozen=True)
class PlanningBudget:
    normal_previews: int = 12
    assisted_previews: int = 4
    candidates: int = 108
    wall_s: float = 20.
    execution_s: float = 60.

    def __post_init__(self):
        if (not 0 < self.normal_previews <= 12 or not 0 <= self.assisted_previews <= 4
                or not 0 < self.candidates <= 108 or not 0 < self.wall_s <= 20.
                or not 0 < self.execution_s <= 120.):
            raise ValueError("recovery budgets must be finite and within public caps")


@dataclass(frozen=True)
class RouteCertificate:
    token: str
    scene_token: str
    fingerprint: dict
    route: object
    mode: str
    estimated_remaining_s: float
    estimate_basis: str
    support_ref: object = None
    scope: str = "terminal_effect"


@dataclass
class PlanningHandle:
    intent: RecoveryIntent
    observation: dict
    budget: PlanningBudget
    started: float
    deadline: float
    candidates: object
    status: str = "pending"
    stage: str = "normal"
    inspected: int = 0
    previews: dict = field(default_factory=lambda: dict(normal=0, assisted=0))
    failures: list = field(default_factory=list)
    certificate: object = None
    retry_after_change: object = None


class HumanRecoveryMotion:
    def __init__(self, adapter, *, clock=monotonic):
        self.adapter, self.clock = adapter, clock
        self.handle = None
        self.state = "idle"
        self.serial = 0
        self.execution_started = None
        self.result = None
        self._restored = True
        self._failed_scenes = {}

    def observation_matches(self, previous, live, route=None):
        """Strict by default; a recovery adapter may prove the same route valid now."""
        verify = getattr(self.adapter, "recovery_observation_valid", None)
        if verify is not None:
            return bool(verify(previous, live, route))
        return previous["fingerprint"] == live["fingerprint"]

    def event(self, phase, **details):
        self.serial += 1
        h = self.handle
        obs = h.observation if h else {}
        identity = h.intent.attempt_id if h.intent.attempt_id is not None else obs.get("scene_token")
        event = dict(kind="human_recovery_motion", event_id=f"{h.intent.actor}:{h.intent.item}:{identity}:{self.serial}",
                     actor=h.intent.actor, item=h.intent.item, original_task=h.intent.original_task,
                     phase=phase, issue_code=details.pop("issue_code", "route_admission"),
                     cause_evidence=deepcopy(h.intent.cause_evidence), actual_correction=None,
                     verification=dict(motion_ok=False, task_satisfied=False,
                                       support_valid=False, history_preserved=False),
                     snapshot_id=obs.get("snapshot_id"), scene_token=obs.get("scene_token"))
        event.update(attempt_id=h.intent.attempt_id, fingerprint=deepcopy(obs.get("fingerprint")),
                     plan_token=h.certificate.token if h.certificate else None,
                     scope=obs.get("certificate_scope", "terminal_effect"),
                     final_effect_pending=obs.get("certificate_scope") == "current_segment",
                     segment_kind=obs.get("segment_kind"), segment_index=obs.get("segment_index"))
        event.update(details)
        self.adapter.emit(event)

    def begin(self, intent, observation=None, budget=None):
        if self.state not in ("idle", "done", "blocked", "cancelled", "unsupported", "timeout"):
            raise RuntimeError("finish or cancel the previous recovery intent first")
        obs = deepcopy(observation if observation is not None else self.adapter.capture_observation())
        budget = budget or PlanningBudget()
        now = self.clock()
        slack = obs.get("remaining_exit_slack_s")
        deadline = now + min(budget.wall_s, max(0., float(slack)) if slack is not None else budget.wall_s)
        self.handle = PlanningHandle(intent, obs, budget, now, deadline,
                                     iter(self.adapter.normal_candidates(obs)))
        self.result, self.execution_started, self._restored = None, None, True
        self.state = "plan_normal"
        self.event("detected")
        failed = self._failed_scenes.get((intent.original_task, intent.item, obs["scene_token"]))
        if failed:
            self._refuse("blocked", "unchanged_failed_scene", evidence=failed)
        return self.handle

    def _refuse(self, status, reason, **detail):
        h = self.handle
        self.restore(reason)
        h.status, h.retry_after_change, self.state = status, reason, status
        self.result = dict(status=status, reason=reason, refusal_evidence=deepcopy(h.failures), **detail)
        if status != "cancelled":
            self._failed_scenes[(h.intent.original_task, h.intent.item, h.observation["scene_token"])] = reason
        self.event("cancelled" if status == "cancelled" else "failed", issue_code=reason)
        return h

    def advance(self, handle, wall_deadline=None):
        if handle is not self.handle:
            raise ValueError("foreign planning handle")
        if handle.status != "pending":
            return handle
        if getattr(self.adapter, "recovery_observation_valid", None) is not None:
            live = self.adapter.capture_observation()
            if not self.observation_matches(handle.observation, live):
                return self._refuse("blocked", "scene_changed_during_planning")
        deadline = min(handle.deadline, wall_deadline) if wall_deadline is not None else handle.deadline
        if wall_clock.expired("recovery_deadline", self.clock(), deadline):
            return self._refuse("timeout", "planning_wall_or_exit_budget")
        if handle.inspected >= handle.budget.candidates:
            return self._refuse("blocked", "candidate_budget")
        cap = handle.budget.normal_previews if handle.stage == "normal" else handle.budget.assisted_previews
        try:
            normal_slice_used = (
                handle.stage == "normal"
                and handle.budget.assisted_previews
                and wall_clock.expired(
                    "recovery_normal_slice", self.clock(), handle.started + (handle.deadline - handle.started) / 2
                )
            )
            if handle.previews[handle.stage] >= cap or normal_slice_used:
                raise StopIteration
            candidate = next(handle.candidates)
        except StopIteration:
            if handle.stage == "normal" and handle.budget.assisted_previews:
                handle.stage, self.state = "assisted", "plan_assisted"
                handle.candidates = iter(self.adapter.assisted_candidates(handle.observation, tuple(handle.failures)))
                return handle
            return self._refuse("blocked", "no_certified_route")
        handle.inspected += 1
        handle.previews[handle.stage] += 1
        try:
            outcome = self.adapter.preview(candidate, handle.stage)
        except BaseException:
            self._refuse("blocked", "preview_exception")
            raise
        if wall_clock.expired("recovery_deadline", self.clock(), deadline):
            return self._refuse("timeout", "planning_wall_or_exit_budget")
        if not outcome.get("ok"):
            handle.failures.append(dict(candidate=outcome.get("candidate"), stage=handle.stage,
                                        reason=str(outcome.get("reason", "preview_rejected")),
                                        evidence=deepcopy(outcome.get("evidence", {}))))
            return handle
        if not outcome.get("full_route") or not outcome.get("scratch_restored"):
            handle.failures.append(dict(stage=handle.stage, reason="incomplete_route_or_restore_witness"))
            return handle
        live = self.adapter.capture_observation()
        if not self.observation_matches(handle.observation, live, outcome["route"]):
            return self._refuse("blocked", "scene_changed_during_planning")
        estimate = outcome.get("estimated_remaining_s")
        if estimate is None or not 0 < float(estimate) <= handle.budget.execution_s:
            return self._refuse("unsupported", "missing_or_excessive_duration")
        slack = live.get("remaining_exit_slack_s")
        if slack is not None and float(estimate) > float(slack):
            return self._refuse("blocked", "insufficient_exit_slack")
        self.serial += 1
        if getattr(self.adapter, "recovery_observation_valid", None) is not None:
            handle.observation.update(deepcopy(live))
        handle.certificate = RouteCertificate(
            token=f"{handle.intent.actor}:{handle.intent.item}:{self.serial}:{live['scene_token']}",
            scene_token=live["scene_token"], fingerprint=deepcopy(live["fingerprint"]),
            route=deepcopy(outcome["route"]), mode=handle.stage,
            estimated_remaining_s=float(estimate), estimate_basis=outcome["estimate_basis"],
            support_ref=deepcopy(outcome.get("support_ref")),
            scope=handle.observation.get("certificate_scope", "terminal_effect"))
        handle.status, self.state = handle.stage, "ready"
        self.event("plan_admitted", plan_token=handle.certificate.token, motion_ok=False)
        return handle

    def defer_continuation(self, reason):
        """An exhausted route may select an authored strategy, never a certificate.

        The strategy must certify and witness its current segment separately.
        Future grasp/IK and the original final effect remain unverified.
        """
        h = self.handle
        if h is None or h.certificate is not None or self.state not in ("blocked", "timeout"):
            raise ValueError("continuation requires an exhausted uncertified route")
        self.restore(reason)
        h.status = self.state = "assisted_pending"
        self.result = None
        self.event("progress", issue_code=reason, scope="current_segment",
                   final_effect_pending=True, future_segments_verified=False)

    def start(self, certificate):
        h = self.handle
        if self.state != "ready" or certificate is not h.certificate:
            raise ValueError("start needs this controller's current route certificate")
        live = self.adapter.capture_observation()
        previous = dict(fingerprint=certificate.fingerprint, scene_token=certificate.scene_token)
        if not self.observation_matches(previous, live, certificate.route):
            self._refuse("blocked", "stale_certificate")
            return False
        if live["fingerprint"] != certificate.fingerprint:
            old_token = certificate.token
            certificate = replace(certificate, token=f"{old_token}:revalidated:{self.serial+1}",
                                  scene_token=live["scene_token"], fingerprint=deepcopy(live["fingerprint"]))
            h.certificate = certificate
            h.observation.update(deepcopy(live))
            self.event("route_revalidated", issue_code="same_route_current_geometry_revalidated",
                       previous_plan_token=old_token, route_changed=False)
        self._restored = False
        try:
            self.adapter.start(certificate)
            self.execution_started = self.adapter.world_time()
            self.state = "execute"
            self.event("started", plan_token=certificate.token)
            return True
        except BaseException:
            self._refuse("blocked", "execution_start_exception")
            raise

    def tick(self, measured_state=None):
        if self.state not in ("execute", "settle_verify"):
            return self.result
        if self.adapter.world_time() - self.execution_started >= self.handle.budget.execution_s:
            self.cancel("execution_world_budget")
            return self.result
        try:
            reason = self.adapter.execution_guard(measured_state)
            if reason:
                self.cancel(str(reason))
            return self.result
        except BaseException:
            self.cancel("execution_guard_exception")
            raise

    def restore(self, reason):
        if not self._restored:
            try:
                self.adapter.restore(reason)
            finally:
                self._restored = True

    def verify(self):
        if self.state != "execute":
            raise RuntimeError("native verification requires an executed route")
        self.state = "restore"
        self.restore("execution complete; restore before native verification")
        self.state = "settle_verify"
        try:
            evidence = self.adapter.native_effect()
        except BaseException:
            self._refuse("blocked", "native_verification_exception")
            raise
        intermediate = self.handle.observation.get("certificate_scope") == "current_segment"
        keys = ("motion_ok", "segment_satisfied" if intermediate else "task_satisfied",
                "support_valid", "history_preserved")
        ok = all(evidence.get(key) is True for key in keys)
        if intermediate:
            evidence["task_satisfied"] = False
        self.result = dict(status="done" if ok else "blocked", verification=deepcopy(evidence))
        self.state = self.result["status"]
        self.event(("segment_verified" if intermediate else "effect_verified") if ok else "failed", verification=deepcopy(evidence),
                   issue_code="native_effect" if ok else "native_effect_rejected",
                   actual_correction=self.handle.intent.requested_effect if ok and not intermediate else None,
                   future_segments_verified=False if intermediate else None)
        return self.result

    def cancel(self, reason="cancelled"):
        if self.handle is not None and self.state not in ("done", "cancelled", "blocked", "timeout", "unsupported"):
            try:
                self.adapter.cancel(reason)
            finally:
                self._refuse("cancelled", reason)
        return self.result

    def held_chain_options(self, actor_id, scene_token):
        """No preview here. Only an unconsumed current route is verified."""
        h = self.handle
        if h is None or str(actor_id) != h.intent.actor:
            return []
        if h.intent.requested_effect not in ("park", "assemble"):
            return []
        cert = h.certificate
        live = self.adapter.capture_observation()
        current_token = (live["scene_token"] if getattr(self.adapter, "recovery_observation_valid", None) is not None
                         else cert.scene_token if cert else None)
        verified = (self.state == "ready" and cert is not None and cert.scope == "terminal_effect"
                    and scene_token == current_token
                    and self.observation_matches(dict(fingerprint=cert.fingerprint, scene_token=cert.scene_token),
                                                 live, cert.route))
        blocked = self.state in ("blocked", "timeout", "unsupported", "cancelled")
        return [dict(item=h.intent.item, branch="park" if h.intent.requested_effect == "park" else "assemble",
                     selected=True, scene_token=live["scene_token"],
                     certificate_scene_token=cert.scene_token if cert else None,
                     support_ref=cert.support_ref if cert else None,
                     feasibility="verified" if verified else "blocked" if blocked else "unknown",
                     plan_token=cert.token if verified else None,
                     fingerprint=deepcopy(live["fingerprint"]),
                     estimated_remaining_s=cert.estimated_remaining_s if verified else None,
                     estimate_basis=cert.estimate_basis if verified else "no current full scratch certificate",
                     recovery_status=self.state, cancel_status="cancelled" if self.state == "cancelled" else None,
                     required_state_change=h.retry_after_change if blocked else None)]

    def export_state(self):
        """Explicit metadata only; executable routes/leases are never pickled."""
        h = self.handle
        return dict(schema="human_recovery_motion/1", state=self.state, serial=self.serial,
                    intent=asdict(h.intent) if h else None, observation=deepcopy(h.observation) if h else None,
                    budget=asdict(h.budget) if h else None, failures=deepcopy(h.failures) if h else [],
                    previews=deepcopy(h.previews) if h else {}, result=deepcopy(self.result),
                    previous_plan_token=h.certificate.token if h and h.certificate else None,
                    certificate_restorable=False)

    def restore_state(self, saved):
        if saved.get("schema") != "human_recovery_motion/1":
            raise ValueError("unknown Human recovery state schema")
        self.cancel("checkpoint restore invalidates pending route/release")
        self.adapter.restore("checkpoint restore before physics")
        self.serial = int(saved["serial"])
        self._restored = True
        if saved.get("intent") is None:
            self.handle, self.state = None, "idle"
            return
        now = self.clock()
        self.handle = PlanningHandle(RecoveryIntent(**saved["intent"]), deepcopy(saved["observation"]),
                                     PlanningBudget(**saved["budget"]), now, now, iter(()))
        self.handle.failures = deepcopy(saved.get("failures", []))
        self.handle.previews = deepcopy(saved.get("previews", {}))
        self._refuse("blocked", "checkpoint_requires_native_reobservation")
