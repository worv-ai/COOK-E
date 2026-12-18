"""Task-independent contracts and bounded, observable executor recovery.

Task documents own predicates and descriptions; physical executors own motion.
This module neither chooses another task nor declares that a goal is achieved.
"""

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class RecoveryPolicy:
    strategy: str
    max_attempts: int = 2
    active_time_s: float = 90.0
    max_clearances: int = 3
    effect_predicates: tuple[str, ...] = ()

    @classmethod
    def from_spec(cls, spec):
        if not spec:
            return None
        policy = cls(**{**spec, "effect_predicates": tuple(spec.get("effect_predicates", ()))})
        if policy.max_attempts < 0 or policy.active_time_s <= 0 or policy.max_clearances < 0:
            raise ValueError("recovery limits must be nonnegative, with positive active_time_s")
        return policy

    def permits_effect(self, evaluation):
        return (
            evaluation.satisfied is False
            and bool(evaluation.missing)
            and not evaluation.unknown
            and all(fact[0] in self.effect_predicates for fact in evaluation.missing)
        )


@dataclass(frozen=True)
class SkillContract:
    task: str
    version: int
    description: str
    completion: str
    phases: Mapping
    recovery: RecoveryPolicy | None
    settle_s: float = 0.0
    settle_predicates: tuple[str, ...] = ()
    motion: str | None = None
    backends: tuple[str, ...] = ()
    catalogue: Mapping | None = None
    motion_options: Mapping = field(default_factory=dict)

    @classmethod
    def from_document(cls, task, document):
        kind, _, variant = task.partition("_")
        spec = document["atomics"].get(kind, {})
        recovery = spec.get("recovery")
        if isinstance(recovery, str):
            recovery = document["recovery_profiles"][recovery]
        settle = spec.get("settle", {})
        skill = spec.get("skill", {})
        return cls(
            task=task,
            version=int(document.get("version", 1)),
            description=spec.get("description", task).format(variant=variant.replace("_", " ")),
            completion=spec.get("completion", "").format(variant=variant.replace("_", " ")),
            phases=spec.get("phases", {}),
            recovery=RecoveryPolicy.from_spec(recovery),
            settle_s=float(settle.get("seconds", 0.0)),
            settle_predicates=tuple(settle.get("predicates", ())),
            motion=skill.get("motion"),
            backends=tuple(skill.get("backends", ())),
            catalogue=skill.get("catalogue"),
            motion_options=skill.get("options", {}),
        )

    def settling_applies(self, evaluation):
        return (
            self.settle_s > 0
            and evaluation.satisfied is False
            and bool(evaluation.missing)
            and not evaluation.unknown
            and all(fact[0] in self.settle_predicates for fact in evaluation.missing)
        )


@dataclass
class RecoveryProgress:
    """Recovery clock advances only during its active motions, never dependency waits."""

    policy: RecoveryPolicy
    status: str = "idle"
    action: str | None = None
    reason: str | None = None
    attempts: int = 0
    active_s: float = 0.0

    def begin(self, action, reason, *, retry=False):
        if self.active_s >= self.policy.active_time_s or (retry and self.attempts >= self.policy.max_attempts):
            self.finish("exhausted", "recovery budget exhausted")
            return False
        if retry:
            self.attempts += 1
        self.status, self.action, self.reason = "recovering", action, reason
        return True

    def advance(self, seconds, *, paused=False, waiting=False):
        if self.status not in ("recovering", "waiting"):
            return
        self.status = "waiting" if waiting or paused else "recovering"
        if not waiting and not paused:
            self.active_s += max(0.0, float(seconds))
        if self.active_s >= self.policy.active_time_s:
            self.finish("exhausted", "recovery active-time budget exhausted")

    def finish(self, status, reason=None):
        self.status = status
        if reason is not None:
            self.reason = reason

    def observation(self):
        return dict(
            automatic=True,
            status=self.status,
            action=self.action,
            reason=self.reason,
            attempts=self.attempts,
            max_attempts=self.policy.max_attempts,
            active_s=round(self.active_s, 3),
            remaining_s=round(max(0.0, self.policy.active_time_s - self.active_s), 3),
        )
