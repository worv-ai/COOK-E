"""The State Engine — answers **"What can be done now?"**

Strict responsibility split (this PoC is validating exactly this):

    Engine   : feasibility only.  Given the current symbolic state + runtime
               context, which atomic tasks are executable?  Why is a task
               blocked?  Apply an effect.  Is the goal reached?
    Selector : (see policy.py) chooses *among* the engine's executable set.

The engine holds **no** state of its own.  Runtime state (the set of base
facts) and the :class:`RuntimeContext` (who is busy, which resources are
occupied) are passed in.  Derived predicates (``free``, ``available``,
``available_to``) are *computed*, never stored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

from .predicates import DERIVED_PREDICATES, Fact, LOCATION_PREDS, fmt, location_facts_of, placed_object  # noqa: F401
from .schema import AtomicTask, Recipe

Scope = Literal["live", "candidate", "unknown"]


@dataclass(frozen=True)
class StateSnapshot:
    """One observation; candidate evidence never falls back to live facts."""

    observed: Mapping[str, Any]
    scope: Scope = "live"
    facts: frozenset[Fact] = frozenset()
    unknown_predicates: frozenset[str] = frozenset()
    snapshot_id: str = ""
    context: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationResult:
    satisfied: bool | None
    scope: Scope
    missing: tuple[Fact, ...] = ()
    unknown: tuple[Fact, ...] = ()
    snapshot_id: str = ""
    execution_id: str | None = None
    attempt_id: str | None = None

    @property
    def status(self) -> str:
        return "unknown" if self.satisfied is None else "satisfied" if self.satisfied else "unsatisfied"

    @property
    def reason(self) -> str:
        details = [f"missing {fmt(f)}" for f in self.missing]
        details += [f"unobserved {fmt(f)}" for f in self.unknown]
        return f"state_engine ({self.scope}): {self.status}" + (": " + "; ".join(details) if details else "")


@dataclass
class RuntimeContext:
    """The non-symbolic runtime facts needed to evaluate derived predicates.

    These are supplied by the simulator; they are *not* stored in the symbolic
    state, which is the whole point — ``free(robot)`` etc. are derived.
    """

    agents: list[str]
    busy_agents: set[str] = field(default_factory=set)
    occupied_resources: set[str] = field(default_factory=set)


class StateEngine:
    def __init__(self, recipe: Recipe):
        self.recipe = recipe

    def evaluate(
        self, conditions: list[Fact], snapshot: StateSnapshot, ctx: RuntimeContext | None = None, **ids
    ) -> EvaluationResult:
        """Evaluate the declared conditions against one explicitly scoped observation."""
        ctx = ctx or RuntimeContext([])
        unknown = tuple(f for f in conditions if snapshot.scope == "unknown" or f[0] in snapshot.unknown_predicates)
        missing = tuple(f for f in conditions if f not in unknown and not self.holds(f, snapshot.facts, ctx))
        satisfied = False if missing else None if unknown else bool(conditions)
        return EvaluationResult(
            satisfied,
            snapshot.scope,
            missing,
            unknown,
            snapshot.snapshot_id,
            ids.get("execution_id"),
            ids.get("attempt_id"),
        )

    def holds(self, fact: Fact, state: set[Fact], ctx: RuntimeContext) -> bool:
        """Truth of a (base or derived) predicate under state + runtime ctx."""
        name = fact[0]
        if name == "free":
            return fact[1] not in ctx.busy_agents
        if name == "available":
            return fact[1] not in ctx.occupied_resources
        if name == "available_to":
            agent, obj = fact[1], fact[2]
            if not self._has_known_location(obj, state):
                return False
            return not any(f[0] == "holding" and f[2] == obj and f[1] != agent for f in state)
        return fact in state

    LOCATION_PREDS = LOCATION_PREDS

    def _has_known_location(self, obj: str, state: set[Fact]) -> bool:
        """True if ``obj`` has any known symbolic location fact in ``state``."""
        return bool(location_facts_of(obj, state))

    def derived_facts(self, state: set[Fact], ctx: RuntimeContext) -> set[Fact]:
        """Enumerate currently-true derived facts (for stats / tracing)."""
        out: set[Fact] = set()
        for a in ctx.agents:
            if a not in ctx.busy_agents:
                out.add(("free", a))
        for r in self.recipe.resources:
            if r not in ctx.occupied_resources:
                out.add(("available", r))
        for obj in self.recipe.objects:
            for a in ctx.agents:
                if self.holds(("available_to", a, obj), state, ctx):
                    out.add(("available_to", a, obj))
        return out

    def already_satisfied(self, task: AtomicTask, state: set[Fact]) -> bool:
        """True if the task's success condition already holds (a no-op now).

        Such a task is not offered as executable: re-running an action whose
        effect is already achieved is never useful in this PoC.
        """
        return self.evaluate(task.success, StateSnapshot({}, facts=frozenset(state))).satisfied is True

    def blockers(self, task: AtomicTask, agent: str, state: set[Fact], ctx: RuntimeContext) -> list[str]:
        """Human-readable reasons ``task`` cannot start now for ``agent``.

        Empty list == executable.  This is the "Concern B" instrument: it tells
        you exactly which base predicate / resource is missing.
        """
        reasons: list[str] = []
        if self.already_satisfied(task, state):
            reasons.append("already satisfied (no-op)")
        if agent not in task.possible_agents:
            reasons.append(f"agent {agent} not in possible_agents " f"{task.possible_agents}")
        if agent in ctx.busy_agents:
            reasons.append(f"agent {agent} is busy")
        for other in task.required_agents():
            if other == agent:
                continue
            if other not in ctx.agents:
                reasons.append(
                    f"joint role {task.role_of(other)} needs agent " f"{other}, which is not in this rollout"
                )
            elif other in ctx.busy_agents:
                reasons.append(f"joint partner {other} " f"({task.role_of(other)}) is busy")
        for p in task.pre:
            if not self.holds(p, state, ctx):
                reasons.append(f"missing {fmt(p)}")
        for r in task.resources:
            if r in ctx.occupied_resources:
                reasons.append(f"resource {r} occupied")
        return reasons

    def is_executable(self, task: AtomicTask, agent: str, state: set[Fact], ctx: RuntimeContext) -> bool:
        return not self.blockers(task, agent, state, ctx)

    def executable(self, agent: str, state: set[Fact], ctx: RuntimeContext) -> list[str]:
        """All atomic task ids executable *right now* by ``agent``.

        Deterministic order (recipe declaration order) so the selector, not the
        engine, breaks ties.
        """
        return [t.id for t in self.recipe.runtime_tasks().values() if self.is_executable(t, agent, state, ctx)]

    def apply(self, state: set[Fact], add: list[Fact], delete: list[Fact]) -> set[Fact]:
        """Return a new state with ``delete`` removed and ``add`` added."""
        new = set(state)
        for f in delete:
            new.discard(f)
        for f in add:
            new.add(f)
        return new

    def spatial_conflicts(self, state: set[Fact]) -> list[str]:
        """Detect movable objects that occupy >1 mutually-exclusive location.

        A movable object must be in exactly one place at a time:
        ``at(x,*) / on(x,*) / in(x,*) / holding(*,x)`` are mutually exclusive.
        Returns a human-readable list of violations (empty == consistent).
        """
        locations: dict[str, list[str]] = {}
        for f in state:
            obj = placed_object(f)
            if obj is not None:
                locations.setdefault(obj, []).append(fmt(f))
        conflicts = []
        for obj, locs in sorted(locations.items()):
            if len(locs) > 1:
                conflicts.append(f"{obj}: {', '.join(sorted(locs))}")
        return conflicts

    def goal_reached(self, state: set[Fact]) -> bool:
        return self.evaluate(self.recipe.goal, StateSnapshot({}, facts=frozenset(state))).satisfied is True

    def goal_status(self, state: set[Fact]) -> dict[str, bool]:
        return {fmt(g): (g in state) for g in self.recipe.goal}

    def stats(self, state: set[Fact], ctx: RuntimeContext) -> dict:
        derived = self.derived_facts(state, ctx)
        return {
            "base_predicate_types": len(self.recipe.base_predicate_types()),
            "base_facts": len(state),
            "derived_facts": len(derived),
            "total_facts": len(state) + len(derived),
        }
