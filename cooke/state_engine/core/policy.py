"""Selector — answers **"Among valid choices, which should be done now?"**

The selector is intentionally simple.  This PoC is about *representation*, not
about policy quality, so we use a deterministic heuristic rather than an LLM.

Hard invariants:

  * The selector may ONLY return a task id from the engine-provided executable
    set.  It never makes an infeasible action feasible.
  * Human ``instruction`` events (preferences) only re-order *valid* choices.
    Feasibility always wins over preference.

This class is the placeholder where an HRI-aware / LLM policy would later plug
in — same interface: ``select(agent, executable, ...) -> task_id | None``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .predicates import DERIVED_PREDICATES
from .schema import AtomicTask, Recipe


@dataclass
class Preferences:
    """Semantic representation of human instructions (given, not NL-parsed)."""

    preferred_owner: dict[str, str] = field(default_factory=dict)
    requested: list[tuple[str, str]] = field(default_factory=list)
    priority: dict[str, str] = field(default_factory=dict)

    def owner_of(self, task_id: str) -> str | None:
        return self.preferred_owner.get(task_id)

    def is_requested(self, agent: str, task_id: str) -> bool:
        return (agent, task_id) in self.requested

    def priority_of(self, task_id: str) -> str | None:
        return self.priority.get(task_id)

    def ingest_instruction(self, semantic_context: dict,
                           listener: str | None = None) -> list[str]:
        """Fold one instruction's SEMANTIC context into policy preferences.

        ``semantic_context`` is exactly what an EventSpec carries::

            {"requested": [["human", "robot", "ServeRice"]],
             "priority":  {"ServeRice": "high"}}

        Returns a list of human-readable changes (for the trace).  This is the
        only path from an instruction to policy preferences — nothing reads the
        privileged scene.
        """
        changes: list[str] = []
        for req in semantic_context.get("requested", []):
            if len(req) == 3:
                _speaker, agent, task_id = req
            else:
                agent, task_id = req
            if listener is not None and agent != listener:
                continue
            if (agent, task_id) not in self.requested:
                self.requested.append((agent, task_id))
                changes.append(f"requested({agent}, {task_id})")
        for task_id, label in semantic_context.get("priority", {}).items():
            if self.priority.get(task_id) != label:
                self.priority[task_id] = label
                changes.append(f"priority({task_id}, {label})")
        return changes


class BaselineBranchPolicy:
    """Deterministic selector with a few cheap, explainable heuristics.

    Priority (high score wins):
      1. Respect human instructions (requested / preferred_owner).
      2. Prefer tasks that unlock a long background chain (start cooking early).
      3. Prefer longer critical-path foreground tasks.
      4. Stable tie-break by task id.
    """

    PRIORITY_SCORE = {"high": 50, "normal": 0, "low": -30}

    def __init__(self, recipe: Recipe):
        self.recipe = recipe
        self.DERIVED = DERIVED_PREDICATES

    def _support_tasks(self, agent: str, prefs: Preferences) -> set[str]:
        """Tasks on the causal chain that leads to a task requested for ``agent``.

        Requesting ``StartRiceCooker`` should also raise the priority of its
        (transitive) prerequisites — AddWater, LoadRice — so "do the rice first"
        actually pulls the whole rice branch forward.  Computed backward from the
        requested task's preconditions via predicate producers (the recipe is the
        source of truth; no hard-coded branch lists).
        """
        requested = [tid for (a, tid) in prefs.requested if a == agent]
        requested += [tid for tid, label in prefs.priority.items()
                      if label == "high" and tid not in requested]
        known = self.recipe.runtime_tasks()
        requested = [tid for tid in requested if tid in known]
        support: set[str] = set(requested)
        frontier = list(requested)
        seen_facts: set = set()
        while frontier:
            tid = frontier.pop()
            for p in self.recipe.task(tid).pre:
                if p[0] in self.DERIVED or p in seen_facts:
                    continue
                seen_facts.add(p)
                for producer in self.recipe.producers_of(p):
                    if producer not in support:
                        support.add(producer)
                        frontier.append(producer)
        return support

    def _score(self, agent: str, task: AtomicTask, prefs: Preferences,
               support: set[str]) -> tuple:
        pref, _ = self._score_parts(agent, task, prefs, support)
        unlocks_bg = 40 if task.background else 0
        crit = task.duration
        return (pref + unlocks_bg, crit, -_id_rank(self.recipe, task.id))

    def _score_parts(self, agent: str, task: AtomicTask, prefs: Preferences,
                     support: set[str]) -> tuple[int, list[str]]:
        """Preference score + a human-readable breakdown (for the trace)."""
        pref = 0
        why: list[str] = []
        if prefs.is_requested(agent, task.id):
            pref += 100
            why.append(f"human requested {task.id} of {agent} (+100)")
        label = prefs.priority_of(task.id)
        if label in self.PRIORITY_SCORE:
            delta = self.PRIORITY_SCORE[label]
            pref += delta
            why.append(f"semantic priority '{label}' -> {delta:+d}")
        if task.id in support:
            pref += 30
            why.append("prerequisite of a requested/high-priority task (+30)")
        owner = prefs.owner_of(task.id)
        if owner == agent:
            pref += 60
            why.append(f"human assigned {task.id} to {agent} (+60)")
        elif owner is not None and owner != agent:
            pref -= 100
            why.append(f"reserved for {owner} (-100)")
        if task.background:
            why.append(f"starts background {task.background.process} (+40)")
        return pref, why

    def explain(self, agent: str, task_id: str, prefs: Preferences,
                support: set[str]) -> str:
        task = self.recipe.task(task_id)
        _, why = self._score_parts(agent, task, prefs, support)
        if not why:
            return (f"no instruction in effect; longest executable task on the "
                    f"critical path (dur {task.duration})")
        return "; ".join(why)

    def select_with_reason(self, agent: str, executable: list[str],
                           prefs: Preferences | None = None,
                           state: set | None = None,
                           ctx=None) -> tuple[str | None, str]:
        """``select`` plus a textual justification (for the execution trace)."""
        prefs = prefs or Preferences()
        tid = self.select(agent, executable, prefs)
        if tid is None:
            return None, "idle: no executable task"
        support = self._support_tasks(agent, prefs)
        return tid, self.explain(agent, tid, prefs, support)

    def select(self, agent: str, executable: list[str],
               prefs: Preferences | None = None) -> str | None:
        if not executable:
            return None
        prefs = prefs or Preferences()
        support = self._support_tasks(agent, prefs)

        candidates = list(executable)
        reserved_away = [t for t in candidates
                         if (o := prefs.owner_of(t)) is not None and o != agent]
        remaining = [t for t in candidates if t not in reserved_away]
        if remaining:
            candidates = remaining

        best = max(candidates,
                   key=lambda tid: self._score(agent, self.recipe.task(tid),
                                               prefs, support))
        return best


def _id_rank(recipe: Recipe, task_id: str) -> int:
    if task_id in recipe.tie_rank:
        return recipe.tie_rank[task_id]
    for i, tid in enumerate(recipe.tasks.keys()):
        if tid == task_id:
            return i
    return 9999
