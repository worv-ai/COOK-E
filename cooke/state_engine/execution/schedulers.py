"""Scheduling decision layer.

This module is the *seam* between two responsibilities:

    engine   -> "what is executable?"          (feasibility)
    policy   -> "which valid task to pick?"     (preference)

``assign_idle_agents`` combines them for one decision tick and additionally
enforces that two agents cannot reserve the same resource in the same tick
(resource non-conflict).  It is deliberately greedy — optimal scheduling
(CP-SAT / MILP) is explicitly out of scope for this PoC.

Nothing here advances time; that is ``temporal_sim``'s job.
"""

from __future__ import annotations

from ..core.engine import RuntimeContext, StateEngine
from ..core.policy import BaselineBranchPolicy, Preferences
from ..core.predicates import Fact
from ..core.schema import Recipe


def assign_idle_agents(
    engine: StateEngine,
    policy: BaselineBranchPolicy,
    recipe: Recipe,
    state: set[Fact],
    agents: list[str],
    busy_agents: set[str],
    occupied_resources: set[str],
    prefs: Preferences,
    in_flight: set[str] | None = None,
) -> tuple[dict[str, str], dict[str, dict]]:
    """Pick at most one task per idle agent for this tick.

    Returns ``(chosen, display)`` where ``chosen`` maps agent -> task_id and
    ``display`` maps agent -> {"executable": [...], "chosen": task_id|None} for
    tracing.  Resources reserved by an earlier agent this tick are invisible to
    later agents (no two agents share a resource simultaneously).  ``in_flight``
    task ids (already being executed by a busy agent) are excluded so the same
    unique task instance is never started twice concurrently.
    """
    selectors = {a: (lambda ag, offer, pf, st, cx:
                     (policy.select(ag, offer, pf), "")) for a in agents}
    return assign_idle_agents_ex(engine, recipe, state, agents, busy_agents,
                                 occupied_resources, prefs, selectors,
                                 in_flight)


def assign_idle_agents_ex(
    engine: StateEngine,
    recipe: Recipe,
    state: set[Fact],
    agents: list[str],
    busy_agents: set[str],
    occupied_resources: set[str],
    prefs: Preferences,
    selectors: dict,
    in_flight: set[str] | None = None,
    belief_states: dict | None = None,
) -> tuple[dict[str, str], dict[str, dict]]:
    """Per-agent-policy variant of :func:`assign_idle_agents`.

    ``selectors`` maps agent -> ``f(agent, offer, prefs, view, ctx)`` returning
    ``(task_id | None, reason)``.  This is what lets the Human run a different
    (helpful) policy from the Robot while both still choose strictly from the
    engine's executable set.

    ``belief_states`` maps agent -> the fact set that agent actually believes.
    When given, feasibility is evaluated **on the agent's own belief**, not on
    the privileged runtime state — an agent can only choose an action it has
    reason to think is executable.  The privileged set is still computed, but
    only for the trace, so the gap between the two is visible.  Omit the
    argument to keep the fully-observable behaviour.
    """
    chosen: dict[str, str] = {}
    display: dict[str, dict] = {}
    busy = set(busy_agents)
    occ = set(occupied_resources)
    taken: set[str] = set(in_flight or set())

    for agent in agents:
        if agent in busy:
            continue
        ctx = RuntimeContext(agents=agents, busy_agents=busy,
                             occupied_resources=occ)
        view = (belief_states or {}).get(agent)
        if view is None:
            view = state
        execset = engine.executable(agent, view, ctx)
        offer = [t for t in execset if t not in taken]
        tid, reason = selectors[agent](agent, offer, prefs, view, ctx)
        display[agent] = {"executable": execset, "offered": offer,
                          "chosen": tid, "reason": reason}
        if belief_states is not None:
            display[agent]["privileged_executable"] = engine.executable(
                agent, state, ctx)
        if tid is not None:
            task = recipe.task(tid)
            chosen[agent] = tid
            taken.add(tid)
            busy.add(agent)
            busy |= set(task.required_agents())
            occ |= set(task.resources)
    return chosen, display
