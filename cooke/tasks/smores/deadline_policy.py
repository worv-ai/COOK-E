"""Deadline admission and candidate priority for the Grill s'mores tasks (pure Python, no MuJoCo).

* Every heated item falls at dose ``fall_s`` (thermal.yaml; 70). Its deadline is ``now + (fall_s - dose) / rate``.
* Retrievals are assigned serially per actor in earliest-deadline order (item id, then actor id break ties). An
  actor is free after its current committed chain; after a retrieval it is busy until the retrieved skewer is put
  down (assembly / discard) before it can retrieve again. A candidate is admitted only if every heated item keeps
  ``margin_s`` (10 s, a policy safety margin, not a success threshold) between projected exit and deadline.
* The chain estimate per atomic is a public configuration (runtime.yaml ``admission_s``), refined by the actor's
  own observed durations.
* No makespan optimisation: the first admissible candidate in the authored priority order wins.

Task 2 extends :class:`ActorPlan` with hold intervals (``busy_until``) and adds candidate kinds through
``priority`` without changing this solver.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

PRIORITY = ("urgent_retrieval", "finish_held_chain", "ready_top", "base_preparation", "take_loaded")


@dataclass(frozen=True)
class HeatedItem:
    item: str
    dose: float
    rate: float
    assigned: str | None = None
    assigned_exit_s: float | None = None
    retrievers: tuple | None = None


@dataclass
class ActorPlan:
    actor: str
    free_at: float
    can_retrieve: bool = True
    note: str = ""


@dataclass
class Projection:
    ok: bool
    rows: list = field(default_factory=list)
    reason: str = ""


def deadline(now: float, dose: float, rate: float, fall_s: float) -> float:
    return now + max(0.0, fall_s - dose) / rate if rate > 0 else float("inf")


def project(now: float, items: Iterable[HeatedItem], actors: Iterable[ActorPlan], *, fall_s: float,
            remove_exit_s: Mapping[str, float], after_remove_s: Mapping[str, float], margin_s: float) -> Projection:
    """Assign retrievals serially (EDF) and report the slack of every heated item."""
    pool = {a.actor: a.free_at for a in actors if a.can_retrieve}
    rows, ok = [], True
    if not pool and any(i.rate > 0 for i in items):
        return Projection(False, [], "no actor can retrieve")
    ordered = sorted(items, key=lambda i: (deadline(now, i.dose, i.rate, fall_s), i.item))
    for it in ordered:
        if it.rate <= 0:
            continue
        due = deadline(now, it.dose, it.rate, fall_s)
        if it.assigned is not None and it.assigned_exit_s is not None:
            exit_s, who = float(it.assigned_exit_s), it.assigned
        else:
            able = [a for a in pool if it.retrievers is None or a in it.retrievers]
            if not able:
                rows.append(dict(item=it.item, deadline_s=due, retriever=None, projected_exit_s=None, slack_s=None))
                ok = False
                continue
            who = min(able, key=lambda a: (pool[a] + remove_exit_s[a], a))
            exit_s = pool[who] + remove_exit_s[who]
            pool[who] = exit_s + after_remove_s[who]
        slack = due - exit_s
        rows.append(dict(item=it.item, deadline_s=due, retriever=who, projected_exit_s=exit_s, slack_s=slack))
        if slack < margin_s:
            ok = False
    return Projection(ok, rows, "" if ok else "retrieval margin violated")


def admit(now: float, actor: str, commit_s: float, items: Iterable[HeatedItem], actors: Iterable[ActorPlan], *,
          fall_s: float, remove_exit_s: Mapping[str, float], after_remove_s: Mapping[str, float], margin_s: float,
          new_item: HeatedItem | None = None, new_item_entry_s: float | None = None) -> Projection:
    """Would ``actor`` committing ``commit_s`` more seconds keep every deadline's margin?

    ``new_item``/``new_item_entry_s``: a candidate that starts a new roast (Take->Rack) adds an item that enters the
    heat no earlier than ``new_item_entry_s`` (conservative: its deadline is entry + fall_s).
    """
    plans = []
    for a in actors:
        free = max(a.free_at, now + commit_s) if a.actor == actor else a.free_at
        plans.append(ActorPlan(a.actor, free, a.can_retrieve, a.note))
    items = list(items)
    if new_item is not None:
        entry = now if new_item_entry_s is None else new_item_entry_s
        items.append(HeatedItem(new_item.item, -(entry - now), 1.0, retrievers=new_item.retrievers))
    return project(now, items, plans, fall_s=fall_s, remove_exit_s=remove_exit_s, after_remove_s=after_remove_s,
                   margin_s=margin_s)


def urgent(now: float, item: HeatedItem, retriever_free_at: float, remove_exit_s: float, *, fall_s: float,
           margin_s: float, slack_s: float = 2.0) -> bool:
    """True when this retrieval must start now to keep the margin (no later decision tick would)."""
    due = deadline(now, item.dose, item.rate, fall_s)
    return due - (max(now, retriever_free_at) + remove_exit_s) < margin_s + slack_s


def rank(kind: str, priority: Iterable[str] = PRIORITY) -> int:
    order = tuple(priority)
    return order.index(kind) if kind in order else len(order)
