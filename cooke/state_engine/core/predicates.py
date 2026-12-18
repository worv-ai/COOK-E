"""The predicate vocabulary — the one place facts are defined and parsed.

Everything else in the PoC (engine, scene tracker, observation model,
perturbation templates) reasons about *facts*, so the representation and the
small vocabulary of predicate families live here rather than being restated in
each module.  ``LOCATION_PREDS`` in particular used to be duplicated in four
files; adding a spatial predicate now means editing exactly one line.

A grounded fact is a plain tuple of strings::

    on(onion, cutting_board)   ->   ("on", "onion", "cutting_board")
    cooked(rice)               ->   ("cooked", "rice")

Facts are deliberately *grounded* (no free variables).  Scenarios are manually
authored, so every atomic task references concrete objects.  That avoids a
unification engine and keeps the symbolic state small and inspectable.
"""

from __future__ import annotations

import re
from typing import Iterable

Fact = tuple

LOCATION_PREDS = ("at", "on", "in")

DERIVED_PREDICATES = {"available", "available_to", "free"}

_PRED_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\((.*)\))?\s*$")


def parse_pred(text: str) -> Fact:
    """Parse ``name(a, b)`` or ``name`` into a tuple ``(name, a, b)``."""
    m = _PRED_RE.match(text)
    if not m:
        raise ValueError(f"cannot parse predicate: {text!r}")
    name, args = m.group(1), m.group(2)
    if not args or not args.strip():
        return (name,)
    parts = [p.strip() for p in args.split(",")]
    return (name, *parts)


def fmt(fact: Fact) -> str:
    """Format a fact tuple back to ``name(a, b)`` form."""
    if len(fact) == 1:
        return fact[0]
    return f"{fact[0]}({', '.join(fact[1:])})"


def parse_preds(items: Iterable[str] | None) -> list[Fact]:
    return [parse_pred(x) for x in (items or [])]


def is_location_fact(fact: Fact) -> bool:
    return fact[0] in LOCATION_PREDS and len(fact) >= 3


def placed_object(fact: Fact) -> str | None:
    """The object a location/holding fact places, or ``None``."""
    if is_location_fact(fact):
        return fact[1]
    if fact[0] == "holding" and len(fact) >= 3:
        return fact[2]
    return None


def location_facts_of(obj: str, facts: Iterable[Fact]) -> set:
    """Every fact in ``facts`` that says where ``obj`` is."""
    return {f for f in facts if placed_object(f) == obj}


def objects_in(facts: Iterable[Fact]) -> set:
    """Every argument mentioned by ``facts`` (predicate names excluded)."""
    out: set = set()
    for f in facts:
        out.update(f[1:])
    return out


def expand_conditions(rows, bindings):
    out = []
    for row in rows:
        if isinstance(row, str):
            out.append(row.format_map(bindings))
        else:
            out.extend(expand_conditions(row.get("then" if bindings[row["when"]] else "else", []), bindings))
    return out
