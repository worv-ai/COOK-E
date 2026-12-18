"""Per-task adapters of the paper metrics (one module per task)."""

from __future__ import annotations

from . import canape, cleanup, fruit, sandwich, smores

ADAPTERS = {m.ADAPTER.name: m.ADAPTER for m in (sandwich, canape, fruit, smores, cleanup)}
ALIASES = {"fruit": "fruit-skewer", "fruit_skewer": "fruit-skewer", "canape_3x2_v3": "canape"}


def adapter(task):
    """The adapter of a task (``sandwich``, ``canape``, ``fruit-skewer``, ``smores``, ``cleanup``)."""
    name = ALIASES.get(task, task)
    if name not in ADAPTERS:
        raise LookupError(f"no metric adapter for task {task!r} (known: {', '.join(ADAPTERS)})")
    return ADAPTERS[name]
