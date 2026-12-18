"""Indexed native-contact queries for human Canapé placements."""

from __future__ import annotations

import numpy as np

from cooke.evaluation import placement

_shared_supported_bodies = placement.supported_bodies


def supported_bodies(model, data, base, centres, *, held=(), contacts=None, require_settled=True, history=None):
    """Delegate to the shared indexed query, including its pose-window contract."""
    return _shared_supported_bodies(model, data, base, centres, held=held, contacts=contacts,
                                    require_settled=require_settled, history=history)


def contacting_food(model, data, plate, food):
    """Vectorize contact selection, then retain the original graph traversal."""
    allowed = set(food) | {plate}
    edges = {}
    roots = model.body_rootid[model.geom_bodyid]
    contacts, ncon = data.contact, data.ncon
    a = roots[contacts.geom1[:ncon]]
    b = roots[contacts.geom2[:ncon]]
    allowed_ids = list(allowed)
    selected = (
        (contacts.dist[:ncon] <= 0)
        & (a != b)
        & np.isin(a, allowed_ids)
        & np.isin(b, allowed_ids)
    )
    for first, second in zip(a[selected].tolist(), b[selected].tolist()):
        edges.setdefault(first, set()).add(second)
        edges.setdefault(second, set()).add(first)
    found, pending = {plate}, [plate]
    while pending:
        for body in edges.get(pending.pop(), set()) - found:
            found.add(body)
            pending.append(body)
    return found - {plate}
