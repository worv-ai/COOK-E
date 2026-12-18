"""Logical instance identity across brief losses of measured plate contact.

Reservations never constitute physical support: callers still look up the
bound base in the current valid-contact set before emitting any predicates.
"""


def retain_bindings(bindings, valid, missing_since, now, grace_s=1.0):
    retained, missing = {}, {}
    for place, name in bindings.items():
        if place not in valid:
            continue
        if name in valid[place]:
            retained[place] = name
            continue
        since = missing_since.get(place, now)
        if now < since:
            since = now
        if now - since < grace_s:
            retained[place] = name
            missing[place] = since
    return retained, missing


def choose_place(free, name, reserved):
    """Logical ID for a newly supported base among ``free`` IDs (in order).

    ``reserved`` maps an ID to the item an in-flight placement was admitted for. That item keeps its ID;
    any other base (for example a partner robot's) takes an unreserved free ID first. Empty ``reserved``
    reproduces the plain first-free choice.
    """
    own = [p for p in free if reserved.get(p) == name]
    return (own or [p for p in free if p not in reserved] or free)[0]
