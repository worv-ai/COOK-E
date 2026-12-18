"""Let verified human tomato landings bypass redundant low IK corrections.

The shared builder and its path guard are unchanged. A copied-physics check
can skip a correction phase; opening the hand still revalidates and commits
the normal bounded human placement. No robot or State Engine exception.
"""
from functools import wraps

SETTLE_S = .25
CHECKED_PHASES = frozenset((
    'align at release height',
    'refine residual placement error',
    'lower garnish by measured bottom',
))


def wrapped(previous):
    @wraps(previous)
    def bowl_place(scene, item, drop, **kwargs):
        if not (str(getattr(scene, 'actor_label', '')).startswith('person')
                and item.startswith('cherry_tomato_')
                and kwargs.get('bottom_clearance') is not None
                and callable(kwargs.get('release_ready'))):
            return previous(scene, item, drop, **kwargs)
        phases = previous(scene, item, drop, **kwargs)
        gate = kwargs['release_ready']
        result = []
        for phase in phases:
            name = phase.get('name')
            if name == 'align at release height':
                result.append(dict(kind='hold', name='settle held tomato before landing check',
                                   timeout=SETTLE_S, until=gate))
            if name in CHECKED_PHASES:
                prior = phase.get('until')
                phase = dict(phase, until=lambda h, prior=prior: bool(gate(h))
                             or (prior is not None and bool(prior(h))))
            result.append(phase)
        return result
    return bowl_place
