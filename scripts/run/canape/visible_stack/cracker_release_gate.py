"""Use a verified nearby human landing before redundant cracker wrist moves.

A copied native/visible pose proof can skip intermediate transport corrections.
The shared executor still opens the hand, commits the normal human-only landing,
retreats and evaluates the actual State Engine predicates. Robot paths are intact.
"""
from functools import wraps

from cooke.human.human_skills import SkillError, grip, holder

CHECKED_PHASES = frozenset((
    'over the plate', 'tip the slice down', 'centre it over the spot',
    'lower slice by measured height', 'confirm slice centring', 'confirm low slice is still',
))


def wrapped(previous):
    @wraps(previous)
    def lay_slice(scene, item, target_xy, base_z, **kwargs):
        phases = previous(scene, item, target_xy, base_z, **kwargs)
        gate = kwargs.get('release_ready')
        if not (str(getattr(scene, 'actor_label', '')).startswith('person')
                and item.startswith('cracker_') and callable(gate)):
            return phases
        skipped = False

        def verified(h):
            nonlocal skipped
            if skipped:
                scene._base_release_probe = {}
            if gate(h):
                skipped = True
                return True
            return False

        def opening(original):
            def release(h):
                if not skipped:
                    return original(h)
                scene._base_release_probe = {}
                if not gate(h):
                    raise SkillError('verified cracker landing changed before hand opening')
                h._emit('canape_verified_cracker_early_release', item=item,
                        native_visible_support_verified=True,
                        normal_release_assist_required=True)
                return grip(holder(item), 1.0)(h)
            return release

        result = []
        for phase in phases:
            name = phase.get('name')
            if name in CHECKED_PHASES:
                prior = phase.get('until')
                phase = dict(phase, until=lambda h, prior=prior: verified(h)
                             or (prior is not None and bool(prior(h))))
            elif name == 'let go':
                phase = dict(phase, steps=[opening(phase['steps'][0]), *phase['steps'][1:]])
            result.append(phase)
        return result
    return lay_slice
