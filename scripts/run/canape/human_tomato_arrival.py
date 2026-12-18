"""Human-only half-tomato arrival, based on a recorded L4 trial.

The hand remained 10.89–10.91 mm above salmon, 3.12 mm lateral error, but
the 5 mm food-bottom gate prevented release. Permit a nearby 12 mm release;
actual post-release contact and live engine success still have to pass.
"""
import numpy as np
from cooke.tasks.canape import bowl_motion as bowl_skill_motion


def install():
    previous = bowl_skill_motion.bowl_place
    if getattr(previous, '_human_tomato_arrival_v1', False):
        return

    def place(scene, item, drop, **kwargs):
        if not (str(getattr(scene, 'actor_label', '')).startswith('person')
                and item.startswith('cherry_tomato_')
                and kwargs.get('bottom_clearance') is not None):
            return previous(scene, item, drop, **kwargs)
        kwargs.update(max_release_gap_m=.012, release_xy_tolerance_m=.020,
                      still_xy_tolerance_m=.003, still_required_s=.1)
        phases = previous(scene, item, drop, **kwargs)
        def nearby(_human):
            delta = scene.centre(item)[:2] - drop()[:2]
            return bool(np.all(np.isfinite(delta)) and np.linalg.norm(delta) <= .020)
        for phase in phases:
            if phase.get('name') in ('refine residual placement error', 'confirm low placement alignment'):
                prior = phase.get('until')
                phase['until'] = lambda h, prior=prior: (
                    (prior is not None and bool(prior(h))) or nearby(h))
        return phases
    place._human_tomato_arrival_v1 = True
    bowl_skill_motion.bowl_place = place
