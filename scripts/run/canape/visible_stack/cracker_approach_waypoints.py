"""Short human cracker approach commands, retaining the shared IK/path guard.

A distant final command can be refused before any movement even when its
planned endpoint misses by only a few centimetres. Approach by bounded half
steps, then use the existing verified near-landing or ordinary wrist descent.
No body, hand, food pose, contact mask or success predicate is written here.
"""
from functools import wraps

import numpy as np
from cooke.human.human_skills import SkillError

STEP_CAP_M = .080
FRACTION = .5
MAX_STEPS = 12
ARRIVAL_M = .030
STALL_SHARE = 0.5
HOVER_REDUCTION_M = .030
AXES = ('x', 'y', 'z')


def wrapped(previous):
    @wraps(previous)
    def lay_slice(scene, item, target_xy, base_z, **kwargs):
        phases = previous(scene, item, target_xy, base_z, **kwargs)
        if not (str(getattr(scene, 'actor_label', '')).startswith('person')
                and item.startswith('cracker_') and callable(kwargs.get('release_ready'))):
            return phases
        result = []
        for phase in phases:
            if phase.get('name') != 'over the plate':
                result.append(phase)
                continue
            if len(phase.get('steps', ())) != 1:
                raise SkillError('expected the standard single cracker approach command')
            original = phase['steps'][0]
            prior = phase.get('until')

            def points(h, original=original):
                targets = original(h)
                rows = []
                for side, axes in targets.items():
                    goal = np.array([axes[k] for k in AXES], dtype=float)
                    goal[2] -= HOVER_REDUCTION_M
                    here = np.asarray(h.frame.point(h.measured_pinch(side)), dtype=float)
                    if not np.isfinite(goal).all() or not np.isfinite(here).all():
                        raise SkillError('cracker approach has no finite measured hand target')
                    rows.append((side, axes, here, goal))
                return rows

            def arrived(h, prior=prior, points=points):
                if prior is not None and prior(h):
                    return True
                rows = points(h)
                return bool(rows) and all(np.linalg.norm(goal-here) <= ARRIVAL_M
                                          for _, _, here, goal in rows)

            last = {}

            def approach(h, points=points, last=last):
                targets, stalled = {}, False
                for side, axes, here, goal in points(h):
                    delta = goal-here
                    length = float(np.linalg.norm(delta))
                    amount = min(FRACTION, STEP_CAP_M/length) if length else 0.
                    if side in last and last[side][0] - length < STALL_SHARE*last[side][1]:
                        amount, stalled = 1., True
                    last[side] = (length, amount*length)
                    point = here + amount*delta
                    targets[side] = dict(axes, **dict(zip(AXES, map(float, point))))
                h._emit('canape_cracker_approach_waypoint', item=item,
                        step_cap_m=STEP_CAP_M, fraction=FRACTION,
                        stalled_to_target=stalled,
                        shared_IK_and_fixture_checks_unchanged=True)
                return targets

            result.append(dict(phase, steps=[approach for _ in range(MAX_STEPS)],
                               until=arrived, required=True))
        return result
    return lay_slice
