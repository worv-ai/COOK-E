"""Small authored Human recovery motions, expressed in world metres.

These waypoints are commands, not a geometry or task-success certificate.
Callers retain ordinary grasp, native motion checks and release witnesses.
"""
import numpy as np


def own_side_direction(start, base):
    direction = np.asarray(base, float)-np.asarray(start, float)
    direction[2] = 0.
    length = float(np.linalg.norm(direction))
    return direction/length if length > 1e-9 else np.array([1., 0., 0.])


def departure(start, goal, direction, *, withdraw_m=0., withdraw_first=False,
              slight_lift_m=.025, carry_clear_m=.08):
    """Slight lift, optional own-side withdrawal, then carry height.

    Under a heater the horizontal withdrawal is deliberately first. Body
    repositioning belongs after this prefix, before the lateral carry.
    """
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    direction = np.asarray(direction, float).copy()
    direction[2] = 0.
    length = float(np.linalg.norm(direction))
    if withdraw_m and length < 1e-9:
        raise ValueError("withdrawal needs an own-side direction")
    direction /= max(length, 1e-9)
    if not (0. <= withdraw_m <= .30 and 0. < slight_lift_m <= .08
            and 0. < carry_clear_m <= .20):
        raise ValueError("recovery departure exceeds the authored small-motion bounds")
    raised = start+np.array([0., 0., slight_lift_m])
    withdrawn = start+direction*withdraw_m
    prefix = []
    if withdraw_first and withdraw_m:
        prefix.append((withdrawn.copy(), True))
        raised = withdrawn+np.array([0., 0., slight_lift_m])
    prefix.append((raised.copy(), False))
    if withdraw_m and not withdraw_first:
        raised += direction*withdraw_m
        prefix.append((raised.copy(), True))
    height = max(float(raised[2]), float(goal[2])+carry_clear_m)
    raised[2] = height
    if np.linalg.norm(raised-prefix[-1][0]) > .002:
        prefix.append((raised.copy(), False))
    return prefix, np.r_[goal[:2], height]


def heater_withdrawal(zone, points, direction, margin=.025):
    """Horizontal distance to leave the heater footprint before any lift.

    Only points below the top of the measured heated box count. This is an
    ordering hint; fixture collisions remain checked by the native caller.
    """
    rotation = np.asarray(zone.rot, float)
    half = np.asarray(zone.half, float)
    vector = rotation.T@np.asarray(direction, float)
    distance = 0.
    for point in points:
        local = np.asarray(zone.local(point), float)
        if local[2] > half[2]+margin or np.any(np.abs(local[:2]) > half[:2]+margin):
            continue
        exits = [(half[k]+margin-np.sign(vector[k])*local[k])/abs(vector[k])
                 for k in (0, 1) if abs(vector[k]) > 1e-8]
        if exits:
            distance = max(distance, min(exits))
    return max(0., float(distance))


def heater_exit(zone, points, margin=.025):
    """Shortest horizontal way out of the measured heater footprint.

    Returns ``(distance_m, world_direction)`` along one of the zone's own
    horizontal axes (either sign) after which every payload point below the
    heated top is ``margin`` outside the footprint, or None when no point is
    in it. A heater hood can reach toward the body, so the own-side direction
    is not always the way out (in an H+R run a rod drawn off the rack stopped
    just in front of the hood; every own-side departure swept the hood).
    Like ``heater_withdrawal`` this is an ordering hint; the native preview
    still checks the whole route.
    """
    rotation = np.asarray(zone.rot, float)
    half = np.asarray(zone.half, float)
    local = [np.asarray(zone.local(point), float) for point in points]
    below = [q for q in local if q[2] <= half[2]+margin]
    if not any(np.all(np.abs(q[:2]) <= half[:2]+margin) for q in below):
        return None
    best = None
    for k in (0, 1):
        other = 1-k
        relevant = [q for q in below if abs(q[other]) <= half[other]+margin]
        for sign in (-1., 1.):
            direction = rotation[:, k]*sign
            direction[2] = 0.
            length = float(np.linalg.norm(direction))
            if length < 1e-6:
                continue
            direction /= length
            along = abs(float((rotation.T@direction)[k]))
            if along < 1e-6:
                continue
            distance = max([max(0., half[k]+margin-sign*q[k])/along for q in relevant] or [0.])
            if best is None or distance < best[0]:
                best = (float(distance), direction)
    return best
