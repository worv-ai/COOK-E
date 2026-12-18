"""Small geometry helpers for measured human placement (world z is up)."""

import numpy as np


def placement_target(measured, solved, correction, previous):
    """World target compensating IK fit bias without integrating servo lag."""
    target = np.asarray(measured, float) + np.asarray(correction, float)
    if previous is not None:
        target += np.asarray(previous, float) - np.asarray(solved, float)
    return target


def segment_hits_box(start, end, low, high):
    """2D segment / closed AABB slab test, including stationary segments."""
    start, end, low, high = map(lambda x: np.asarray(x, float), (start, end, low, high))
    enter, leave = 0.0, 1.0
    for x, dx, lo, hi in zip(start, end - start, low, high):
        if abs(dx) < 1e-12:
            if not lo <= x <= hi:
                return False
        else:
            a, b = sorted(((lo - x) / dx, (hi - x) / dx))
            enter, leave = max(enter, a), min(leave, b)
            if enter > leave:
                return False
    return True


def plane_correction(rotation, local_size):
    """Shortest world rotation aligning the object's thin-axis normal with up."""
    normal = np.asarray(rotation)[:, int(np.argmin(local_size))].copy()
    if normal[2] < 0:
        normal = -normal
    axis = np.cross(normal, np.array([0.0, 0.0, 1.0]))
    sine = float(np.linalg.norm(axis))
    angle = float(np.arctan2(sine, normal[2]))
    return axis / sine if sine > 1e-9 else np.array([1.0, 0.0, 0.0]), angle


def plane_turn(rotation, local_size, shoulder_out, *, away, upward=False):
    """Align the thin normal vertically; upward requires its positive face, otherwise preserve swing intent."""
    normal = np.asarray(rotation)[:, int(np.argmin(local_size))]
    axis = np.cross(normal, [0.0, 0.0, 1.0])
    sine = float(np.linalg.norm(axis))
    if sine < 1e-9:
        return np.array([1.0, 0.0, 0.0]), float(np.pi if upward and normal[2] < 0 else 0.0)
    axis /= sine
    if upward:
        return axis, float(np.arctan2(sine, normal[2]))
    outward = float(np.cross(axis, [0.0, 0.0, -1.0])[:2] @ np.asarray(shoulder_out)[:2])
    if (outward >= 0.0) == away:
        return axis, float(np.arctan2(sine, normal[2]))
    return -axis, float(np.arctan2(sine, -normal[2]))
