"""Bounded local correction of an event-free joint trajectory."""

import time

import numpy as np
from scipy.optimize import minimize

from cooke.runtime import wall_clock

def repair_path(
    points,
    movable,
    limits,
    resolution,
    collision,
    distance,
    max_step,
    *,
    budget_s=30.0,
    clearance_m=0.008,
    correction_rad=0.3,
    max_restarts=8,
):
    """Keep endpoints and correct only the supplied arm joints.

    ``collision(q)`` returns (geometry1, geometry2, gap, limit), or None.
    ``distance(q, geometry1, geometry2)`` uses the same scene and geometry.
    Contacts, joint bounds and per-frame speed limits remain hard constraints.
    Insert intermediate frames when correction would exceed the original speed.
    A local search failure is not evidence that no other route exists.
    """
    started = time.perf_counter()
    original = np.asarray(points, dtype=float)
    movable = np.asarray(movable, dtype=int)
    phase = np.linspace(0.0, 1.0, len(original))
    basis = np.maximum(1.0 - np.abs(phase[:, None] - np.array([0.25, 0.5, 0.75])) / 0.25, 0.0)
    basis = basis[:, np.any(basis > 0, axis=0)]
    controls = basis.shape[1]
    offset = np.zeros(controls * len(movable))
    constraints = {}
    iterations = 0
    restarts = 0
    random = np.random.default_rng(0)

    def finish(status, corrected=None):
        return corrected, dict(
            status=status,
            wall_s=time.perf_counter() - started,
            iterations=iterations,
            restarts=restarts,
            constraints=len(constraints),
            budget_s=budget_s,
            clearance_m=clearance_m,
            correction_rad=correction_rad,
            max_offset_rad=float(np.max(np.abs(offset), initial=0.0)),
        )

    if len(original) < 3 or not len(movable):
        return finish("no_movable_segment")
    if collision(original[-1]) is not None:
        return finish("endpoint_blocked")
    lo, hi = np.asarray(limits).T
    lower = np.concatenate(
        [
            np.maximum(-correction_rad, np.max(lo - original[basis[:, k] > 0][:, movable], axis=0))
            for k in range(controls)
        ]
    )
    upper = np.concatenate(
        [
            np.minimum(correction_rad, np.min(hi - original[basis[:, k] > 0][:, movable], axis=0))
            for k in range(controls)
        ]
    )
    if np.any(lower > upper):
        return finish("joint_bounds")
    delta = np.diff(original[:, movable], axis=0)
    speed = np.maximum(np.abs(delta), np.asarray(max_step))

    while not wall_clock.expired("motion_path", time.perf_counter() - started, budget_s):
        candidate = original.copy()
        candidate[:, movable] += basis @ offset.reshape(controls, -1)
        blocked = []
        for index, point in enumerate(candidate[1:], 1):
            if wall_clock.expired("motion_path", time.perf_counter() - started, budget_s):
                return finish("budget_exhausted")
            hit = collision(point)
            if hit is not None:
                blocked.append((hit[2] - hit[3], index - 1, 1.0, hit))
        if blocked:
            _, segment, fraction, hit = min(blocked, key=lambda row: row[0])
        else:
            hit = None
            for segment, (first, second) in enumerate(zip(candidate, candidate[1:])):
                count = max(1, int(np.ceil(np.max(np.abs(second - first) / resolution))))
                for fraction in np.linspace(0.0, 1.0, count + 1)[1:]:
                    if wall_clock.expired("motion_path", time.perf_counter() - started, budget_s):
                        return finish("budget_exhausted")
                    hit = collision(first + fraction * (second - first))
                    if hit is not None:
                        break
                if hit is not None:
                    break
            if hit is None:
                timed = [candidate[0]]
                for index, (first, second) in enumerate(zip(candidate, candidate[1:])):
                    ratio = np.abs(second[movable] - first[movable]) / np.maximum(speed[index], 1e-12)
                    count = max(1, int(np.ceil(float(np.max(ratio)) - 1e-9)))
                    timed.extend(first + u * (second - first) for u in np.linspace(0.0, 1.0, count + 1)[1:-1])
                    timed.append(second.copy())
                corrected, report = finish("corrected", np.asarray(timed))
                report.update(source_frames=len(original) - 1, corrected_frames=len(timed) - 1)
                return corrected, report
        g1, g2, _, limit = hit
        weights = (1 - fraction) * basis[segment] + fraction * basis[segment + 1]
        if weights.sum() < 1e-4:
            return finish("endpoint_blocked")
        constraints[(segment, float(fraction), g1, g2)] = limit + clearance_m
        gradients, thresholds = [], []
        for (segment, fraction, g1, g2), desired in constraints.items():
            point = (1 - fraction) * original[segment] + fraction * original[segment + 1]
            weights = (1 - fraction) * basis[segment] + fraction * basis[segment + 1]
            point[movable] += weights @ offset.reshape(controls, -1)
            value = distance(point, g1, g2)
            gradient = np.zeros(len(movable))
            for column, joint in enumerate(movable):
                if wall_clock.expired("motion_path", time.perf_counter() - started, budget_s):
                    return finish("budget_exhausted")
                shifted = point.copy()
                shifted[joint] += 0.0001
                gradient[column] = (distance(shifted, g1, g2) - value) / 0.0001
            gradient = np.outer(weights, gradient).ravel()
            gradients.append(gradient)
            thresholds.append(desired - value + gradient @ offset)
        anchor = offset.copy()
        matrix, target = np.asarray(gradients), np.asarray(thresholds)

        def objective(x):
            deficit = np.maximum(target - matrix @ x, 0.0)
            value = 0.5 * float((x - anchor) @ (x - anchor)) + 1e4 * float(deficit @ deficit)
            gradient = x - anchor - 2e4 * matrix.T @ deficit
            return value, gradient

        fit = minimize(
            objective,
            anchor,
            jac=True,
            bounds=list(zip(lower, upper)),
            method="L-BFGS-B",
            options=dict(maxiter=80, ftol=1e-12),
        )
        iterations += 1
        if not np.all(np.isfinite(fit.x)):
            return finish("invalid_search_result")
        if np.max(np.abs(fit.x - anchor)) < 1e-7:
            if restarts >= max_restarts:
                return finish("local_constraints_infeasible")
            restarts += 1
            bend = random.uniform(-correction_rad, correction_rad, len(movable))
            offset = np.clip(np.tile(bend, controls), lower, upper)
            constraints.clear()
            continue
        offset = fit.x
    return finish("budget_exhausted")
