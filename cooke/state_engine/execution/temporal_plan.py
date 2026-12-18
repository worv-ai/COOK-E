"""Minimum-makespan scheduling with actor and timed workspace reservations.

The result is optimal for the supplied durations, dependencies and occupied
intervals. Execution must still validate live state and geometry; this solver
does not establish physical feasibility or a global physical lower bound.
"""

from dataclasses import dataclass, field
from itertools import combinations
import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


@dataclass(frozen=True)
class PlanTask:
    id: str
    duration: float
    actors: tuple[str, ...] = ()
    after: dict[str, float] = field(default_factory=dict)
    resources: dict[str, tuple[float, float]] = field(default_factory=dict)
    earliest: float = 0.0


def minimum_schedule(tasks: list[PlanTask], *, time_limit=10.0) -> dict:
    """Jointly assign actors, order resource use and minimize final completion."""
    if not tasks or len({t.id for t in tasks}) != len(tasks):
        raise ValueError("tasks must be nonempty with unique ids")
    by_id = {t.id: t for t in tasks}
    for t in tasks:
        if not math.isfinite(t.duration) or t.duration <= 0 or not math.isfinite(t.earliest) or t.earliest < 0:
            raise ValueError(f"invalid task time: {t.id}")
        if len(set(t.actors)) != len(t.actors) or any(p not in by_id for p in t.after):
            raise ValueError(f"invalid actor/dependency: {t.id}")
        if any(not 0 <= offset <= t.duration for offset in t.after.values()):
            raise ValueError(f"dependency offset lies outside task: {t.id}")
        for begin, end in t.resources.values():
            if not 0 <= begin < end <= t.duration:
                raise ValueError(f"resource interval lies outside task: {t.id}")
    horizon = max(t.earliest for t in tasks) + sum(t.duration for t in tasks)
    lower, upper, integer, objective = [], [], [], []

    def variable(lo=0.0, hi=horizon, binary=False, cost=0.0):
        index = len(lower)
        lower.append(lo)
        upper.append(1.0 if binary else hi)
        integer.append(int(binary))
        objective.append(cost)
        return index

    starts = {t.id: variable(lo=t.earliest) for t in tasks}
    finish = variable(cost=1.0)
    owners = {(t.id, a): variable(binary=True) for t in tasks for a in t.actors}
    rows, lb, ub = [], [], []

    def constrain(coefficients, low=-np.inf, high=np.inf):
        rows.append(coefficients)
        lb.append(low)
        ub.append(high)

    for t in tasks:
        constrain({finish: 1, starts[t.id]: -1}, low=t.duration)
        if t.actors:
            constrain({owners[t.id, a]: 1 for a in t.actors}, low=1, high=1)
        for p, offset in t.after.items():
            constrain({starts[t.id]: 1, starts[p]: -1}, low=by_id[p].duration - offset)
    for first, second in combinations(tasks, 2):
        shared_actors = set(first.actors) & set(second.actors)
        shared_resources = set(first.resources) & set(second.resources)
        i, j = starts[first.id], starts[second.id]
        for resource in sorted(shared_resources):
            a, b = first.resources[resource], second.resources[resource]
            order = variable(binary=True)
            constrain({i: 1, j: -1, order: horizon}, high=horizon + b[0] - a[1])
            constrain({j: 1, i: -1, order: -horizon}, high=a[0] - b[1])
        if shared_actors:
            order = variable(binary=True)
            for actor in sorted(shared_actors):
                x, y = owners[first.id, actor], owners[second.id, actor]
                constrain({i: 1, j: -1, x: horizon, y: horizon, order: horizon}, high=3 * horizon - first.duration)
                constrain({j: 1, i: -1, x: horizon, y: horizon, order: -horizon}, high=2 * horizon - second.duration)
    row, col, data = [], [], []
    for k, coefficients in enumerate(rows):
        for v, coefficient in coefficients.items():
            row.append(k)
            col.append(v)
            data.append(coefficient)
    matrix = coo_matrix((data, (row, col)), shape=(len(rows), len(lower))).tocsc()
    result = milp(
        np.asarray(objective),
        integrality=np.asarray(integer),
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(matrix, lb, ub),
        options={"time_limit": time_limit, "mip_rel_gap": 0.0},
    )
    if result.x is None:
        raise ValueError(f"no feasible schedule: {result.message}")
    bound = getattr(result, "mip_dual_bound", None)
    gap = getattr(result, "mip_gap", None)
    primary_optimal = result.status == 0
    makespan = float(result.fun)
    earliest_optimal = False
    if primary_optimal:
        bound = makespan if bound is None else bound
        gap = 0.0 if gap is None else gap
        upper[finish] = makespan + 1e-7
        early_objective = np.zeros(len(lower))
        for index in starts.values():
            early_objective[index] = 1.0
        early = milp(
            early_objective,
            integrality=np.asarray(integer),
            bounds=Bounds(lower, upper),
            constraints=LinearConstraint(matrix, lb, ub),
            options={"time_limit": time_limit, "mip_rel_gap": 0.0},
        )
        if early.x is not None:
            result = early
            earliest_optimal = early.status == 0
    return dict(
        optimal=primary_optimal,
        earliest_optimal=earliest_optimal,
        makespan_s=makespan,
        lower_bound_s=None if bound is None else float(bound),
        gap=None if gap is None else float(gap),
        tasks=sorted(
            [
                dict(
                    id=t.id,
                    actor=next((a for a in t.actors if result.x[owners[t.id, a]] > 0.5), None),
                    start_s=float(result.x[starts[t.id]]),
                    end_s=float(result.x[starts[t.id]] + t.duration),
                )
                for t in tasks
            ],
            key=lambda r: (r["start_s"], r["id"]),
        ),
    )
