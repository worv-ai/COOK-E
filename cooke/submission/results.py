"""The result of a submission by the "3b" rule (configs/benchmark/references.yaml, evaluation/references.py).

Per mode and task, each metric is the mean of that cell's rollouts (``cell_mean``: a rollout without a value is left
out, and the cell says how many it used); per mode, each metric over the tasks is the mean of the five task cells
(``task_mean``: None when a task has no value or the run did not cover every task). The episode completion D is
k / n (field ``success``).
"""

from __future__ import annotations

from cooke.evaluation.references import cell_mean, load, task_mean
from cooke.submission.common import repo_root

RULE = "3b: per mode and task the mean of the rollouts (cell_mean), then the mean over the tasks (task_mean)"
ROW_KEYS = (
    "attempt_id",
    "task",
    "mode",
    "rollout",
    "seed",
    "status",
    "S",
    "B",
    "W",
    "W_blocked",
    "W_waiting",
    "W_fixing",
    "C",
    "R",
    "AUC",
    "success",
    "end_s",
    "H_s",
    "A_H_s",
    "horizon_s",
    "limit_s",
    "error",
    "robot_timing",
    "states",
)
COMPARED = (
    "attempt_id", "task", "mode", "rollout", "seed", "end_s", "H_s", "A_H_s", "horizon_s", "limit_s", "error",
    "status",
    "S",
    "B",
    "W",
    "W_blocked",
    "W_waiting",
    "W_fixing",
    "C",
    "R",
    "AUC",
    "success",
    "robot_timing",
    "states",
)


def aggregate(rows: list[dict], metrics, modes, root=None) -> dict:
    """{rule, modes: {mode: {tasks: {task: {S, B, W, C, n, success}}, overall: {...}}}} from the counted rows."""
    tasks = list(load((root or repo_root()) / "configs/benchmark/references.yaml")["tasks"])
    out = {}
    for mode in modes:
        cells = {}
        for task in tasks:
            here = [r for r in rows if r["task"] == task and r["mode"] == mode]
            if not here:
                continue
            cell = {m: cell_mean(r.get(m) for r in here) for m in metrics}
            cell["n"] = {m: sum(r.get(m) is not None for r in here) for m in metrics}
            cell["rollouts"] = len(here)
            flags = [r.get("success") for r in here if isinstance(r.get("success"), bool)]
            cell["success"] = dict(k=sum(flags), n=len(flags))
            cells[task] = cell
        if not cells:
            continue
        complete = set(cells) == set(tasks)
        overall = {m: task_mean({t: cells[t][m] for t in tasks}) if complete else None for m in metrics}
        overall["tasks"] = len(cells)
        overall["success"] = dict(
            k=sum(c["success"]["k"] for c in cells.values()), n=sum(c["success"]["n"] for c in cells.values())
        )
        if not complete:
            overall["note"] = f"not every task ran ({len(cells)} of {len(tasks)}): no mean over the tasks"
        out[mode] = dict(tasks=cells, overall=overall)
    return dict(rule=RULE, metrics=list(metrics), modes=out)


def claimed_row(row: dict) -> dict:
    return {k: row.get(k) for k in ROW_KEYS}


def same(a, b, tolerance: float) -> bool:
    """Equal values; numbers within ``tolerance`` (0: bit-identical floats)."""
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return a == b and type(a) is type(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b if tolerance == 0 else abs(float(a) - float(b)) <= tolerance
    return a == b


def compare(claimed, recomputed, tolerance: float, path: str = "") -> list[str]:
    """The differences between two JSON values (dicts by key, lists by position)."""
    if isinstance(claimed, dict) and isinstance(recomputed, dict):
        out = []
        for key in sorted(set(claimed) | set(recomputed), key=str):
            if key not in claimed or key not in recomputed:
                out.append(f"{path}/{key}: present on one side only")
            else:
                out.extend(compare(claimed[key], recomputed[key], tolerance, f"{path}/{key}"))
        return out
    if isinstance(claimed, list) and isinstance(recomputed, list):
        if len(claimed) != len(recomputed):
            return [f"{path}: {len(claimed)} vs {len(recomputed)} items"]
        out = []
        for i, (a, b) in enumerate(zip(claimed, recomputed)):
            out.extend(compare(a, b, tolerance, f"{path}[{i}]"))
        return out
    return [] if same(claimed, recomputed, tolerance) else [f"{path}: claimed {claimed!r}, recomputed {recomputed!r}"]
