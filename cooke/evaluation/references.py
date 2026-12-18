"""The reference seeds per task and the mean-of-rollouts rule (configs/benchmark/references.yaml).

- :func:`reference_seeds`: the seeds of a task's H / H-H references; rollout r of an H-R cell runs on seed r.
- :func:`rollout_seed`: the seed of rollout r (1-based).
- :func:`cell_mean`: one cell's value of a metric, the mean over its rollouts (None values left out).
- :func:`task_mean`: a model's value over the tasks, the mean of its cells on every task of references.yaml (None if
  a task has no value; an incomplete or unknown set of tasks is an error).
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
REFERENCES = ROOT / "configs/benchmark/references.yaml"


def load(path=REFERENCES) -> dict:
    doc = yaml.safe_load(Path(path).read_text())
    if not isinstance(doc, dict) or doc.get("version") != 1 or set(doc) - {"version", "rollouts", "aggregate", "tasks"}:
        raise ValueError(f"{path}: version 1 with rollouts, aggregate and tasks only")
    if doc["aggregate"] != "mean" or type(doc["rollouts"]) is not int or doc["rollouts"] < 1:
        raise ValueError(f"{path}: aggregate must be mean and rollouts a positive integer")
    for task, entry in doc["tasks"].items():
        seeds = entry.get("seeds") if isinstance(entry, dict) else None
        if (not isinstance(seeds, list) or len(seeds) != doc["rollouts"] or len(set(seeds)) != len(seeds)
                or not all(type(s) is int and 0 <= s < 2**32 for s in seeds)):  # fmt: skip
            raise ValueError(f"{path}: {task} needs {doc['rollouts']} distinct seeds in [0, 2**32)")
    return doc


def reference_seeds(task: str, path=REFERENCES) -> list[int]:
    tasks = load(path)["tasks"]
    if task not in tasks:
        raise KeyError(f"no reference seeds for task {task!r} in {path} (tasks: {', '.join(tasks)})")
    return list(tasks[task]["seeds"])


def rollout_seed(task: str, rollout: int, path=REFERENCES) -> int:
    seeds = reference_seeds(task, path)
    if not 1 <= rollout <= len(seeds):
        raise ValueError(f"rollout must be 1..{len(seeds)}")
    return seeds[rollout - 1]


def cell_mean(values):
    """The mean of one cell's rollout values (None and missing runs left out); None when there is none."""
    numbers = [float(v) for v in values if v is not None]
    return statistics.fmean(numbers) if numbers else None


def task_mean(cells, path=REFERENCES):
    """A model's value over the tasks: the mean of its task cells (``cell_mean`` of each task).

    ``cells`` maps every task of references.yaml to its cell value (any Mapping), or lists one value per task in that
    order (a sequence, not a string). A missing, extra or misspelled task (or a list of the wrong length) raises
    ValueError: an average over other tasks would not be comparable. A task whose value is None makes the result None
    (each task is one fifth of it).
    """
    tasks = list(load(path)["tasks"])
    if isinstance(cells, (str, bytes)):
        raise ValueError("task_mean needs a mapping of task -> value or one value per task, not a string")
    if isinstance(cells, Mapping):
        if set(cells) != set(tasks):
            missing, extra = sorted(set(tasks) - set(cells)), sorted(set(cells) - set(tasks))
            raise ValueError(f"task_mean needs exactly the tasks {tasks}; missing {missing}, unknown {extra}")
        values = [cells[t] for t in tasks]
    else:
        values = list(cells)
        if len(values) != len(tasks):
            raise ValueError(f"task_mean needs {len(tasks)} values (one per task {tasks}), got {len(values)}")
    if any(v is None for v in values):
        return None
    return statistics.fmean(float(v) for v in values)
