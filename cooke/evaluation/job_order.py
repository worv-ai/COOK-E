"""The order of the model person's job list, the same rule on every task (settings.yaml ``human.job_order``).

A fixed list order can favour its first feasible job. The official seeds rotate the visible list to
vary the starting job consistently for all leaderboard entries.

``rotate_by_seed`` -- at EVERY decision of the person:

1. base order: the jobs he can start now, sorted by the name he reads (Sandwich's ToastBread_brown is
   LoadBrownBreadIntoToaster to him), numbers inside a name by value ("PickSkewer_2" < "PickSkewer_10"). One rule
   for every task: it follows no plan, and Fruit's sticks come by stick number.
2. offset k: the index (0-based) of the run's seed among its task's reference seeds (configs/benchmark/
   references.yaml when present, else REFERENCE_SEEDS below, the same lists). A seed outside that list: k = seed.
3. the list starts at job ``k mod n`` of the base order (n = how many jobs he can start now) and keeps the cyclic
   order: base[k % n:] + base[:k % n]. Over n seeds of an n-job list each job is on top exactly once.

The skill catalogue of his system prompt (the lines under "Your skills (task ids...):", every task) follows the
same rule once, over all its lines: name order, started at line ``k mod N`` (N = the catalogue's lines; Fruit's lines
are skill families such as ``PickSkewer_<k>``). So the same seed puts the same rule on both lists he reads.

With 5 seeds a list of n != 5 jobs cannot be perfectly balanced (n = 2: 3/2, n = 3: 2/2/1, n = 4: 2/1/1/1, n = 6: one
job is never on top).

The other job lists and maps of the same observation follow that order (the skill definitions next to the list, S'mores'
``physical_available_tasks``, Canape's ``equally_ranked_tasks`` and ``idle_wait.available_tasks``): first the jobs
of the rotated list in its order, then any other job in base order. Nothing else changes: the same jobs are offered
(Fruit keeps its reachable-stick restriction), only their order. Deterministic: no clock, no hashing, no random draw.

Only the model person reads it (human_policy.QwenHuman.decide, when its runner passes ``job_order``): the scripted
State Engine person of the H and H-H references never builds a QwenHuman, so the references are unchanged.

``as_listed`` (also a settings file without the key): the task's own list order.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = ROOT / "configs/benchmark/settings.yaml"
REFERENCES = ROOT / "configs/benchmark/references.yaml"
MODES = ("as_listed", "rotate_by_seed")
REFERENCE_SEEDS = {
    "sandwich": (204, 205, 206, 207, 208),
    "canape": (0, 1, 2, 3, 4),
    "fruit-skewer": (7, 8, 9, 10, 11),
    "cleanup": (401, 402, 403, 404, 405),
    "smores": (0, 1, 2, 3, 4),
}
CATALOGUE_HEADER = "Your skills (task ids"
SKILL_LINE = re.compile(r"^([A-Za-z][\w<>]*): ")
LIST_KEYS = ("available_tasks", "physical_available_tasks", "equally_ranked_tasks")
MAP_KEYS = ("available_skill_definitions",)


def mode() -> str:
    """settings.yaml ``human.job_order``: ``rotate_by_seed`` or ``as_listed`` (a file without the key: ``as_listed``)."""
    value = (yaml.safe_load(SETTINGS.read_text()).get("human") or {}).get("job_order", "as_listed")
    if value not in MODES:
        raise ValueError(f"configs/benchmark/settings.yaml human.job_order must be one of {MODES}, not {value!r}")
    return value


def reference_seeds(task: str) -> tuple[int, ...]:
    """The task's official reference seeds, in their listed order."""
    if REFERENCES.is_file():
        tasks = (yaml.safe_load(REFERENCES.read_text()) or {}).get("tasks") or {}
        if task in tasks:
            return tuple(int(s) for s in tasks[task]["seeds"])
    if task not in REFERENCE_SEEDS:
        raise ValueError(f"no reference seeds for task {task!r} (one of {sorted(REFERENCE_SEEDS)})")
    return REFERENCE_SEEDS[task]


def offset(task: str, seed: int) -> int:
    """k: the seed's index among the task's reference seeds; a seed outside them is its own offset."""
    seeds = reference_seeds(task)
    seed = int(seed)
    return seeds.index(seed) if seed in seeds else seed


def base_key(job: str):
    """Name order with the numbers inside a name compared by value."""
    return tuple((0, int(part), "") if part.isdigit() else (1, 0, part) for part in re.split(r"(\d+)", str(job)) if part)


def rotate(jobs, k: int) -> list:
    """The jobs in base order, started at job ``k mod n``, cyclic order kept."""
    base = sorted(jobs, key=base_key)
    if not base:
        return base
    r = int(k) % len(base)
    return base[r:] + base[:r]


def follow(jobs, ordered) -> list:
    """``jobs`` in the order of ``ordered`` (the rotated list); jobs not in it after, in base order."""
    rank = {job: i for i, job in enumerate(ordered)}
    inside = sorted((j for j in jobs if j in rank), key=rank.__getitem__)
    return inside + sorted((j for j in jobs if j not in rank), key=base_key)


class JobOrder:
    """One run's rule: the task, the run's seed and its offset. ``apply`` reorders one observation (a new dict)."""

    def __init__(self, task: str, seed: int):
        self.task, self.seed = str(task), int(seed)
        self.k = offset(self.task, self.seed)

    def order(self, jobs) -> list:
        return rotate(jobs, self.k)

    def apply(self, observation: dict) -> dict:
        """The observation with every job list and job map in the rotated order of the jobs he can start now
        (``human_engine.available_tasks``, else a top-level ``available_tasks``). Everything else is unchanged."""
        if not isinstance(observation, dict):
            return observation
        engine = observation.get("human_engine")
        source = engine if isinstance(engine, dict) and isinstance(engine.get("available_tasks"), list) else observation
        jobs = source.get("available_tasks")
        if not isinstance(jobs, list) or not all(isinstance(j, str) for j in jobs):
            return observation
        ordered = self.order(jobs)

        def visit(value):
            if isinstance(value, list):
                return [visit(v) for v in value]
            if not isinstance(value, dict):
                return value
            out = {}
            for key, v in value.items():
                if key in LIST_KEYS and isinstance(v, list) and all(isinstance(j, str) for j in v):
                    out[key] = follow(v, ordered)
                elif key in MAP_KEYS and isinstance(v, dict):
                    out[key] = {j: v[j] for j in follow(list(v), ordered)}
                else:
                    out[key] = visit(v)
            return out

        return visit(observation)

    def catalogue_text(self, prompt: str) -> str:
        """``prompt`` with its skill catalogue's lines in the rule's order (all N lines: base order, started at line
        k mod N). Idempotent; a prompt without the catalogue (or with a repeated id) is returned unchanged."""
        if not isinstance(prompt, str) or CATALOGUE_HEADER not in prompt:
            return prompt
        lines = prompt.split("\n")
        for i, line in enumerate(lines):
            if not line.startswith(CATALOGUE_HEADER):
                continue
            j = i + 1
            while j < len(lines) and SKILL_LINE.match(lines[j]):
                j += 1
            block = lines[i + 1 : j]
            ids = [SKILL_LINE.match(x).group(1) for x in block]
            if block and len(set(ids)) == len(ids):
                line_of = dict(zip(ids, block))
                lines[i + 1 : j] = [line_of[t] for t in self.order(ids)]
        return "\n".join(lines)

    def record(self) -> dict:
        """What a run records (the person's job_order.json): the rule, the seed, its offset and the seed list."""
        return dict(rule="rotate_by_seed", task=self.task, seed=self.seed, offset=self.k,
                    reference_seeds=list(reference_seeds(self.task)),
                    base_order="job name, numbers by value", start="job k mod n of the jobs the person can start now",
                    catalogue="the system prompt's skill lines: the same rule, line k mod N of all N lines")  # fmt: skip


def for_run(task: str, seed) -> JobOrder | None:
    """The run's rule (settings ``human.job_order``): a JobOrder for ``rotate_by_seed``; None for ``as_listed`` or
    when the run has no seed (the task's own order, as before)."""
    if seed is None or mode() != "rotate_by_seed":
        return None
    return JobOrder(task, int(seed))
