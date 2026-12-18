"""Reading the stored records of one finished run (stdlib only, read-only).

A *run directory* is a run as unpacked from its run archive: the folder that holds ``seed-<N>/`` (H-R runs of
``scripts/run/campaign_run.py`` and the evaluation launchers). Its *episode folder* is the folder of the
run's ``episode.json`` closest to the run directory (Sandwich, Fruit, S'mores, Cleanup: ``seed-<N>/``; Canape:
``seed-<N>/episode/run-<job>/``). A reference (H or H-H) may be given as either.
"""

from __future__ import annotations

import glob
import gzip
import json
import os
import re


def load_json(path, default=None):
    """The parsed JSON file, or ``default`` when it is missing or unreadable."""
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError, TypeError):
        return default


def load_jsonl(path):
    """The parsed lines of a JSON-lines file (``.gz`` read as gzip); unreadable lines are skipped."""
    if not path or not os.path.exists(path):
        return []
    op = gzip.open if str(path).endswith(".gz") else open
    out = []
    with op(path, "rt") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def find(run_dir, name):
    """The first (sorted) file called ``name`` anywhere under ``run_dir``, or None."""
    hits = sorted(glob.glob(os.path.join(str(run_dir), "**", name), recursive=True))
    return hits[0] if hits else None


def episode_dir(path):
    """The episode folder of a run directory (or the folder itself when it holds ``episode.json``)."""
    path = str(path)
    if os.path.isfile(os.path.join(path, "episode.json")):
        return path
    hits = glob.glob(os.path.join(path, "**", "episode.json"), recursive=True)
    if not hits:
        raise FileNotFoundError(f"no episode.json under {path}")
    return os.path.dirname(sorted(hits, key=lambda p: (len(p), p))[0])


def seed_of(run_dir):
    """The seed of a run directory from its single ``seed-<N>`` folder, or None."""
    own = re.fullmatch(r"seed-(\d+)", os.path.basename(os.path.normpath(run_dir)))
    if own:
        return int(own[1])
    seeds = sorted({m.group(1) for p in glob.glob(os.path.join(str(run_dir), "**", "seed-*"), recursive=True)
                    if (m := re.fullmatch(r"seed-(\d+)", os.path.basename(p)))})  # fmt: skip
    return int(seeds[0]) if len(seeds) == 1 else None


def task_of(run_dir):
    """The task of a run directory: ``case.json`` / ``benchmark.json`` (``task``, ``task_family``), else a task name in
    the folder name (``final-<task>-...``), or None."""
    for name in ("case.json", "benchmark.json"):
        doc = load_json(find(run_dir, name) or "", {}) or {}
        for key in ("task", "task_family"):
            if isinstance(doc.get(key), str):
                return doc[key]
    m = re.search(
        r"(?:^|-)(sandwich|canape|cleanup|fruit-skewer|smores)(?:-|$)", os.path.basename(str(run_dir).rstrip("/"))
    )
    return m.group(1) if m else None


def episode_end(ep):
    """The episode's end in simulated seconds: ``sim_s`` (Cleanup: ``M3_time.sim_s``), or None."""
    for v in (ep.get("sim_s"), (ep.get("M3_time") or {}).get("sim_s")):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None
