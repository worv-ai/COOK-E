"""``sanity-report``: figures of a bundle's rollouts, per attempt and per task and mode, for a reader to look over.

    python scripts/run/cooke_submission.py sanity-report --bundle-dir DIR [--baselines B.json] --out sanity.json
    python scripts/run/cooke_submission.py sanity-report --make-baselines RUNS.json --out B.json [--agent A]

``--bundle-dir`` is a bundle unpacked by the kit (``replay-check --keep-bundle``, which refuses links; the folder
with ``manifest.json``). Read: ``manifest.json`` (the attempt list
with each attempt's ledger start and end time and status), ``result.json`` (the scored rows of the counted attempts)
and each counted rollout's own records: ``episode.json`` (sim_s, wall_s), the robot's call rows of
``model_policy/layout_<n>/trace.jsonl`` (``decision``: ``latency_s``, ``meta.tokens``, ``meta.cost_usd``,
``meta.model``; ``vla_call``: ``latency_s``, ``infer_s``), the person's replies ``human/decision-NNN/raw_response.json``
(``latency_s``, ``usage``), the model-call log ``calls.jsonl`` and ``usage.json`` (tokens and cost per actor).

Per counted attempt (one rollout): S, B, W, C, success; sim_s, wall_s, wall_s / sim_s; the ledger duration of the
attempt and its difference to the episode's wall_s; robot calls (total, per sim minute), robot latency (median, p90,
max) and the timing rule the calls were run under (``free`` for latency-free modes, ``charged`` for latency-aware
ones); VLA ``infer_s`` (median, p90, max); person calls, latency (median, p90, max) and tokens (input, output,
reasoning); robot tokens; cost of the robot, the person and the whole episode (USD). Per task and mode: n and, per
figure, mean, median, min, max, spread (max - min) and standard deviation over the rollouts, and the episode completion
D as k / n (field ``success``). Over the attempt list: status counts (complete, invalid, incomplete, aborted) per task
and mode, attempt durations, and the idle time between an attempt's start and the latest end of the attempts started
before it (negative: they overlap).

Flags (the report never fails a bundle): person reasoning tokens above 0, robot calls run under a timing rule other
than the mode's, a rollout without robot calls, an attempt that ended with a non-zero exit code, attempts that are not
complete, an attempt shorter than its episode's wall_s, a figure that could not be read and, with ``--baselines``,
every value outside its reference range.

Baselines file (``--baselines``), JSON::

    {"format": "cooke-sanity-baselines/1",
     "source": "<free text>",
     "pad": 0.1,                                  # optional: widen every range by this share of its width
     "cells": {
       "<task>|<mode>": {                         # "*|<mode>", "<task>|*" and "*|*" are fallbacks, in that order
         "<figure>": {"min": -2.0, "max": 0.5},   # a range, or
         "<figure>": {"samples": [0.1, 0.2]},     # samples (their min and max), optionally with its own "pad"
         "<figure>_spread": {"min": 0, "max": 1}  # the spread of the figure over a cell's rollouts
       }}}

``<figure>`` is any per-rollout figure name of the report (``S``, ``B``, ``W``, ``C``, ``success`` as 0 / 1, ``sim_s``,
``wall_s``, ``wall_per_sim``, ``robot_calls``, ``robot_latency_median_s``, ``robot_cost_usd``, ``person_cost_usd``,
...). A rollout's value is compared with the range of its cell; a cell's spread with ``<figure>_spread``.

``--make-baselines RUNS.json`` writes such a file from a per-run list: a JSON list of runs, or an object with a
``runs`` list, each run with ``task`` and ``mode`` (and ``agent``; ``--agent`` keeps only the named ones). Runs with
``status`` other than ``done``, ``scored`` false or ``provisional`` true are left out. The run fields are read under
these names (the first one present): S <- S; B <- B; W <- W, share; C <- C, RC; success <- success; sim_s <- sim_s, sim;
robot_calls <- robot_calls, calls; robot_latency_median_s <- robot_latency_median_s, think; robot_cost_usd <-
robot_cost_usd, usd; person_cost_usd <- person_cost_usd, human_usd. Spreads are computed per (task, mode, agent) over
the rollouts. The file keeps every sample, with ``min`` and ``max``.

Exit codes: 0 when the report was written (whatever it flags), 2 when the input could not be read.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
import re
import statistics
import sys

FORMAT = "cooke-sanity/1"
BASELINE_FORMAT = "cooke-sanity-baselines/1"
MANIFEST = "manifest.json"
MAX_JSON_BYTES = 256 << 20
SCORES = ("S", "B", "W", "C")
FIELD_SOURCES = {
    "S": ("S",),
    "B": ("B",),
    "W": ("W", "share"),
    "C": ("C", "RC"),
    "success": ("success",),
    "sim_s": ("sim_s", "sim"),
    "robot_calls": ("robot_calls", "calls"),
    "robot_latency_median_s": ("robot_latency_median_s", "think"),
    "robot_cost_usd": ("robot_cost_usd", "usd"),
    "person_cost_usd": ("person_cost_usd", "human_usd"),
}
SPREAD_FIGURES = ("S", "B", "W", "C", "sim_s", "robot_calls", "robot_latency_median_s", "robot_cost_usd")
TABLE = (
    ("n", "n", "{:d}"),
    ("S", "S", "{:+.2f}"),
    ("B", "B", "{:.2f}"),
    ("W", "W", "{:.3f}"),
    ("C", "C", "{:.2f}"),
    ("calls", "robot_calls", "{:.0f}"),
    ("lat_med", "robot_latency_median_s", "{:.2f}"),
    ("lat_p90", "robot_latency_p90_s", "{:.2f}"),
    ("p_lat", "person_latency_median_s", "{:.1f}"),
    ("usd", "cost_usd", "{:.2f}"),
    ("wall/sim", "wall_per_sim", "{:.1f}"),
)
DECISION_FOLDER = re.compile(r"^decision-\d+$")


def _num(x):
    return float(x) if type(x) in (int, float) and math.isfinite(x) else None


def read_json(path: Path, limit: int = MAX_JSON_BYTES):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path.name}: not a regular file")
    if path.stat().st_size > limit:
        raise ValueError(f"{path.name}: over {limit} bytes")
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path):
    if path.is_symlink() or not path.is_file():
        return
    with open(path, encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if line.strip():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    yield row


def quantile(values, q: float):
    """Linear interpolation between closest ranks (numpy's default); None for no values."""
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return None
    pos = (len(xs) - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def distribution(values) -> dict:
    xs = [v for v in (_num(x) for x in values) if v is not None]
    return dict(n=len(xs), median=quantile(xs, 0.5), p90=quantile(xs, 0.9), max=max(xs) if xs else None)


def spread(values) -> dict:
    xs = [v for v in (_num(x) for x in values) if v is not None]
    if not xs:
        return dict(n=0, mean=None, median=None, min=None, max=None, spread=None, std=None)
    return dict(
        n=len(xs),
        mean=statistics.fmean(xs),
        median=statistics.median(xs),
        min=min(xs),
        max=max(xs),
        spread=max(xs) - min(xs),
        std=statistics.pstdev(xs) if len(xs) > 1 else 0.0,
    )


def utc(text):
    if not isinstance(text, str):
        return None
    for pattern in ("%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            return dt.datetime.strptime(text, pattern).replace(tzinfo=dt.timezone.utc)
        except ValueError:
            continue
    return None


def expected_timing(mode: str) -> str | None:
    mode = str(mode or "")
    if mode.startswith("latency-free"):
        return "free"
    if mode.startswith("latency-aware"):
        return "charged"
    return None


def _outside(path_parts, *names) -> bool:
    return not any(n in path_parts for n in names)


def robot_figures(seed_folder: Path) -> dict:
    """The robot's calls in the rollout's traces: counts, latency, VLA inference time, timing rules, tokens, cost."""
    from cooke.submission.records import robot_calls

    rows = robot_calls(seed_folder)
    latency = [r.get("latency_s") for r in rows]
    infer = [r.get("infer_s") for r in rows if r.get("kind") == "vla_call"]
    timings, models = set(), set()
    tokens = dict(input=0, output=0, reasoning=0)
    known = dict(input=0, output=0, reasoning=0)
    cost, cost_n = 0.0, 0
    for r in rows:
        timing = r.get("timing")
        timings.add(timing[0] if isinstance(timing, list) and timing else None)
        meta = r.get("meta") if isinstance(r.get("meta"), dict) else {}
        if meta.get("model"):
            models.add(str(meta["model"]))
        t = meta.get("tokens") if isinstance(meta.get("tokens"), dict) else {}
        for k in tokens:
            v = _num(t.get(k))
            if v is not None:
                tokens[k] += v
                known[k] += 1
        c = _num(meta.get("cost_usd"))
        if c is not None:
            cost += c
            cost_n += 1
    decisions = [r for r in rows if r.get("kind") == "decision"]
    return dict(
        robot_calls=len(rows),
        robot_errors=sum(bool(r.get("error")) for r in rows),
        vla_calls=sum(r.get("kind") == "vla_call" for r in rows),
        decisions=len(decisions),
        robot_latency=distribution(latency),
        vla_infer=distribution(infer),
        robot_timing=sorted(t for t in timings if isinstance(t, str)),
        robot_models=sorted(models),
        robot_tokens={k: (tokens[k] if known[k] else None) for k in tokens},
        robot_trace_cost_usd=cost if cost_n else None,
    )


def person_figures(seed_folder: Path) -> dict:
    """The person's replies (raw_response.json latency and usage) and the model-call log's person rows."""
    seed_folder = Path(seed_folder)
    latency, reasoning_raw, folders = [], [], 0
    for path in sorted(seed_folder.rglob("raw_response.json")):
        parts = path.relative_to(seed_folder).parts
        if not DECISION_FOLDER.match(path.parent.name) or not _outside(parts, "source", "model_policy"):
            continue
        folders += 1
        try:
            doc = read_json(path)
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        latency.append(_num(doc.get("latency_s")))
        usage = doc.get("usage") if isinstance(doc.get("usage"), dict) else {}
        details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
        value = _num(details.get("reasoning_tokens") if isinstance(details, dict) else None)
        if value is None:
            value = _num(usage.get("reasoning"))
        reasoning_raw.append(value)
    tokens = dict(input=None, output=None, reasoning=None, cost_usd=None)
    calls, wall_latency = 0, []
    logs = [
        p
        for p in sorted(seed_folder.rglob("calls.jsonl"))
        if _outside(p.relative_to(seed_folder).parts, "source", "requests", "model_policy")
    ]
    for path in logs:
        started = {}
        for row in _jsonl(path):
            if row.get("actor") != "human":
                continue
            key = row.get("call_id")
            if row.get("event") == "request":
                started[key] = _num(row.get("wall_time"))
            elif row.get("event") == "response":
                calls += 1
                begin, end = started.pop(key, None), _num(row.get("wall_time"))
                if begin is not None and end is not None:
                    wall_latency.append(end - begin)
                usage = row.get("usage") if isinstance(row.get("usage"), dict) else {}
                for k in tokens:
                    v = _num(usage.get(k))
                    if v is not None:
                        tokens[k] = (tokens[k] or 0) + v
    if not any(v is not None for v in latency) and wall_latency:
        latency, source = wall_latency, "calls.jsonl wall time"
    else:
        source = "raw_response.json latency_s"
    if tokens["reasoning"] is None and any(v is not None for v in reasoning_raw):
        tokens["reasoning"] = sum(v for v in reasoning_raw if v is not None)
    return dict(
        person_calls=calls or folders,
        person_latency=distribution(latency),
        person_latency_source=source,
        person_tokens=tokens,
    )


def usage_costs(seed_folder: Path) -> dict:
    """Cost per actor from the rollout's usage.json (``totals.cost_usd``, else the known subtotal)."""
    seed_folder = Path(seed_folder)
    hits = sorted(
        (p for p in seed_folder.rglob("usage.json") if _outside(p.relative_to(seed_folder).parts, "source")),
        key=lambda p: (len(p.parts), str(p)),
    )
    if not hits:
        return {}
    try:
        doc = read_json(hits[0])
    except (OSError, ValueError):
        return {}
    out = {}
    for actor in ("robot", "human", "total"):
        block = doc.get(actor) if isinstance(doc, dict) else None
        if not isinstance(block, dict):
            continue
        value = _num((block.get("totals") or {}).get("cost_usd"))
        if value is None:
            value = _num((block.get("known_subtotals") or {}).get("cost_usd"))
        out[actor] = value
    return out


def rollout(top: Path, attempt: dict, result_row: dict | None) -> tuple[dict, list[str]]:
    """The figures of one counted attempt and the problems met while reading them."""
    from cooke.submission.records import episode_folder

    problems = []
    row = result_row or {}
    from cooke.submission.attempts import run_folder

    seed_folder = run_folder(top, attempt)
    out = dict(
        attempt_id=attempt.get("attempt_id"),
        task=attempt.get("task"),
        mode=attempt.get("mode"),
        rollout=attempt.get("rollout"),
        seed=attempt.get("seed"),
    )
    for k in SCORES:
        out[k] = _num(row.get(k))
    out["success"] = row.get("success") if isinstance(row.get("success"), bool) else None
    out["score_status"] = row.get("status")
    if result_row is None:
        problems.append("no row in result.json")
    if seed_folder is None or not seed_folder.is_dir():
        problems.append("no run folder" if seed_folder is not None else "the manifest names no valid run folder")
        return out, problems
    episode = episode_folder(seed_folder)
    sim_s = wall_s = None
    if episode is None:
        problems.append("no episode.json")
    else:
        try:
            doc = read_json(episode / "episode.json")
            sim_s = _num(doc.get("sim_s")) or _num((doc.get("M3_time") or {}).get("sim_s"))
            wall_s = _num(doc.get("wall_s"))
        except (OSError, ValueError, AttributeError) as error:
            problems.append(f"episode.json unreadable ({type(error).__name__})")
    out.update(sim_s=sim_s, wall_s=wall_s, wall_per_sim=wall_s / sim_s if sim_s and wall_s is not None else None)
    start, end = utc(attempt.get("started_utc")), utc(attempt.get("ended_utc"))
    out["attempt_s"] = (end - start).total_seconds() if start and end else None
    out["attempt_minus_wall_s"] = out["attempt_s"] - wall_s if out["attempt_s"] is not None and wall_s else None
    try:
        robot = robot_figures(seed_folder)
    except (OSError, ValueError) as error:
        problems.append(f"trace.jsonl unreadable ({error})")
        robot = robot_figures_empty()
    person = person_figures(seed_folder)
    costs = usage_costs(seed_folder)
    out.update(
        robot_calls=robot["robot_calls"],
        robot_errors=robot["robot_errors"],
        vla_calls=robot["vla_calls"],
        decisions=robot["decisions"],
        robot_calls_per_min=robot["robot_calls"] / (sim_s / 60.0) if sim_s else None,
        robot_latency_median_s=robot["robot_latency"]["median"],
        robot_latency_p90_s=robot["robot_latency"]["p90"],
        robot_latency_max_s=robot["robot_latency"]["max"],
        vla_infer_median_s=robot["vla_infer"]["median"],
        vla_infer_p90_s=robot["vla_infer"]["p90"],
        vla_infer_max_s=robot["vla_infer"]["max"],
        robot_timing=robot["robot_timing"],
        expected_timing=expected_timing(attempt.get("mode")),
        robot_models=robot["robot_models"],
        robot_input_tokens=robot["robot_tokens"]["input"],
        robot_output_tokens=robot["robot_tokens"]["output"],
        robot_reasoning_tokens=robot["robot_tokens"]["reasoning"],
        person_calls=person["person_calls"],
        person_latency_median_s=person["person_latency"]["median"],
        person_latency_p90_s=person["person_latency"]["p90"],
        person_latency_max_s=person["person_latency"]["max"],
        person_latency_source=person["person_latency_source"],
        person_input_tokens=person["person_tokens"]["input"],
        person_output_tokens=person["person_tokens"]["output"],
        person_reasoning_tokens=person["person_tokens"]["reasoning"],
        robot_cost_usd=costs.get("robot", robot["robot_trace_cost_usd"]),
        person_cost_usd=costs.get("human", person["person_tokens"]["cost_usd"]),
        cost_usd=costs.get("total"),
    )
    if out["cost_usd"] is None and (out["robot_cost_usd"] is not None or out["person_cost_usd"] is not None):
        out["cost_usd"] = (out["robot_cost_usd"] or 0.0) + (out["person_cost_usd"] or 0.0)
    out["success_value"] = None if out["success"] is None else float(out["success"])
    return out, problems


def robot_figures_empty() -> dict:
    none = dict(n=0, median=None, p90=None, max=None)
    return dict(robot_calls=0, robot_errors=0, vla_calls=0, decisions=0, robot_latency=none, vla_infer=none,
                robot_timing=[], robot_models=[], robot_tokens=dict(input=None, output=None, reasoning=None),
                robot_trace_cost_usd=None)  # fmt: skip


def baseline_range(spec) -> tuple[float, float] | None:
    if not isinstance(spec, dict):
        return None
    lo, hi = _num(spec.get("min")), _num(spec.get("max"))
    samples = [v for v in (_num(x) for x in spec.get("samples") or []) if v is not None]
    if (lo is None or hi is None) and samples:
        lo, hi = min(samples), max(samples)
    if lo is None or hi is None:
        return None
    return lo, hi


def baseline_spec(baselines: dict, task: str, mode: str, figure: str):
    cells = baselines.get("cells") or {}
    for key in (f"{task}|{mode}", f"*|{mode}", f"{task}|*", "*|*"):
        cell = cells.get(key)
        if isinstance(cell, dict) and figure in cell:
            return cell[figure], key
    return None, None


def check_range(baselines: dict, task, mode, figure, value):
    """None when ``value`` lies inside the (padded) baseline range, else a flag."""
    value = float(value) if isinstance(value, bool) else _num(value)
    if value is None:
        return None
    spec, key = baseline_spec(baselines, task, mode, figure)
    bounds = baseline_range(spec)
    if bounds is None:
        return None
    pad = _num(spec.get("pad")) if isinstance(spec, dict) and "pad" in spec else _num(baselines.get("pad")) or 0.0
    lo, hi = bounds
    width = hi - lo
    lo, hi = lo - pad * width, hi + pad * width
    if lo <= value <= hi:
        return None
    return dict(figure=figure, value=value, range=[lo, hi], baseline_cell=key)


def make_baselines(source: Path, agents=None, pad: float = 0.0) -> dict:
    doc = read_json(source)
    runs = doc.get("runs") if isinstance(doc, dict) else doc
    if not isinstance(runs, list):
        raise ValueError(f"{source}: no list of runs")
    kept = []
    for run in runs:
        if not isinstance(run, dict) or not run.get("task") or not run.get("mode"):
            continue
        if "status" in run and run["status"] != "done":
            continue
        if run.get("scored") is False or run.get("provisional") is True:
            continue
        if agents and run.get("agent") not in agents:
            continue
        kept.append(run)
    cells, groups = {}, {}
    for run in kept:
        key = f"{run['task']}|{run['mode']}"
        cell = cells.setdefault(key, {})
        values = {}
        for figure, names in FIELD_SOURCES.items():
            value = next((run[n] for n in names if n in run and run[n] is not None), None)
            value = float(value) if isinstance(value, bool) else _num(value)
            if value is not None:
                values[figure] = value
                cell.setdefault(figure, dict(samples=[]))["samples"].append(value)
        groups.setdefault((key, run.get("agent")), []).append(values)
    for (key, _agent), rows in groups.items():
        for figure in SPREAD_FIGURES:
            xs = [r[figure] for r in rows if figure in r]
            if len(xs) > 1:
                cells[key].setdefault(f"{figure}_spread", dict(samples=[]))["samples"].append(max(xs) - min(xs))
    for cell in cells.values():
        for spec in cell.values():
            spec.update(min=min(spec["samples"]), max=max(spec["samples"]), n=len(spec["samples"]))
    return dict(
        format=BASELINE_FORMAT,
        source=f"{source} ({len(kept)} runs" + (f", agents {sorted(agents)}" if agents else "") + ")",
        pad=pad,
        cells=dict(sorted(cells.items())),
    )


def counted(attempts: list[dict]) -> list[dict]:
    seen, out = set(), []
    for row in attempts:
        cell = (row.get("task"), row.get("mode"), row.get("rollout"))
        if row.get("status") == "complete" and cell not in seen:
            seen.add(cell)
            out.append(row)
    return out


def attempt_timeline(attempts: list[dict]) -> list[dict]:
    """Per attempt in start order: duration, and the idle time since the latest end of the attempts started before
    it (negative when they overlap), with how many were still running at its start."""
    rows = []
    for a in attempts:
        rows.append((utc(a.get("started_utc")), utc(a.get("ended_utc")), a))
    rows.sort(key=lambda r: (r[0] is None, r[0] or dt.datetime.min.replace(tzinfo=dt.timezone.utc)))
    out, ends = [], []
    for start, end, a in rows:
        latest = max((e for e in ends if e is not None), default=None)
        out.append(dict(
            attempt_id=a.get("attempt_id"),
            task=a.get("task"),
            mode=a.get("mode"),
            rollout=a.get("rollout"),
            status=a.get("status"),
            exit_code=a.get("exit_code"),
            started_utc=a.get("started_utc"),
            ended_utc=a.get("ended_utc"),
            duration_s=(end - start).total_seconds() if start and end else None,
            idle_before_s=(start - latest).total_seconds() if start and latest else None,
            running_at_start=sum(1 for s, e in zip([r[0] for r in rows], ends) if start and s and e and s <= start < e),
        ))  # fmt: skip
        ends.append(end)
    return out


def report(top: Path, baselines: dict | None = None) -> dict:
    top = Path(top)
    manifest = read_json(top / MANIFEST)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("attempts"), list):
        raise ValueError("manifest.json has no attempt list")
    attempts = [a for a in manifest["attempts"] if isinstance(a, dict)]
    flags = []

    def flag(where: str, text: str, **extra):
        flags.append(dict(where=where, text=text, **extra))

    try:
        result = read_json(top / "result.json")
        rows = {r.get("attempt_id"): r for r in result.get("rows") or [] if isinstance(r, dict)}
    except (OSError, ValueError, AttributeError) as error:
        rows = {}
        flag("result.json", f"unreadable ({type(error).__name__}): no scores")
    timeline = attempt_timeline(attempts)
    statuses = {}
    for a in attempts:
        cell = statuses.setdefault(f"{a.get('task')}|{a.get('mode')}", {})
        cell[a.get("status")] = cell.get(a.get("status"), 0) + 1
        if a.get("status") != "complete":
            flag(f"{a.get('attempt_id')} {a.get('task')} {a.get('mode')} r{a.get('rollout')}",
                 f"attempt {a.get('status')} (exit code {a.get('exit_code')})")  # fmt: skip
        elif a.get("exit_code") not in (0, None):
            flag(f"{a.get('attempt_id')}", f"complete attempt with exit code {a.get('exit_code')}")
    per_attempt = []
    for a in counted(attempts):
        where = f"{a.get('attempt_id')} {a.get('task')} {a.get('mode')} r{a.get('rollout')}"
        figures, problems = rollout(top, a, rows.get(a.get("attempt_id")))
        for p in problems:
            flag(where, p)
        if (figures.get("person_reasoning_tokens") or 0) > 0:
            flag(where, f"person reasoning tokens {figures['person_reasoning_tokens']:.0f} (expected 0)")
        expected = figures.get("expected_timing")
        if expected and figures.get("robot_timing") and figures["robot_timing"] != [expected]:
            flag(where, f"robot calls timed {figures['robot_timing']}, the mode's rule is {expected!r}")
        if not figures.get("robot_calls") and "no run folder" not in problems:
            flag(where, "no robot calls in the traces")
        if (figures.get("attempt_minus_wall_s") or 0) < 0:
            flag(where, f"the attempt lasted {figures['attempt_s']:.0f} s, less than its episode's wall_s "
                        f"{figures['wall_s']:.0f} s")  # fmt: skip
        if baselines:
            for figure, value in figures.items():
                if figure == "success":
                    continue
                name = "success" if figure == "success_value" else figure
                hit = check_range(baselines, a.get("task"), a.get("mode"), name, value)
                if hit:
                    flag(where, f"{name} {hit['value']:.4g} outside [{hit['range'][0]:.4g}, {hit['range'][1]:.4g}]",
                         baseline=hit)  # fmt: skip
        per_attempt.append(figures)
    cells = {}
    numeric = sorted({k for f in per_attempt for k, v in f.items() if _num(v) is not None and k not in
                      ("rollout", "seed")})  # fmt: skip
    for f in per_attempt:
        cells.setdefault(f"{f['task']}|{f['mode']}", []).append(f)
    per_cell = {}
    for key, items in sorted(cells.items()):
        task, mode = key.split("|", 1)
        block = dict(task=task, mode=mode, n=len(items), figures={k: spread(i.get(k) for i in items) for k in numeric})
        flags_ = [i["success"] for i in items if isinstance(i.get("success"), bool)]
        block["success"] = dict(k=sum(flags_), n=len(flags_))
        block["attempt_statuses"] = statuses.get(key, {})
        if baselines:
            for figure in SPREAD_FIGURES:
                value = block["figures"].get(figure, {}).get("spread")
                hit = check_range(baselines, task, mode, f"{figure}_spread", value) if len(items) > 1 else None
                if hit:
                    flag(key, f"{figure} spread {hit['value']:.4g} outside [{hit['range'][0]:.4g}, "
                              f"{hit['range'][1]:.4g}]", baseline=hit)  # fmt: skip
        per_cell[key] = block
    durations = [t["duration_s"] for t in timeline]
    idle = [t["idle_before_s"] for t in timeline]
    return dict(
        format=FORMAT,
        bundle_dir=str(top),
        robot=(manifest.get("robot") or {}).get("name") if isinstance(manifest.get("robot"), dict) else None,
        baselines=(baselines or {}).get("source") if baselines else None,
        attempts=dict(
            total=len(attempts),
            counted=len(per_attempt),
            by_status={s: sum(a.get("status") == s for a in attempts) for s in
                       ("complete", "invalid", "incomplete", "aborted")},  # fmt: skip
            by_cell=statuses,
            duration_s=spread(durations),
            idle_before_s=spread(idle),
            timeline=timeline,
        ),
        cells=per_cell,
        rollouts=per_attempt,
        flags=flags,
        n_flags=len(flags),
    )


def text_table(doc: dict) -> str:
    head = ["task|mode"] + [h for h, _, _ in TABLE] + ["D", "flags"]
    lines = []
    for key, cell in doc["cells"].items():
        out = [key]
        for _, figure, fmt in TABLE:
            if figure == "n":
                out.append(str(cell["n"]))
                continue
            value = cell["figures"].get(figure, {}).get("mean")
            out.append(fmt.format(value) if value is not None else "-")
        out.append(f"{cell['success']['k']}/{cell['success']['n']}")
        out.append(str(sum(1 for f in doc["flags"] if f["where"] == key or f["where"].split(" ")[1:3] ==
                           key.split("|"))))  # fmt: skip
        lines.append(out)
    widths = [max(len(str(r[i])) for r in [head] + lines) for i in range(len(head))]
    rows = [" ".join(str(v).rjust(w) if i else str(v).ljust(w) for i, (v, w) in enumerate(zip(r, widths)))
            for r in [head] + lines]  # fmt: skip
    a = doc["attempts"]
    rows.append(f"attempts: {a['total']} ({', '.join(f'{k} {v}' for k, v in a['by_status'].items())}), "
                f"counted {a['counted']}; flags: {doc['n_flags']}")  # fmt: skip
    rows += [f"  {f['where']}: {f['text']}" for f in doc["flags"][:40]]
    if doc["n_flags"] > 40:
        rows.append(f"  ... {doc['n_flags'] - 40} more in the JSON report")
    return "\n".join(rows)


def _write(path: Path, doc: dict) -> None:
    import os

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp{os.getpid()}")
    temporary.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    temporary.replace(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="cooke_submission.py sanity-report",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundle-dir", type=Path, help="an unpacked bundle (the folder with manifest.json)")
    source.add_argument("--make-baselines", type=Path, metavar="RUNS.json", help="write a baselines file from runs")
    ap.add_argument("--baselines", type=Path, help="reference ranges per task and mode (format: see above)")
    ap.add_argument("--agent", action="append", help="--make-baselines: keep only these agents (repeatable)")
    ap.add_argument("--pad", type=float, default=0.0, help="--make-baselines: the file's pad (share of range width)")
    ap.add_argument("--out", type=Path, required=True, help="the report (or the baselines file) as JSON")
    a = ap.parse_args(argv)
    try:
        if a.make_baselines:
            doc = make_baselines(a.make_baselines, set(a.agent) if a.agent else None, a.pad)
            _write(a.out, doc)
            print(f"baselines: {len(doc['cells'])} task|mode cells from {doc['source']} -> {a.out}")
            return 0
        from cooke.submission.model_check import bundle_top

        baselines = read_json(a.baselines) if a.baselines else None
        if baselines is not None and (not isinstance(baselines, dict) or baselines.get("format") != BASELINE_FORMAT):
            raise ValueError(f"{a.baselines}: not a {BASELINE_FORMAT} file")
        doc = report(bundle_top(a.bundle_dir), baselines)
    except (OSError, ValueError, AttributeError, TypeError) as error:
        print(f"sanity-report: unreadable input ({type(error).__name__}: {error})", file=sys.stderr)
        return 2
    _write(a.out, doc)
    print(text_table(doc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
