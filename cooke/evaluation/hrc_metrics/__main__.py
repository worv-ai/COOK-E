"""The paper metrics S, B, W (blocked / waiting / fixing), C and R of finished H-R runs, in one table.

    python -m cooke.evaluation.hrc_metrics RUN_DIR [RUN_DIR ...] --refs REFS.tsv \\
        [--limits LIMITS.json] [--metrics S,B,W,C,R] [--out metrics.json] [--tsv metrics.tsv] [--refcheck]

RUN_DIR is a run as unpacked from its run archive (the folder holding ``seed-<N>/``); its task and seed are read from
its records (``case.json`` / ``benchmark.json``, the ``seed-<N>`` folder). Or give ``--runs RUNS.tsv`` with the
columns run, task, seed, run_dir (tab-separated, header optional).

REFS.tsv holds the references, one per line: task, seed, condition (``solo`` = H, ``pair`` = H-H), folder (episode
folder or run directory), sim_s (blank: read from its episode.json); tab-separated, header optional. Every run is
scored against the H and H-H of its own seed; W is divided by that H's sim_s.

LIMITS.json maps each task to its time limit in simulated seconds (the S/B horizon); default: ``simulation_s`` of
``configs/tasks/<task>/task.yaml``. S and B need the repository's Python environment; W, C and R need only the
standard library (``--metrics W,C,R``).

A run whose simulator physics failed (stop ``infra_error_physics``, ``evaluation/validity.py``) gets status ``invalid``
and no metric: it is neither a timeout nor a task failure.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
import json
import re
import sys
import tempfile
import traceback
from pathlib import Path

from .contribution import contribution
from .delayed_time import delayed_time
from .efficiency import MODES, REPO_ROOT, Efficiency
from .records import episode_dir, episode_end, find, load_json, seed_of, task_of
from .response import response
from .tasks import adapter as adapter_of
from ..validity import invalid_reason, physics_failure

METRICS = ("S", "B", "W", "C", "R")
COLUMNS = ("run", "task", "seed", "status", "S", "B", "W", "W_blocked", "W_waiting", "W_fixing", "C", "R", "AUC",
           "success", "end_s", "H_s", "A_H_s", "W_s", "blocked_s", "waiting_s", "fixing_s", "idle_other_s",
           "robot_last_s", "robot_stopped_early", "C_robot_units", "C_units", "R_decisions", "R_agent", "R_vla",
           "horizon_s", "limit_s", "error")  # fmt: skip
REF_HEAD = ("task", "seed", "condition", "folder", "sim_s")


def read_tsv(path, head):
    """Rows of a tab-separated file as dicts; the first line is a header when it names the first column."""
    lines = [line.rstrip("\n").split("\t") for line in Path(path).read_text().splitlines() if line.strip()]
    if lines and lines[0][0] == head[0]:
        cols, lines = lines[0], lines[1:]
    else:
        cols = list(head)
    return [dict(zip(cols, line)) for line in lines]


def read_refs(path):
    """Reference rows {task, seed, condition, folder (episode folder), sim_s (float)}."""
    return normalize_refs(read_tsv(path, REF_HEAD))


def normalize_refs(rows):
    out = []
    for r in rows:
        folder = episode_dir(r["folder"])
        sim = r.get("sim_s")
        sim = float(sim) if sim not in (None, "") else episode_end(load_json(Path(folder) / "episode.json", {}) or {})
        out.append(dict(task=adapter_of(r["task"]).name, seed=int(r["seed"]), condition=r["condition"],
                        folder=folder, sim_s=sim))  # fmt: skip
    return out


def default_limits(tasks):
    """{task: simulation_s} from configs/tasks/<task>/task.yaml (top-level key; no YAML parser needed)."""
    out = {}
    for t in tasks:
        p = REPO_ROOT / "configs/tasks" / t / "task.yaml"
        m = re.search(r"^simulation_s:\s*([0-9.]+)\s*$", p.read_text(), re.M) if p.is_file() else None
        if m:
            out[t] = float(m.group(1))
    return out


def episode_success(run_dir, ep):
    """Did the run finish the task? episode.json ``success`` / ``M1_success``, else metrics.json ``runs[0].success``."""
    for k in ("success", "M1_success"):
        if isinstance(ep.get(k), bool):
            return ep[k]
    m = load_json(find(run_dir, "metrics.json") or "", {}) or {}
    r = (m.get("runs") or [{}])[0] if isinstance(m, dict) else {}
    return r.get("success") if isinstance(r.get("success"), bool) else None


def run_list(a):
    if a.runs:
        return [(r["run"], r["task"], r.get("seed"), r["run_dir"])
                for r in read_tsv(a.runs, ("run", "task", "seed", "run_dir"))]  # fmt: skip
    out = []
    for d in a.run_dirs:
        campaign = Path(d)
        children = sorted(p for p in campaign.glob("seed-*") if p.is_dir() and re.fullmatch(r"seed-\d+", p.name))
        if len(children) > 1:
            for child in children:
                task = a.task or task_of(child) or task_of(campaign)
                if task is None:
                    raise SystemExit(f"{child}: task not found in its records; use --task")
                out.append((f"{campaign.name}/{child.name}", task, seed_of(child), str(child)))
            continue
        task, seed = a.task or task_of(d), seed_of(d)
        if task is None or seed is None:
            raise SystemExit(f"{d}: task or seed not found in its records; use --runs RUNS.tsv")
        out.append((Path(d).name, task, seed, d))
    return out


def score_one(run, task, seed, run_dir, want, refs, limits, eff):
    ad = adapter_of(task)
    out = dict(run=run, task=ad.name, seed=int(seed), run_dir=str(run_dir), limit_s=limits.get(ad.name))
    errors = []
    ep = load_json(Path(episode_dir(run_dir)) / "episode.json", {}) or {}
    reason = invalid_reason(ep)
    if reason is not None:
        failure = physics_failure(ep) or {}
        out.update(status="invalid", error=reason, success=None, physics_kind=failure.get("kind"),
                   physics_sim_s=failure.get("sim_time_s"), physics_body=failure.get("body"))
        return out
    out["success"] = episode_success(run_dir, ep)
    if "S" in want or "B" in want:
        try:
            sb = eff.score(ad, seed, episode_dir(run_dir))
            out.update({k: v for k, v in sb.items() if k != "success"})
            if isinstance(sb.get("success"), bool):
                out["success"] = sb["success"]
        except Exception as e:
            errors.append(f"S/B: {type(e).__name__}: {e}")
            out["trace"] = traceback.format_exc()[-1500:]
    if "W" in want:
        try:
            h = [r for r in refs if r["task"] == ad.name and r["seed"] == int(seed) and r["condition"] == "solo"]
            if not h:
                raise LookupError(f"no H reference for {ad.name} seed {seed}")
            out.update(delayed_time(run_dir, ad, solo_s=h[0]["sim_s"], limit=limits.get(ad.name),
                                    success=out.get("success")))  # fmt: skip
            out.pop("run_dir_name", None)
        except Exception as e:
            errors.append(f"W: {type(e).__name__}: {e}")
    if "C" in want:
        c = contribution(run_dir, ad)
        if c.pop("C_error"):
            errors.append("C: no robot-contribution record")
        out.update(c)
    if "R" in want:
        out.update(response(run_dir))
    no_units = out.get("C") is None and out.get("C_units") == 0 and not any(e.startswith("C:") for e in errors)
    scored = all(out.get(m) is not None for m in want if m != "R" and not (m == "C" and no_units))
    out["status"] = "scored" if scored and not errors else ("partial" if any(out.get(m) is not None for m in want)
                                                             else "error")  # fmt: skip
    out["error"] = "; ".join(errors) or None
    return out


def refcheck(refs, tasks, eff):
    """The references scored against themselves (own seed): S must be 0 for H and 1 for H-H, B 1 for H."""
    out = []
    for task in sorted(tasks):
        ad = adapter_of(task)
        for seed in sorted({r["seed"] for r in refs if r["task"] == ad.name}):
            for r in [x for x in refs if x["task"] == ad.name and x["seed"] == seed]:
                try:
                    sb = eff.score(ad, seed, r["folder"])
                    out.append(dict(task=ad.name, seed=seed, condition=r["condition"], S=sb["S"], B=sb["B"],
                                    A_H_s=sb["A_H_s"], AUC=sb["AUC"], horizon_s=sb["horizon_s"]))  # fmt: skip
                except Exception as e:
                    out.append(
                        dict(task=ad.name, seed=seed, condition=r["condition"], error=f"{type(e).__name__}: {e}")
                    )
    return out


def main(argv=None):
    with ExitStack() as stack:
        return score_runs(argv, stack)


def score_runs(argv, stack):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="*", help="run directories (the folder holding seed-<N>/)")
    ap.add_argument("--runs", type=Path, help="TSV: run, task, seed, run_dir (instead of RUN_DIR arguments)")
    ap.add_argument("--task", help="the task of every RUN_DIR (default: read from its records)")
    ap.add_argument("--refs", type=Path, help="verify_refs output directory or TSV: task, seed, condition (solo|pair), folder, sim_s")
    ap.add_argument("--limits", type=Path, help='JSON {"sandwich": 153.56, ...} (default: configs/tasks)')
    ap.add_argument("--metrics", default=",".join(METRICS), help="which metrics (default: S,B,W,C,R)")
    ap.add_argument("--mode", choices=MODES, default="own-seed", help="reference choice (default: own-seed)")
    ap.add_argument("--fruit-skill", help="glob of Fruit skill-check episodes (default: "
                    "configs/tasks/fruit-skewer/skill_check.json)")  # fmt: skip
    ap.add_argument("--refcheck", action="store_true", help="also score the references themselves (S 0 and 1)")
    ap.add_argument("--out", type=Path, help="write all fields as JSON {runs: [...], refcheck: [...]}")
    ap.add_argument("--tsv", type=Path, help="write the main columns as TSV")
    a = ap.parse_args(argv)
    want = [m.strip() for m in a.metrics.split(",") if m.strip()]
    if not set(want) <= set(METRICS):
        raise SystemExit(f"--metrics: choose from {','.join(METRICS)}")
    runs = run_list(a)
    if not runs:
        raise SystemExit("no runs: give RUN_DIR arguments or --runs")
    needs_refs = bool({"S", "B", "W"} & set(want)) or a.refcheck
    if needs_refs and not a.refs:
        raise SystemExit("--refs is required for S, B and W")
    if a.refs and a.refs.is_dir():
        from cooke.submission.scoring import checked_reference_rows
        needed = {(adapter_of(task).name, int(seed if seed not in (None, "") else seed_of(folder)))
                  for _, task, seed, folder in runs}
        work = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        _, rows = checked_reference_rows(a.refs, work, needed, REPO_ROOT)
        refs = normalize_refs(rows)
    else:
        refs = read_refs(a.refs) if a.refs else []
    tasks = {adapter_of(t).name for _, t, _, _ in runs}
    limits = default_limits(tasks)
    if a.limits:
        limits.update(json.loads(a.limits.read_text()))
    eff = Efficiency(refs, limits, a.mode, a.fruit_skill)
    rows = []
    for run, task, seed, run_dir in runs:
        if seed in (None, ""):
            seed = seed_of(run_dir)
        try:
            rows.append(score_one(run, task, seed, run_dir, want, refs, limits, eff))
        except Exception as e:
            rows.append(dict(run=run, task=task, seed=seed, run_dir=str(run_dir), status="error",
                             error=f"{type(e).__name__}: {e}"))  # fmt: skip
        r = rows[-1]
        print(f"{run:60s} {r['status']:8s} " + " ".join(f"{m} {r.get(m)}" for m in ("S", "B", "W", "C", "R") if m in want)
              + (f"  [{r['error']}]" if r.get("error") else ""), flush=True)  # fmt: skip
    check = refcheck(refs, tasks, eff) if a.refcheck else None
    for c in check or []:
        print("refcheck", json.dumps(c))
    if a.out:
        a.out.write_text(json.dumps(dict(runs=rows, refcheck=check), indent=1, default=str) + "\n")
    if a.tsv:
        with open(a.tsv, "w", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(COLUMNS)
            for r in rows:
                w.writerow(["" if r.get(k) is None else r.get(k) for k in COLUMNS])
    return 0 if all(r["status"] == "scored" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
