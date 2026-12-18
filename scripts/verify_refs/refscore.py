"""The repository's own scorers on rerun references (runs from a commit clone: cwd = the repository; Slurm only).

    python refscore.py --runs RUNS.tsv --limits LIMITS.json --out scores.json [--fruit-skill GLOB]

RUNS.tsv: set, task, seed, condition (solo|pair), episode folder, [reference set], [attempt]. For every (set, task, seed) the
seed's H and H-H of the reference set (default: the same set) are the references, so a set scored against itself
gives S 0 (H) and 1 (H-H) and the AUC and progress curve each reference has; a set scored against another set's
references shows whether swapping the machine that made the references moves any score.
Scorers and their calibration are the release's own-seed scoring itself (hrc_metrics' task adapters,
``efficiency_scorer``): Sandwich calibrate_score + run_metrics, Canape canape_metrics, S'mores smores_metrics, Fruit
fruit_metrics (+ the skill-time check: default configs/tasks/fruit-skewer/skill_check.json); Cleanup
cleanup_score (its cost model's time base is H's own T_solo; its AUC integrates up to the task time limit, the row's
horizon_s, as every task's). Their progress, AUC, S and B formulas are the shared ones (evaluation/progress.py).
Each row keeps the scorer's unrounded AUC, S, B and the full progress trace with its sha256, and which attempts it
was made from (verify_refs run tokens): run, the scored episode's, and inputs.solo / inputs.pair, the H and H-H it
was calibrated on. `check` and `publish` accept a score row only when these are the episodes' current attempts.

B is the paper's human burden, the task scorer's own (A + V(s_end)) / A_H: the person's active skill time plus the
unfinished work (at H's step times), over H's active skill time (for H-H: the first person), as hrc_metrics reports
it. A_H_s is kept beside it.
"""

import argparse
import hashlib
import json
import sys
import traceback
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/run"))


def num(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def trace_points(trace):
    """[(t, progress)] of a scorer trace (dict points or [t, value] pairs)."""
    out = []
    for p in trace or []:
        if isinstance(p, dict):
            out.append([p.get("t"), p.get("progress", p.get("V_s"))])
        elif isinstance(p, (list, tuple)) and len(p) >= 2:
            out.append([p[0], p[1]])
    return out


def make_scorer(task, solo, pair, limit, fruit_skill):
    """folder -> scorer row (dict with AUC, S, B (the paper's burden), A_H, success, observed_s, trace, horizon_s).

    The release's own task scorer, built exactly as hrc_metrics builds it: the task adapter's ``efficiency_scorer``
    (hrc_metrics/tasks/<task>.py) on this seed's H and H-H at the task limit; the progress, AUC, S and B formulas are
    the shared ones (cooke/evaluation/progress.py)."""
    from cooke.evaluation.hrc_metrics.tasks import adapter

    options = dict(repo_root=ROOT, fruit_skill=fruit_skill or None)
    score = adapter(task).efficiency_scorer([Path(solo)], [Path(pair)], float(limit), options)

    def f(folder):
        row, horizon, _status = score(Path(folder))
        return dict(row, horizon_s=horizon)

    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--limits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fruit-skill", default="")
    a = ap.parse_args()
    limits = json.loads(a.limits.read_text())
    rows = []
    for line in a.runs.read_text().splitlines():
        if line.strip():
            p = line.split("\t")
            rows.append(
                dict(
                    set=p[0],
                    task=p[1],
                    seed=int(p[2]),
                    condition=p[3],
                    folder=p[4],
                    ref_set=p[5] if len(p) > 5 and p[5] else p[0],
                    run=p[6] if len(p) > 6 and p[6] else None,
                )
            )
    have = {(r["set"], r["task"], r["seed"], r["condition"]): r["folder"] for r in rows}
    att = {(r["set"], r["task"], r["seed"], r["condition"]): r["run"] for r in rows}
    cache, out = {}, []
    for r in rows:
        ref = (r["ref_set"], r["task"], r["seed"])
        rec = dict(
            set=r["set"],
            ref_set=r["ref_set"],
            task=r["task"],
            seed=r["seed"],
            condition=r["condition"],
            limit_s=limits.get(r["task"]),
            run=r["run"],
            inputs=dict(solo=att.get((*ref, "solo")), pair=att.get((*ref, "pair"))),
        )
        try:
            solo = have.get((*ref, "solo"))
            pair = have.get((*ref, "pair"))
            if not solo or not pair:
                raise LookupError(f"no H/H-H of {r['ref_set']} {r['task']} seed {r['seed']}")
            key = (r["task"], solo, pair)
            if key not in cache:
                cache[key] = make_scorer(r["task"], solo, pair, float(limits[r["task"]]), a.fruit_skill)
            row = cache[key](r["folder"])
            pts = trace_points(row.get("trace"))
            rec.update(
                status="scored",
                success=row.get("success"),
                observed_s=num(row.get("observed_s")),
                AUC=num(row.get("AUC")),
                S=num(row.get("S")),
                B=num(row.get("B")),
                A_H_s=num(row.get("A_H")),
                horizon_s=row.get("horizon_s"),
                trace_points=len(pts),
                trace=pts,
                trace_sha256=hashlib.sha256(json.dumps(pts).encode()).hexdigest(),
            )
        except Exception as e:
            rec.update(status="error", error=f"{type(e).__name__}: {e}", trace_tb=traceback.format_exc()[-1500:])
        out.append(rec)
        print(
            f"{rec['set']:>10s} {rec['task']:>12s} {rec['seed']:>4d} {rec['condition']:5s} ref {rec['ref_set']:>10s} "
            f"{rec.get('status')} AUC {rec.get('AUC')} S {rec.get('S')} B {rec.get('B')} {rec.get('error', '')}",
            flush=True,
        )
    a.out.write_text(json.dumps(out, indent=1, default=str) + "\n")
    bad = [r for r in out if r.get("status") != "scored"]
    if not out or bad:
        print(f"FAILED: {len(bad)} of {len(out)} runs not scored", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
