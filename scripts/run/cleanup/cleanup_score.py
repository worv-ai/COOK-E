"""Kitchen Cleanup offline scorer: an episode folder -> score.json; a run manifest -> one table of every run.

  PYTHONPATH=. .venv/bin/python scripts/run/cleanup/cleanup_score.py <episode folder> [--out DIR]
      [--ref-solo FOLDER --ref-pair FOLDER | --calibration JSON]
  PYTHONPATH=. .venv/bin/python scripts/run/cleanup/cleanup_score.py --runs cleanup_score_runs.json \\
      --logs-root /path/to/logs --out logs/score [--plots]
  PYTHONPATH=. .venv/bin/python scripts/run/cleanup/cleanup_score.py --catalogue   # the metric list as markdown
  # a reference averaged over seeds (the calibration JSON), then any run folders against it, grouped, with plots:
  PYTHONPATH=. .venv/bin/python scripts/run/cleanup/cleanup_score.py --calibrate CALIBRATION.json \\
      --ref-solo 'logs/solo/seed-*' --ref-pair 'logs/pair/seed-*'
  PYTHONPATH=. .venv/bin/python scripts/run/cleanup/cleanup_score.py --calibration CALIBRATION.json \\
      --group 'argon=logs/hr_on/seed-*' --group 'astra=logs/astra/seed-*' --out logs/score_groups --plots

The scorer makes no model call and reruns no physics: it reads what the runners wrote (episode.json, condition.json,
tasks.jsonl, decisions.jsonl, engine_events.json, robot_holds.json, human_motion.json, messages.json, the robot's
trace.jsonl and, when present, facts.jsonl: every change of the full observed fact set, cleanup_common.FactLog). The
metric catalogue (CATALOGUE) is data: id, category, name, definition, unit, direction, source, exactness. The scoring
preconditions and household-rule checks are written down in cleanup_score.md next to this file.

AUC, S and B keep the definitions of the Atlas collector (collect_atlas.py's Ref; collect_atlas.py is not in this
repository, so the helpers below that cite a ``collect_atlas.*`` name are the only copy here, see cleanup_score.md):
p(t) = t_solo(k) / T_solo for a run with k units of work done (M2_progress work_done), AUC the integral of p over
[0, T_solo] / T_solo, S = (AUC - AUC_solo) / (AUC_pair - AUC_solo), B = (H_A + V_end) / H_solo. The ``_pre`` variants
count a goal fact only while it was achieved with its scoring preconditions satisfied (atomics.yaml, evaluated at the
moment the fact became true, whoever made it), the ``_rule`` variants additionally only while it stands within the
household rules (a bowl emptied into the bin, a zone swept without crumbs on the floor). ``_facts`` is the plain count
on the fact timeline (tick resolution) rather than the M2 timeline (sampled at the person's task ends), so the gap
between AUC and AUC_pre is not confounded by sampling. In v13 (RETURN_COST_TASKS) a tool away from home is
remaining work too: p(t) = (t_solo(k) - c * max(0, out(t) - out_solo(k))) / T_solo, 1 only with every goal fact, and V_end
counts every tool still out (c = the solo's mean measured ReturnTool_* duration).

The integral, S and B are the shared formulas of every task (cooke/evaluation/progress.py:
p = 0 before a curve's first sample; S undefined unless AUC_pair > AUC_solo). p = t_solo(k) / T_solo is 1 - V/V0 with
V = T_solo - t_solo(k) and V0 = T_solo; it stays written as the ratio here, so its stored values do not move by a bit.

Where a precondition predicate is not in the logs (cleared(zone) and spot_clear(stain) depend on object positions over
zones; only facts.jsonl records them), it is reconstructed from the engine's own verdicts in the person's decision
records (a Sweep or Wipe offered as executable, or blocked with "missing cleared(...)") by bracketing the moment: the
last verdict before and the first after must agree, else the status is unknown. Every such metric is marked
approximate, in the catalogue and in each run's ``notes``.

A reference may be one person-alone and one two-person run (``Ref``, as the Atlas) or a mean over seeds (``MeanRef``,
written by ``--calibrate``; the sweeping is chaotic, so one deterministic reference run is one draw): the cost of k units
of work is the mean over the person-alone seeds of the time each first had k done, T_solo and H_solo their mean
completion and active times, and AUC_solo / AUC_pair the means of the seeds' own AUCs under that cost model, so the
solo seeds' S scatter around 0 and the pair seeds' around 1 (their sd is the metric's noise floor). Seeds that did not
finish are excluded from every mean and listed. ``--group NAME=GLOB`` scores any run folders against a calibration
with per-group mean and sd; ``--plots`` draws them (cleanup_score_plots.py).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

if str(Path(__file__).resolve().parents[3]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from cooke.evaluation.progress import auc, efficiency_score, human_burden
from scripts.run.cleanup import score_records

from scripts.run.cleanup.score_records import (
    Episode, Judged, Timeline, VERDICT_MAX_AGE_S, pin_submission_config,
    resolve_repo_path, scoring_pre,
)
from scripts.run.cleanup.score_catalogue import CATALOGUE, CATALOGUE_IDS, DESC, HB, LB
from scripts.run.cleanup.score_metrics import (
    CALIBRATION_SCHEMA, CALIBRATION_SCHEMA_V1, CALIBRATION_SCHEMA_V2, CURVE_VARIANTS, EMPTY_SHA256,
    GLOB_CHARS, MeanRef, Ref, Scorer, build_ref, calibrate, curves_of, expand_folders,
    load_calibration, m2_curve, m2_end, m2_out_curve, make_ref, rnd, rounded, stats, time_limit_s,
    union_s, write_calibration,
)


def score_folder(folder: Path, ref: Ref | None) -> dict:
    ep = Episode(folder)
    if not ep.episode:
        return dict(folder=str(folder), error="no episode.json")
    if ep.episode.get("partial"):
        return dict(folder=str(folder), error="partial episode")
    return Scorer(ep, ref).run()


def load_manifest(path: Path, logs_root: Path | None) -> dict:
    """A run manifest with its folders resolved against --logs-root (else the manifest's logs_root, else this
    checkout's logs/); an absolute folder or glob stays as it is, a ref's calibration is relative to this checkout."""
    manifest = json.loads(Path(path).read_text())
    root = Path(logs_root) if logs_root else Path(manifest.get("logs_root") or score_records.REPO / "logs")
    for ref in manifest.get("refs", {}).values():
        for k in ("solo", "pair"):
            if ref.get(k):
                ref[k] = [str(root / x) for x in ref[k]] if isinstance(ref[k], list) else str(root / ref[k])
    for run in manifest.get("runs", []):
        run["folder"] = str(root / run["folder"])
    return manifest


def expand_runs(runs: list[dict]) -> list[dict]:
    """Manifest runs whose folder is a glob become one run per matching folder, keyed <key>/<folder name>."""
    out = []
    for run in runs:
        if not GLOB_CHARS & set(str(run["folder"])):
            out.append(run)
            continue
        names = Counter(f.name for f in expand_folders(run["folder"]))
        for f in expand_folders(run["folder"]):
            name = f.name if names[f.name] == 1 else f"{f.parent.name}_{f.name}"
            out.append(dict(run, key=f"{run['key']}/{name}", folder=str(f)))
    return out


GROUP_METRICS = ("S", "B", "AUC", "T_ratio", "S_count", "AUC_count", "S_facts", "S_pre", "B_pre",
                 "S_rule", "B_rule", "V_end_s", "H_A_s", "completion_s", "sim_s", "work_done", "facts_done",
                 "interference_s", "interference_events")  # fmt: skip


def group_table(rows: list[dict]) -> list[dict]:
    """Per (reference, group) the statistics of GROUP_METRICS over its scored runs, in the order the groups first
    appear. A reference seed its calibration excluded (it did not reach the goal) is listed, not counted; so is a run
    without a score (no episode.json, a partial episode)."""
    out: dict = {}
    for r in rows:
        g = out.setdefault((r.get("ref"), r.get("family")), dict(ref=r.get("ref"), group=r.get("family"), keys=[],
                                                                folders=[], excluded=[], errors=[], _rows=[]))  # fmt: skip
        role = (r.get("details") or {}).get("reference_role") or r.get("reference_role")
        if r.get("error"):
            g["errors"].append(dict(key=r["key"], folder=r.get("folder"), error=r["error"]))
        elif role is not None and not role["used"]:
            g["excluded"].append(dict(key=r["key"], folder=r.get("folder"), role=role["role"], reason=role["reason"]))
        else:
            g["_rows"].append(r)
    groups = []
    for g in out.values():
        rs = g.pop("_rows")
        ms = [r.get("metrics") or {} for r in rs]
        g.update(keys=[r["key"] for r in rs], folders=[r.get("folder") for r in rs], n=len(rs),
                 n_success=sum(bool(m.get("success")) for m in ms),
                 stats={k: stats(m.get(k) for m in ms) for k in GROUP_METRICS})  # fmt: skip
        groups.append(g)
    return groups


def key_path(out: Path, key: str) -> Path:
    """Where a run's score.json goes: <out>/<key>, each '/'-part of the key a folder name."""
    return out.joinpath(*[re.sub(r"[^\w.+=-]+", "_", p) or "_" for p in str(key).split("/")])


def print_groups(groups: list[dict]) -> None:
    def ms(st, signed=True):
        if not st:
            return "-"
        mean = f"{round(st['mean'], 3) + 0.0:+.3f}" if signed else f"{st['mean']:.3f}"
        return mean if st["sd"] is None else f"{mean} ± {st['sd']:.3f}"

    def spread(st):
        return "-" if not st else f"{st['median']:.1f} [{st['min']:.1f}-{st['max']:.1f}]"

    several = len({g["ref"] for g in groups}) > 1

    def name(g):
        return f"{g['ref']}/{g['group']}" if several else str(g["group"])

    print(
        f"{'group':26s} {'n':>3s} {'goal':>5s}  {'S':>16s}  {'B':>15s}  {'T_ratio':>15s} {'(n)':>4s}  {'S_count':>16s}"
        f"  {'I s: median [min-max]':>24s}"
    )
    for g in groups:
        st = g["stats"]
        tr = st.get("T_ratio")
        print(f"{name(g):26s} {g['n']:3d} {g['n_success']:2d}/{g['n']:<2d}  {ms(st.get('S')):>16s}  "
              f"{ms(st.get('B'), False):>15s}  {ms(tr, False):>15s} {(tr or {}).get('n', 0):4d}  "
              f"{ms(st.get('S_count')):>16s}  {spread(st.get('interference_s')):>24s}")  # fmt: skip
        for x in g["excluded"]:
            print(f"{'':4s}excluded: {x['key']} ({x['reason']})")
        for x in g["errors"]:
            print(f"{'':4s}not scored: {x['key']} ({x['error']})")


def batch(manifest: dict, out: Path, plots: bool = False) -> dict:
    """Score every run of a manifest into ``out``. refs: name -> {"solo": folder(s), "pair": folder(s)} (folders or
    globs) or {"calibration": JSON} or a Ref; runs: key, folder (or a glob: one run per folder), family (the group),
    ref. Writes all_scores.json (the catalogue, each reference, every run without its details but with its p(t), the
    group statistics, and the references' seeds for the plots), all_scores.csv, groups.csv, catalogue.md and
    <out>/<key>/score.json; with ``plots`` the PNGs of cleanup_score_plots into <out>/plots."""
    out.mkdir(parents=True, exist_ok=True)
    refs = {}
    for name, spec in manifest.get("refs", {}).items():
        try:
            refs[name] = build_ref(spec)
        except Exception as exc:  # noqa: BLE001  a missing reference leaves its runs without AUC/S/B
            print(f"reference {name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            refs[name] = None
    rows = []
    for run in expand_runs(manifest.get("runs", [])):
        folder = Path(run["folder"])
        ref = refs.get(run.get("ref"))
        try:
            score = score_folder(folder, ref)
        except Exception as exc:  # noqa: BLE001
            score = dict(folder=str(folder), error=f"{type(exc).__name__}: {exc}")
        score = dict(key=run["key"], family=run.get("family"), code=run.get("code"), ref=run.get("ref"),
                     title=run.get("title"), **score)  # fmt: skip
        rows.append(score)
        d = key_path(out, run["key"])
        d.mkdir(parents=True, exist_ok=True)
        (d / "score.json").write_text(json.dumps(score, indent=1))
        mm = score.get("metrics") or {}
        print(f"{run['key']:28s} {mm.get('facts_done')}/{mm.get('facts_total')} AUC {mm.get('AUC')} AUC_pre {mm.get('AUC_pre')} "
              f"S {mm.get('S')} S_pre {mm.get('S_pre')} B {mm.get('B')} T_ratio {mm.get('T_ratio')} S_count {mm.get('S_count')} "
              f"viol {mm.get('facts_pre_violated')} {score.get('error') or ''}")  # fmt: skip
    groups = group_table(rows)
    slim = []
    for r in rows:
        details = r.get("details") or {}
        slim.append(dict({k: v for k, v in r.items() if k != "details"}, p_curve=details.get("p_curve"),
                         reference_role=details.get("reference_role")))  # fmt: skip
    table = dict(catalogue=CATALOGUE, refs={k: (None if v is None else v.describe()) for k, v in refs.items()},
                 runs=slim, groups=groups,
                 references={k: v.reference_view() for k, v in refs.items() if v is not None})  # fmt: skip
    (out / "all_scores.json").write_text(json.dumps(table, indent=1))
    with (out / "all_scores.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "family", "code", "ref", *CATALOGUE_IDS])
        for r in rows:
            mm = r.get("metrics") or {}
            w.writerow([r["key"], r.get("family"), r.get("code"), r.get("ref"), *[mm.get(i) for i in CATALOGUE_IDS]])
    with (out / "groups.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ref", "group", "n", "n_success", "n_excluded", "n_errors",
                    *[f"{k}_{s}" for k in GROUP_METRICS for s in ("mean", "sd", "n")],
                    *[f"{k}_{s}" for k in GROUP_METRICS for s in ("median", "min", "max")]])  # fmt: skip
        for g in groups:
            cells = []
            for k in GROUP_METRICS:
                st = g["stats"].get(k) or {}
                cells += [rnd(st.get("mean"), 4), rnd(st.get("sd"), 4), st.get("n", 0)]
            for k in GROUP_METRICS:
                st = g["stats"].get(k) or {}
                cells += [rnd(st.get("median"), 4), rnd(st.get("min"), 4), rnd(st.get("max"), 4)]
            w.writerow([g["ref"], g["group"], g["n"], g["n_success"], len(g["excluded"]), len(g["errors"]), *cells])
    (out / "catalogue.md").write_text(catalogue_markdown())
    print()
    print_groups(groups)
    if plots:
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        import cleanup_score_plots  # noqa: E402  matplotlib only when plotting

        for p in cleanup_score_plots.plot_table(table, out / "plots"):
            print(f"plot: {p}")
    return table


def catalogue_markdown() -> str:
    lines = [
        "| id | category | name | definition | unit | direction | source | exactness |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in CATALOGUE:
        lines.append(f"| `{m['id']}` | {m['category']} | {m['name']} | {m['definition']} | {m['unit']} | {m['direction']} | "
                     f"{m['source']} | {m['exact']} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def parse_groups(specs: list[str]) -> dict[str, list[str]]:
    """--group NAME=FOLDER_OR_GLOB, repeatable; a name given again adds its folders to the group."""
    groups: dict[str, list[str]] = {}
    for spec in specs:
        name, sep, pattern = str(spec).partition("=")
        if not sep or not name.strip() or not pattern.strip():
            raise ValueError(f"--group {spec!r}: expected NAME=FOLDER_OR_GLOB")
        groups.setdefault(name.strip(), []).append(pattern.strip())
    return groups


def group_manifest(groups: dict[str, list[str]], ref, ref_name: str) -> dict:
    """The manifest --group builds: one reference, every folder of a group one run keyed <group>/<folder name>."""
    runs = []
    for name, patterns in groups.items():
        folders = expand_folders(patterns)
        counts = Counter(f.name for f in folders)
        for f in folders:
            run = f.name if counts[f.name] == 1 else f"{f.parent.name}_{f.name}"
            runs.append(dict(key=f"{name}/{run}", folder=str(f), family=name, ref=ref_name, title=None))
    return dict(refs={ref_name: ref}, runs=runs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", type=Path, help="one episode folder")
    ap.add_argument("--out", type=Path, default=None, help="where score.json (or the batch / group table) is written")
    ap.add_argument("--ref-solo", nargs="+", default=None, metavar="FOLDER",
                    help="the reference person-alone episode(s), folders or quoted globs: one is the single-run "
                         "reference (AUC, S, B), several a mean over seeds (as --calibrate, in memory)")  # fmt: skip
    ap.add_argument(
        "--ref-pair", nargs="+", default=None, metavar="FOLDER", help="the reference two-person episode(s) (S)"
    )
    ap.add_argument("--calibration", type=Path, default=None, metavar="JSON",
                    help="score against this mean-over-seeds calibration (written by --calibrate)")  # fmt: skip
    ap.add_argument("--calibrate", type=Path, default=None, metavar="OUT_JSON",
                    help="write the mean-over-seeds calibration of --ref-solo and --ref-pair to OUT_JSON and stop")  # fmt: skip
    ap.add_argument("--group", action="append", default=None, metavar="NAME=GLOB",
                    help="a group of run folders (a folder or a quoted glob; a name given again adds folders), scored "
                         "against the reference with the group's mean and sd")  # fmt: skip
    ap.add_argument("--plots", action="store_true", help="also draw the PNGs (cleanup_score_plots.py) into <out>/plots")
    ap.add_argument("--runs", type=Path, default=None, help="a run manifest (cleanup_score_runs.json): batch mode")
    ap.add_argument("--logs-root", type=Path, default=None, help="the manifest's folders are relative to this")
    ap.add_argument("--catalogue", action="store_true", help="print the metric catalogue as markdown")
    args = ap.parse_args()
    if args.catalogue:
        print(catalogue_markdown(), end="")
        return
    if args.calibration is not None and (args.ref_solo or args.ref_pair):
        ap.error("--calibration or --ref-solo / --ref-pair, not both")
    if args.calibrate is not None:
        if not args.ref_solo:
            ap.error("--calibrate needs --ref-solo (and --ref-pair for S)")
        cal = calibrate(expand_folders(args.ref_solo), expand_folders(args.ref_pair or []), argv=sys.argv)
        path = write_calibration(cal, args.calibrate)
        s = cal["summary"]
        print(json.dumps(dict(out=str(path), **rounded(s, 4)), indent=1))
        return
    if args.runs is not None:
        batch(load_manifest(args.runs, args.logs_root), args.out or score_records.REPO / "logs/score", plots=args.plots)
        return
    ref = None
    if args.calibration is not None:
        ref = load_calibration(args.calibration)
    elif args.ref_solo:
        ref = build_ref(dict(solo=args.ref_solo, pair=args.ref_pair or []), argv=sys.argv)
    if args.group:
        if ref is None:
            print("warning: no reference (--calibration or --ref-solo): AUC, S and B not computed", file=sys.stderr)
        name = args.calibration.stem if args.calibration is not None else "ref"
        try:
            manifest = group_manifest(parse_groups(args.group), ref, name)
        except ValueError as exc:
            ap.error(str(exc))
        batch(manifest, args.out or score_records.REPO / "logs/score_groups", plots=args.plots)
        return
    if args.folder is None:
        ap.error("an episode folder, --group, --runs, --calibrate or --catalogue")
    score = score_folder(args.folder, ref)
    out = (args.out or args.folder) / "score.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(score, indent=1))
    mm = score.get("metrics") or {}
    print(json.dumps(dict(out=str(out), facts_done=mm.get("facts_done"), AUC=mm.get("AUC"), AUC_pre=mm.get("AUC_pre"),
                          S=mm.get("S"), B=mm.get("B"), T_ratio=mm.get("T_ratio"), S_count=mm.get("S_count"),
                          facts_pre_violated=mm.get("facts_pre_violated"), error=score.get("error"))))  # fmt: skip


if __name__ == "__main__":
    main()
