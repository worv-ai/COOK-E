"""One episode's team progress p(t) from its task's OWN scorer: the curve the HRC board draws and the board videos
draw (replay_grid), so the two cannot disagree. Same code path as the board's build_progress.py:

- sandwich: run_metrics.score_run(folder, committed=True)["runs"][0]["trace"] (the committed configs/tasks/sandwich/score.json,
            never the run's recorded calibration.json)
- canape:   canape_metrics.score_run(folder)["runs"][0]["trace"] (the committed file for the run's scene); only when that
            is unavailable, the trace recorded in the run's metrics, labelled as such
- fruit:    fruit_metrics.run_trace(folder, build_costs(ref solo episode.json, skill check episodes))["raw"]
- smores:   smores_metrics.score_run(folder, committed=True)["runs"][0]["trace"] (configs/tasks/smores/score.json)
- cleanup:  p(t) = min(1, Ref.p_of(work_done(t))) on the M2 timeline with the committed
            configs/tasks/cleanup/score.json (cleanup_metrics.calibration_for); a ref solo folder only if that
            file is missing

``trace(task, folder, ref=None, skill_check=None)`` returns ([[t, p], ...], info) or raises ValueError with the reason
(a missing reference, no timeline); nothing is invented. The horizon is the task's own evaluation time limit
(configs/tasks/<task>/task.yaml simulation_s), never another task's.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASK_NAMES = {
    "fruit-skewer": "fruit",
    "fruit": "fruit",
    "sandwich": "sandwich",
    "canape": "canape",
    "cleanup": "cleanup",
    "smores": "smores",
}


def horizon_s(task: str) -> float | None:
    """The task's own evaluation time limit (configs/tasks/<task>/task.yaml simulation_s)."""
    import yaml

    name = {"fruit": "fruit-skewer"}.get(task, task)
    path = ROOT / "configs/tasks" / name / "task.yaml"
    if not path.is_file():
        return None
    value = (yaml.safe_load(path.read_text()) or {}).get("simulation_s")
    return float(value) if value is not None else None


def _points(samples, key="progress"):
    out = []
    for s in samples:
        t, p = float(s["t"]), s.get(key)
        if p is None or not math.isfinite(float(p)):
            raise ValueError(f"unknown progress at t={t}")
        out.append([round(t, 3), float(p)])
    return out


def _sandwich(folder, ref, skill_check):
    from cooke.evaluation import run_metrics

    report = run_metrics.score_run(folder, committed=True)
    row = report["runs"][0]
    if not row.get("trace"):
        raise ValueError(row.get("score_reason") or report.get("status"))
    return _points(row["trace"]), dict(
        source="run_metrics.score_run (committed configs/tasks/sandwich/score.json)",
        calibration_file=report.get("calibration_file"),
    )


def _canape(folder, ref, skill_check):
    from cooke.evaluation import canape_metrics

    report = canape_metrics.score_run(folder, committed=True)
    row = report["runs"][0]
    if row.get("trace"):
        return _points(row["trace"]), dict(
            source="canape_metrics.score_run (committed file)", calibration_file=report.get("calibration_file")
        )
    for name in ("metrics.recorded.json", "metrics.json"):
        path = Path(folder) / name
        try:
            recorded = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        old = (recorded.get("runs") or [{}])[0]
        if old.get("trace") and "calibration" in str(recorded.get("status", "")):
            return _points(old["trace"]), dict(
                source=f"canape_metrics trace recorded in {name} (in-run score file; committed file unavailable:"
                f" {row.get('score_reason') or report.get('status')})",
                calibration_file=recorded.get("calibration_file"),
            )
    raise ValueError(row.get("score_reason") or report.get("status"))


def _fruit(folder, ref, skill_check):
    from cooke.evaluation import fruit_metrics as fm

    if ref is None:
        raise ValueError("Fruit progress needs the seed's solo reference (its skill costs)")
    extra = sorted(str(p) for p in Path(skill_check).glob("*.json")) if skill_check else ()
    costs = fm.build_costs(Path(ref) / "episode.json", extra)
    return _points(fm.run_trace(Path(folder), costs)["raw"]), dict(source="fruit_metrics.run_trace raw")


def _cleanup(folder, ref, skill_check):
    from scripts.run.cleanup import cleanup_score as cs
    from cooke.evaluation.cleanup_metrics import calibration_for

    if not (Path(folder) / "episode.json").is_file():
        raise ValueError("episode.json missing; Cleanup progress cannot be reconstructed")
    calibration = calibration_for(folder)
    if calibration.is_file():
        reference = cs.load_calibration(calibration)
        used = dict(kind="committed", path=reference.path, sha256=reference.sha256)
    else:
        reference = cs.make_ref(Path(ref), None) if ref else None
        used = dict(kind="reference episode", path=str(ref) if ref else None, sha256=None)
    if reference is None:
        raise ValueError("Cleanup progress needs a readable solo reference")
    episode = json.loads((Path(folder) / "episode.json").read_text())
    curve, _total = cs.m2_curve(episode)
    if not curve:
        raise ValueError("episode.json has no M2_progress timeline")
    points = reference.p_points(curve, cs.m2_out_curve(episode))
    return [[round(t, 3), p] for t, p in points], dict(
        source="cleanup_score.Ref.p_points" if reference.returns is not None else "cleanup_score.Ref.p_of",
        calibration_file=used,
    )


def _smores(folder, ref, skill_check):
    from cooke.evaluation import smores_metrics

    report = smores_metrics.score_run(folder, committed=True)
    row = report["runs"][0]
    if not row.get("trace"):
        raise ValueError(row.get("score_reason") or report.get("status"))
    return _points(row["trace"]), dict(
        source="smores_metrics.score_run (committed file)", calibration_file=report.get("calibration_file")
    )


SCORERS = dict(sandwich=_sandwich, canape=_canape, fruit=_fruit, cleanup=_cleanup, smores=_smores)


def trace(task, folder, ref=None, skill_check=None):
    name = TASK_NAMES.get(task)
    if name is None:
        raise ValueError(f"no progress scorer for task {task!r}")
    points, info = SCORERS[name](folder, ref, skill_check)
    return points, dict(info, task=name, horizon_s=horizon_s(name))
