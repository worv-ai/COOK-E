"""Score recorded episodes at completion and before replay; no model or physics calls.

S and B use the versioned solo calibration and remain diagnostic estimates.
Physical success comes from the recorded State Engine, never from estimated work.
"""

import bisect
import hashlib
from importlib import import_module
import json
from pathlib import Path
import tempfile

from .progress import efficiency_score, human_burden, progress, progress_auc, reference_report
from .recipe_metrics import recorded_work
from .validity import invalid_reason, physics_failure

CALIBRATION = Path(__file__).resolve().parents[2] / "configs/tasks/sandwich/score.json"
TASK_SCORERS = {
    "cleanup": "cleanup_metrics",
    "canape": "canape_metrics",
    "smores": "smores_metrics",
    "fruit-skewer": "fruit_metrics",
}


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def run_task(folder):
    """The task recorded beside an episode: benchmark.json, else case.json (campaign_run's write_case; Fruit's local
    launcher writes no benchmark.json), in the run folder, its parent or grandparent. Sandwich when absent."""
    for directory in (folder, folder.parent, folder.parent.parent):
        for path in (directory / "benchmark.json", directory / "case.json"):
            if path.is_file():
                record = json.loads(path.read_text())
                return record.get("task") or record.get("task_family") or "sandwich"
    return "sandwich"


def calibration_record(kind, path=None):
    """Which score file a report used: kind (explicit, recorded or committed), its path and sha256."""
    if path is None:
        return dict(kind=kind, path=None, sha256=None)
    return dict(kind=kind, path=str(path), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())


def top_needs_bread_states(sandwich):
    """True when recorded_work's estimate depends on the loose bread slices (the same tests as recorded_work): a valid
    bottom is down and no valid top is closed on it."""
    colours, toast = sandwich.get("bread_colours", []), sandwich.get("toast", [])
    valid = bool(sandwich.get("bottom")) and colours[:1] == ["brown"] and toast[:1] == ["light"]
    placed_top = bool(sandwich.get("top") and sandwich.get("closed")) and colours == ["brown", "brown"]
    return valid and not (placed_top and toast == ["light", "light"])


def invalid_report(folder, episode, reason):
    """The report of an invalid run (its physics failed, validity.py): no AUC, S, B or success, on every task. Never a
    normal timeout or a task failure; ``status`` and the row's ``score_reason`` say why."""
    folder = Path(folder)
    stop = episode.get("stop") if isinstance(episode.get("stop"), str) else episode.get("stopped")
    row = dict(
        run=str(folder),
        source=str(folder),
        success=None,
        observed_s=None,
        AUC=None,
        S=None,
        B=None,
        H_s=None,
        trace=[],
        stop=stop,
        invalid=True,
        infrastructure_interrupted=True,
        physics_failure=physics_failure(episode),
        score_reason=reason,
        notes=["The simulator's physics failed in this episode: the run is invalid and has no score."],
    )
    return dict(status=reason, invalid=True, horizon_s=None, references=[], limitations=[], runs=[row])


def score_run(folder, calibration=None, *, committed=False):
    """Score one finished episode.

    calibration: an explicit score config (scripts/run/sandwich/calibrate_score.py). Otherwise a run scoring itself (in-run) uses the copy
    recorded in the run (calibration.json); committed=True uses this checkout's committed score file instead, which is
    what every reported number (board, videos, tables, paper) uses, so they all agree. Canapé and Cleanup scorers
    always read this checkout's committed files when committed=True. report["calibration_file"] says which was used.
    Every task other than Sandwich goes to its own scorer (TASK_SCORERS); calibration never crosses tasks. Fruit:
    fruit_metrics.score_run with the committed configs/tasks/fruit-skewer/score.json (the run's own seed's
    references).
    """
    folder = Path(folder).resolve()
    if (folder / "episode.json").is_file():
        episode = json.loads((folder / "episode.json").read_text())
        reason = invalid_reason(episode)
        if reason is not None:
            return invalid_report(folder, episode, reason)
    module = TASK_SCORERS.get(run_task(folder))
    if module is not None:
        return import_module(f".{module}", __package__).score_run(folder, calibration, committed=committed)
    recorded = folder / "calibration.json"
    if calibration is not None:
        config, used = calibration, calibration_record("explicit")
    else:
        path = recorded if recorded.is_file() and not committed else CALIBRATION
        config = json.loads(path.read_text())
        used = calibration_record("recorded" if path == recorded else "committed", path)
    horizon, initial = config["horizon_s"], config["initial_cost_s"]
    report, row = reference_report(config, folder)
    report.update(calibration_label=config.get("label"), calibration_file=used, runs=[row], limitations=config["limitations"])

    def unavailable(reason):
        row["score_reason"] = reason
        report["status"] = "unavailable: " + reason
        return report

    if not (folder / "episode.json").is_file():
        return unavailable("episode.json missing; run has not finalized")
    episode = json.loads((folder / "episode.json").read_text())
    headline = (
        (episode.get("report") or {}).get("headline")
        or episode.get("engine", {}).get("headline")
        or episode.get("engine", {}).get("score", {})
    )
    success = headline.get("success", episode.get("success"))
    row["success"] = success if isinstance(success, bool) else None
    if row["success"] is None:
        row["notes"].append("The State Engine success outcome was not recorded.")
    row["stop"] = episode.get("stop")
    row["infrastructure_interrupted"] = str(row["stop"] or "").startswith("infra_error")
    if row["infrastructure_interrupted"]:
        row["notes"].append(
            "Infrastructure interrupted this episode; retain its partial diagnostic score separately from policy outcomes."
        )
    profile = episode.get("profile") or episode.get("engine", {}).get("profile", {})
    activity = episode.get("human_activity", {})
    if (folder / "activity.json").is_file():
        activity = json.loads((folder / "activity.json").read_text())
    actors = activity.get("actors", {})
    actor = actors.get("human", actors.get("0", {}))
    if actor:
        active = float(actor.get("active_work_s", 0)) + float(actor.get("recovery_s", 0))
        row.update(
            H_s=active,
            work_s=actor.get("active_work_s"),
            recovery_s=actor.get("recovery_s", 0),
            wait_s=actor.get("wait_s"),
            unknown_s=actor.get("unknown_s"),
            H_verified=actor.get("activity_verified", False),
            human_time_source="Recorder activity",
        )
        if not actor.get("activity_verified", False):
            row["notes"].append("Human activity has unclassified spans; B uses recorded work only.")
    else:
        active = episode.get("human_active_s")
        active = active[0] if isinstance(active, list) and active else active
        if isinstance(active, (float, int)):
            row.update(H_s=float(active), H_verified=False, human_time_source="legacy activity proxy")
        else:
            row["notes"].append("Human activity intervals are missing; B is unavailable.")
    if any(profile.get(k) != v for k, v in config["profile"].items()):
        return unavailable("recipe differs from the calibrated sandwich recipe")
    if episode.get("target_timeline"):
        return unavailable("changing recipe needs matching reference traces")
    if not (folder / "engine.jsonl").is_file():
        return unavailable("engine.jsonl missing; progress cannot be reconstructed")
    engine = rows(folder / "engine.jsonl")
    if not engine:
        return unavailable("engine.jsonl is empty")
    end = float(engine[-1]["t"] if engine[-1].get("final") else episode.get("sim_s", engine[-1]["t"]))
    row["observed_s"] = end
    if end < 0 or end > horizon + 0.1:
        return unavailable("episode duration exceeds this calibration's horizon")
    if headline.get("safety"):
        return unavailable("irreversible safety event needs timestamped reachability evidence")
    observations = sorted(
        (json.loads(p.read_text()) for p in (folder / "human").glob("decision-*/input.json")),
        key=lambda obs: obs.get("sim_time_s", 0),
    )
    times = [obs.get("sim_time_s", 0) for obs in observations]
    trace = [dict(t=0.0, V_s=initial, progress=0.0, reason="initial work estimate")]
    required = {config["profile"]["cheese"]: 1, **config["profile"]["fillings"]}
    for sample in engine:
        t = float(sample["t"])
        if not 0 <= t <= min(end, horizon):
            continue
        state = sample.get("state", {})
        sandwich = state.get("sandwich", sample.get("sandwich"))
        if sandwich is None:
            return unavailable("sandwich state missing from an engine sample")
        j = bisect.bisect_right(times, t) - 1
        if not state and j < 0 and top_needs_bread_states(sandwich):
            return unavailable(
                "bread states missing: engine rows have no state and no human/decision-*/input.json"
                f" covers t={t:.2f} s"
            )
        breads = observations[j].get("human_engine", {}).get("bread_states", {}) if j >= 0 else {}
        if state:
            breads = {
                name: dict(
                    location=state.get("where", {}).get(name, ""), toast=state.get("toast_levels", {}).get(name, 0)
                )
                for name in ("bread_3", "bread_5")
            }
        value, reason = recorded_work(
            sandwich, breads, config["weights_s"], initial, required=required, order=config["profile"].get("layers")
        )
        if "unmeasured" in reason and reason not in row["notes"]:
            row["notes"].append(reason)
        if (trace[-1]["V_s"], trace[-1]["reason"]) != (value, reason):
            trace.append(dict(t=t, V_s=value, progress=progress(value, initial), reason=reason))
    if row["success"] and end <= horizon + 1e-6:
        trace.append(
            dict(t=min(end, horizon), V_s=0.0, progress=1.0, status="served", reason="recorded State Engine success")
        )
    metric = progress_auc(trace, horizon, coverage_end_s=end, terminal_policy="hold_last")
    auc = metric["AUC"]
    solo, pair = (ref["AUC"] for ref in report["references"])
    score = efficiency_score(auc, solo, pair)
    remaining = trace[-1]["V_s"]
    burden = human_burden(row["H_s"], remaining, config["solo_active_s"])
    row.update(
        AUC=auc,
        S=score,
        B=burden,
        trace=trace,
        R_work_estimate_s=remaining,
        human_burden_estimate=dict(B=burden, H_s=row["H_s"], R_s=remaining),
        B_verified=None,
        reference_verified=False,
        terminal_extension_s=metric["extension_s"],
        score_reason="measured solo work model; raw progress; held terminal tail; unmatched layouts",
        cleanup_unmeasured=bool(row["notes"] and any("unmeasured" in note for note in row["notes"])),
    )
    return report


def write_metrics(folder, *, committed=False):
    """Always publish a result, including a reason when required evidence is absent. committed: see score_run."""
    folder = Path(folder)
    try:
        report = score_run(folder, committed=committed)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        reason = f"scoring failed: {type(exc).__name__}: {exc}"
        report = dict(
            status="unavailable: " + reason,
            horizon_s=300.0,
            references=[],
            limitations=[],
            runs=[
                dict(
                    run=str(folder.resolve()),
                    AUC=None,
                    S=None,
                    B=None,
                    H_s=None,
                    trace=[],
                    notes=[],
                    score_reason=reason,
                )
            ],
        )
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=folder, prefix=".metrics-", delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(folder / "metrics.json")
    row = report["runs"][0]
    lines = ["# Episode metrics", "", report["status"], "", "| Metric | Value |", "|---|---:|"]
    for name in ("success", "observed_s", "AUC", "S", "B", "H_s", "recovery_s", "wait_s", "R_work_estimate_s"):
        value = row.get(name)
        lines.append(f"| {name} | {value:.6f} |" if isinstance(value, float) else f"| {name} | {value} |")
    lines += ["", row.get("score_reason", ""), "", *["- " + note for note in report["limitations"] + row["notes"]]]
    (folder / "metrics.md").write_text("\n".join(lines) + "\n")
    print("METRICS", json.dumps({key: row.get(key) for key in ("AUC", "S", "B", "H_s", "score_reason")}), flush=True)
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--committed-calibration",
        action="store_true",
        help="score against this checkout's committed score file, not the run's recorded calibration.json",
    )
    args = parser.parse_args()
    write_metrics(args.folder, committed=args.committed_calibration)
