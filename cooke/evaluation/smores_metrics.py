"""S'mores scores: progress p(t) = 1 - V(t)/V0 from the measured state, AUC, S and B, as the other tasks score.

Work model (configs/tasks/smores/score.json, built by :func:`calibrate` from the one-human reference): the mean
duration of each forward step in that run (TakeLoadedSkewer, PlaceOnRack, RemoveFromRack, AssembleSkewer,
PlaceBottomCracker, PlaceChocolate, PlaceTopCracker). V(state) is the work still needed for the task's s'mores
(the score file's ``target``: 3; the recipe has no top cracker, so no PlaceTopCracker step and no top part):

- per slot, each of bottom / chocolate / top not yet in place costs its step; a slot without its marshmallow costs
  AssembleSkewer;
- the slots still missing a marshmallow need that many rods: each takes the most advanced usable rod first, crediting
  what that rod already has (picked up: TakeLoadedSkewer; on the rack: + PlaceOnRack; removed with a good roast:
  + RemoveFromRack). A fallen or over-roasted rod is no use. Roasting itself is a process, not work.

The state comes from episode.json goal_progress (run.py records every change of the slot checks and rod phases), so
the robot's work counts as the person's does. V0 is the empty state's V; on success V = 0.
AUC = integral of p over [0, horizon] / horizon (the last state held to the horizon; an episode beyond it is cut);
S = (AUC - AUC_one_human) / (AUC_two_humans - AUC_one_human); B = (H_s + V_end) / H_one_human, H_s the person's
(actor 0's) step time: every atomic he ran, forward or recovery, plus a step still running at the end.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .progress import efficiency_score, human_burden, progress, progress_auc

ROOT = Path(__file__).resolve().parents[2]
SCORE_FILE = ROOT / "configs/tasks/smores/score.json"
SCHEMA = "smores_metrics/1"
FORWARD = ("TakeLoadedSkewer", "PlaceOnRack", "RemoveFromRack", "AssembleSkewer", "PlaceBottomCracker",
           "PlaceChocolate", "PlaceTopCracker")  # fmt: skip
SLOT_PARTS = (("bottom", "PlaceBottomCracker"), ("chocolate", "PlaceChocolate"), ("top", "PlaceTopCracker"))
REASON = "scores pending: S'mores has no score file yet (configs/tasks/smores/score.json)"


def remaining_work(state, cost, n=4):
    """V(state) in seconds (module docstring). ``state``: a goal_progress row (slots, rods) or None (empty). ``n``:
    the task's number of s'mores. A slot part whose step has no cost is not part of the recipe (no top cracker)."""
    slots = (state or {}).get("slots") or {}
    rods = (state or {}).get("rods") or {}
    total, assembled = 0.0, 0
    for s in range(1, n + 1):
        bottom, chocolate, marsh, top = slots.get(str(s), [False] * 4)
        total += sum(
            cost[step] for (_, step), done in zip(SLOT_PARTS, (bottom, chocolate, top)) if not done and step in cost
        )
        if marsh:
            assembled += 1
        else:
            total += cost["AssembleSkewer"]
    need = n - assembled
    rod_full = cost["TakeLoadedSkewer"] + cost["PlaceOnRack"] + cost["RemoveFromRack"]
    credits = []
    for phase, roast_ok, fallen in rods.values():
        if fallen or roast_ok is False or phase in ("assembled", "discarded", "displaced"):
            continue
        credit = {"held_loaded": cost["TakeLoadedSkewer"], "on_rack": cost["TakeLoadedSkewer"] + cost["PlaceOnRack"],
                  "held_removed": rod_full, "parked": rod_full}.get(phase, 0.0)  # fmt: skip
        credits.append(credit)
    credits.sort(reverse=True)
    for k in range(need):
        total += rod_full - (credits[k] if k < len(credits) else 0.0)
    return total


def _file(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def trace(episode, cost, v0, horizon, n=4):
    """[{t, progress, V_s}] from goal_progress, starting at t = 0 (the empty state until the first record)."""
    rows = [row for row in episode.get("goal_progress") or [] if "slots" in row]
    out = [dict(t=0.0, progress=0.0, V_s=v0)]
    for row in rows:
        t = float(row["t"])
        if t > horizon:
            break
        v = 0.0 if row.get("native_satisfied") and row.get("shared_satisfied") else remaining_work(row, cost, n)
        sample = dict(t=round(t, 3), progress=progress(v, v0), V_s=round(v, 3))
        if sample["t"] <= out[-1]["t"]:
            out[-1] = dict(sample, t=out[-1]["t"])
        else:
            out.append(sample)
    if episode.get("success"):
        end = min(float(episode.get("sim_s") or 0.0), horizon)
        if out[-1]["V_s"] > 0 and end > out[-1]["t"]:
            out.append(dict(t=round(end, 3), progress=1.0, V_s=0.0))
    return out


def person_time(episode, actor="0", horizon=None):
    """H_s: actor 0's step time (forward and recovery atomics) plus a step still running at the end, counted up to the
    horizon (an episode beyond it is scored on its first ``horizon`` seconds, as p(t))."""
    end = float(episode.get("sim_s") or 0.0)
    end = min(end, float(horizon)) if horizon is not None else end
    rows = [r for r in episode.get("atomic_results") or [] if str(r.get("actor", r.get("actor_id", "0"))) == actor]
    spans = [(float(r["t_start"]), float(r["t_end"])) for r in rows if "t_start" in r and "t_end" in r]
    active = episode.get("active_atomic")
    if active and active.get("t_start") is not None and episode.get("sim_s") is not None:
        spans.append((float(active["t_start"]), float(episode["sim_s"])))
    return sum(max(0.0, min(b, end) - a) for a, b in spans)


def _measure(folder, cost, v0, horizon, n=4):
    episode = json.loads((Path(folder) / "episode.json").read_text())
    samples = trace(episode, cost, v0, horizon, n)
    end = min(float(episode.get("sim_s") or 0.0), horizon)
    metric = progress_auc(samples, horizon, coverage_end_s=max(end, samples[-1]["t"]), terminal_policy="hold_last")
    return episode, samples, metric


def score_run(folder, calibration=None, *, committed=False):
    """run_metrics' task scorer. S'mores keeps no score file in the run: in-run and offline both read the committed
    file (or an explicit ``calibration`` path), so ``committed`` changes nothing here; the report records which."""
    folder = Path(folder)
    if (folder / "episode.json").is_file():
        from .run_metrics import invalid_report
        from .validity import invalid_reason

        episode = json.loads((folder / "episode.json").read_text())
        if invalid_reason(episode) is not None:
            return invalid_report(folder, episode, invalid_reason(episode))
    path = Path(calibration) if calibration is not None and not isinstance(calibration, dict) else SCORE_FILE
    row = dict(run=str(folder), source=str(folder), success=None, observed_s=None, AUC=None, S=None, B=None, H_s=None,
               R_work_estimate_s=None, trace=[], notes=[])  # fmt: skip
    report = dict(schema=SCHEMA, status="unavailable", horizon_s=None, references=[], reference_verified=False,
                  progress_transform="identity", smoothing=False, runs=[row], calibration_file=None,
                  limitations=[])  # fmt: skip

    def unavailable(reason):
        row["score_reason"] = reason
        report["status"] = "unavailable: " + reason
        return report

    if isinstance(calibration, dict):
        config = calibration
        report["calibration_file"] = dict(kind="explicit", path=None, sha256=None)
    elif path.is_file():
        config = json.loads(path.read_text())
        report["calibration_file"] = dict(kind="explicit" if calibration is not None else "committed", **_file(path))
    else:
        return unavailable(REASON)
    if not (folder / "episode.json").is_file():
        return unavailable("episode.json missing; run has not finalized")
    cost, horizon, v0 = config["cost_s"], float(config["horizon_s"]), float(config["initial_cost_s"])
    n = int(config.get("target", 4))
    episode, samples, metric = _measure(folder, cost, v0, horizon, n)
    run_n = (episode.get("native_goal") or {}).get("N")
    if run_n is not None and int(run_n) != n:
        return unavailable(f"the score file is for {n} s'mores, the run made {run_n} (another recipe variant)")
    if not any("slots" in r for r in episode.get("goal_progress") or []):
        return unavailable("goal_progress has no measured state (recorded before the score's state record)")
    auc = metric["AUC"]
    solo, pair = config["AUC_one_human"], config["AUC_two_humans"]
    score = efficiency_score(auc, solo, pair)
    remaining = samples[-1]["V_s"]
    h = person_time(episode, horizon=horizon)
    burden = human_burden(h, remaining, float(config["H_one_human_s"]))
    row.update(success=episode.get("success") if isinstance(episode.get("success"), bool) else None,
               stop=episode.get("stop"), observed_s=episode.get("sim_s"), completed=(episode.get("native_goal") or {}
               ).get("completed"), AUC=auc, S=score, B=burden, H_s=h, R_work_estimate_s=remaining, trace=samples,
               human_burden_estimate=dict(B=burden, H_s=h, R_s=remaining), terminal_extension_s=metric["extension_s"],
               score_reason="S'mores step work model from the one-human reference; measured state; held terminal tail")  # fmt: skip
    if float(episode.get("sim_s") or 0.0) > horizon + 0.1:
        row["notes"].append(f"Episode ran {episode['sim_s']:.0f} s; scored on the first {horizon:.0f} s.")
    if (episode.get("people") or [None])[1:] or (episode.get("n_people") or 1) > 1:
        row["notes"].append("Two people: H_s is person 0 (actor 0).")
    report.update(status="diagnostic estimate", horizon_s=horizon, initial_cost_s=v0,
                  references=config.get("references", []), solo_completion_s=config["one_human_s"],
                  pair_completion_s=config["two_humans_s"], solo_active_s=config["H_one_human_s"],
                  limitations=config.get("limitations", []))  # fmt: skip
    return report


def calibrate(solo, pair, horizon_s, out=SCORE_FILE):
    """Build the score file from the one-human (``solo``) and two-human (``pair``) reference episode folders."""
    solo, pair = Path(solo), Path(pair)
    one = json.loads((solo / "episode.json").read_text())
    two = json.loads((pair / "episode.json").read_text())
    if not (one.get("success") and two.get("success")):
        raise ValueError("both references must have succeeded")
    n = int((one.get("native_goal") or {}).get("N") or 4)
    top = bool((one.get("recipe_options") or {}).get("top_cracker", True))
    forward = tuple(t for t in FORWARD if top or t != "PlaceTopCracker")
    durations = {}
    for r in one["atomic_results"]:
        if r.get("ok") and r["task"] in forward:
            durations.setdefault(r["task"], []).append(float(r["t_end"]) - float(r["t_start"]))
    missing = [t for t in forward if t not in durations]
    if missing:
        raise ValueError(f"the one-human reference has no finished {missing}")
    cost = {t: round(sum(v) / len(v), 4) for t, v in durations.items()}
    v0 = remaining_work(None, cost, n)
    config = dict(schema="smores_score/1", task="smores", target=n, top_cracker=top, cost_s=cost,
                  initial_cost_s=round(v0, 4), horizon_s=float(horizon_s), one_human_s=round(float(one["sim_s"]), 4),
                  two_humans_s=round(float(two["sim_s"]), 4))  # fmt: skip
    _, s1, m1 = _measure(solo, cost, v0, horizon_s, n)
    _, s2, m2 = _measure(pair, cost, v0, horizon_s, n)
    h1 = person_time(one, horizon=horizon_s)
    config.update(H_one_human_s=round(h1, 4), AUC_one_human=m1["AUC"], AUC_two_humans=m2["AUC"],
                  B_two_humans=(person_time(two, horizon=horizon_s) + s2[-1]["V_s"]) / h1,
                  cost_evidence={t: dict(n=len(v), durations_s=[round(x, 3) for x in v]) for t, v in durations.items()},
                  references=[dict(name="one human", observed_s=config["one_human_s"], AUC=m1["AUC"],
                                   trace=[[s["t"], s["progress"]] for s in s1], episode=_file(solo / "episode.json")),
                              dict(name="two humans", observed_s=config["two_humans_s"], AUC=m2["AUC"],
                                   trace=[[s["t"], s["progress"]] for s in s2], episode=_file(pair / "episode.json"))],
                  limitations=["Step costs are the one-human run's mean step durations (walking and retreats included); "
                               "roasting is a process, not work; recovery work is not modelled in V.",
                               "One reference run per condition (the State Engine person is deterministic)."])  # fmt: skip
    Path(out).write_text(json.dumps(config, indent=1) + "\n")
    return config
