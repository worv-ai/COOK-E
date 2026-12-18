"""Fruit-skewer progress, AUC, S and burden in the flattened style.

Work-remaining model (the fruit counterpart of plot_sandwich_metrics.recorded_work): V(s) = the seconds the person alone
still needs from state s, planned as fruit_skewer.score.person_alone_plan does (every target skewer not yet on the plate
exactly is built from the skewer in his hand, a loaded skewer lying about, or a fresh one; pieces come off and go on at
the tip) but costed with per-step costs MEASURED from the solo person's own skills (:func:`build_costs`): PickSkewer,
SkewerPiece per fruit (falls back to the SkewerPiece median), TakeOffTop, ServeSkewer, the hand-offs, plus the pause
between two skills. V0 = V(start) for the target in force = the solo's total work. A loaded served skewer that no target
uses (an extra one, a wrong one, one with a banned item) is still work: exact success needs it off the plate, one
PickSkewer each (plan_4x4_fix's fix-up step; V is not 0 merely because every target is matched).

p(t) = 1 - V(s_t) / V0, decreases kept and not clipped (the current run_metrics: "Progress decreases are
retained"; an impossible state gets no credit, p = 0); AUC = (1/T) * integral of that step function to
the common horizon T (the last value held). The running maximum ("flattened") stays opt-in
(``smoothing="cumulative_max"``); S = (AUC_run - AUC_solo) / (AUC_pair - AUC_solo); burden
B = (human active work + V, both at T or at the end of a shorter run) / solo active work (activity.json,
episode_runtime.Recorder). T: 2 x the person-alone time on the layout (was a fixed 1000 s).
p, AUC, S and B are the shared formulas of every task (``progress.py``); this module computes Fruit's V(s), its trace
and its stored rounding (AUC 6 places, S and B 4).
"""

from __future__ import annotations

import itertools
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from cooke.evaluation.progress import auc, efficiency_score, human_burden, progress
from cooke.evaluation.validity import invalid_reason, physics_failure
from cooke.tasks.fruit_skewer.profile import SETUP_4X4
from collections import Counter

from cooke.tasks.fruit_skewer.score import (
    OFF_PLATE,
    SkewerState,
    _exact_matches,
    _strict_of,
    banned,
    keep_4x4,
    lcp,
    plan_4x4,
    satisfies,
    unmatched_served,
)

HOMES = ("board_person", "holder_person", "holder_shared")


def _his_stick(name: str) -> bool:
    """A stick the (first) person may use: skewer_person_<k>, or v4's shared skewer_<k>."""
    return name.startswith("skewer_person") or (name.startswith("skewer_") and name[7:].isdigit())


def _rows(episode: Mapping[str, Any]) -> list[dict]:
    if "skills" in (episode.get("human") or {}):
        return list(episode["human"]["skills"])
    if "skills" in episode:
        return list(episode["skills"])
    return list(episode.get("rows") or [])


def _durations(rows, passed_only: bool = True) -> dict[str, list]:
    per: dict[str, list] = {}
    for r in rows:
        if passed_only and not r.get("ok"):
            continue
        dur = float(r["t_end"]) - float(r["t_start"])
        if dur <= 0:
            continue
        task = str(r["task"])
        fam = task.partition("_")[0]
        per.setdefault(fam, []).append(dur)
        if fam == "SkewerPiece":
            per.setdefault("SkewerPiece_" + task.split("_", 1)[1].rsplit("_", 1)[0], []).append(dur)
    return per


def _gaps(rows) -> list[float]:
    rows = sorted(rows, key=lambda r: float(r["t_start"]))
    return [float(b["t_start"]) - float(a["t_end"]) for a, b in zip(rows, rows[1:])
            if 0 <= float(b["t_start"]) - float(a["t_end"]) < 5]  # fmt: skip


def build_costs(solo: Path, extra: Sequence[Path] = ()) -> dict:
    """Median sim seconds of the solo run's skills (``solo`` = its episode.json), per family and per fruit for
    SkewerPiece. Every solo skill counts, also one marked failed only for a knock: the solo finished the order exactly,
    so each of its skills is work it had to do (in one solo run, the 3rd piece and the 2nd serve brushed skewer_person_3 in
    the holder and were marked failed, but did their job). A family the solo never used (TakeOffTop, the hand-offs)
    comes from the passed skills of the ``extra`` episode jsons (the same person's skill check). A fruit the solo never
    threaded costs the solo's SkewerPiece median. The gap between two skills is the solo's median gap."""
    rows = _rows(json.loads(Path(solo).read_text()))
    per = _durations(rows, passed_only=False)
    src = {k: "solo" for k in per}
    extra_rows = [r for f in extra for r in _rows(json.loads(Path(f).read_text()))]
    for k, v in _durations(extra_rows).items():
        if k not in per and not k.startswith("SkewerPiece_"):
            per[k], src[k] = v, "skill check"
    gaps = _gaps(rows)
    return dict(version=1, median_s={k: round(statistics.median(v), 2) for k, v in sorted(per.items())},
                gap_s=round(statistics.median(gaps), 2) if gaps else 0.6,
                counts={k: len(v) for k, v in sorted(per.items())}, source={k: src[k] for k in sorted(src)},
                solo_episode=str(solo), extra_episodes=[str(f) for f in extra],
                note="median sim seconds: every solo skill, passed skill-check skills for families the solo lacks; "
                     "SkewerPiece_<fruit> per fruit, else the SkewerPiece median; gap_s = the solo's median pause "
                     "between two skills")  # fmt: skip


def step_cost(task: str, costs: Mapping[str, Any]) -> float:
    med, gap = costs["median_s"], float(costs.get("gap_s", 0.0))
    fam = task.partition("_")[0]
    if fam == "SkewerPiece" and task in med:
        return gap + float(med[task])
    return gap + float(med[fam])


def plan(s: SkewerState, profile: Mapping[str, Any], costs: Mapping[str, Any]) -> tuple[float, list[str]]:
    """(seconds, tasks) the person alone needs from ``s`` (fruit_skewer.score.person_alone_plan with measured, per-fruit
    step costs); inf when he cannot finish (not enough pieces or sticks). A ``pattern4x4`` target (opt-in) uses
    fruit_skewer.score.plan_4x4 (its success rule: the right fruits per skewer + the strict places)."""
    if profile.get("setup") == SETUP_4X4:
        found = plan_4x4(s, profile, lambda task: step_cost(task, costs), charge_empty=False)
        return found if math.isfinite(found[0]) else plan_4x4_fix(s, profile, lambda task: step_cost(task, costs))
    targets = [list(t) for t in profile.get("skewers") or []]
    done = set(_exact_matches(s.served, targets))
    todo = [t for i, t in enumerate(targets) if i not in done]
    off = [OFF_PLATE for m in unmatched_served(s.served, targets) if m]
    if not todo:
        return sum(step_cost(t, costs) for t in off), off
    sources = (["held"] if s.held is not None else []) + [f"loose{j}" for j in range(len(s.loose))] + ["fresh"]
    best: tuple[float, list[str]] = (math.inf, [])
    for assign in itertools.product(sources, repeat=len(todo)):
        named = [a for a in assign if a != "fresh"]
        if len(named) != len(set(named)) or assign.count("fresh") > s.free_sticks:
            continue
        need: dict[str, int] = {}
        tasks: list[tuple[int, str]] = []
        for t, a in zip(todo, assign):
            stack = s.held if a == "held" else (s.loose[int(a[5:])] if a.startswith("loose") else [])
            keep = lcp(stack, t)
            order = 0 if a == "held" else 1
            if a != "held":
                tasks.append((order, "PickSkewer"))
            tasks += [(order, "TakeOffTop")] * (len(stack) - keep)
            for k in t[keep:]:
                need[k] = need.get(k, 0) + 1
                tasks.append((order, f"SkewerPiece_{k}"))
            tasks.append((order, "ServeSkewer"))
        if s.held is not None and "held" not in assign:
            tasks.insert(0, (0, "ServeSkewer"))
        tasks += [(2, t) for t in off]
        if any(n > s.stock.get(k, 0) for k, n in need.items()):
            continue
        total = sum(step_cost(t, costs) for _, t in tasks)
        if total < best[0]:
            best = (total, [t for _, t in sorted(tasks, key=lambda x: x[0])])
    return best


def _served_matches(served, targets, strict, bad) -> dict[int, int]:
    """target index -> served index for the largest set of targets satisfied by distinct served skewers."""
    best: dict[int, int] = {}
    for assign in itertools.product(list(range(len(served))) + [None], repeat=len(targets)):
        used = [a for a in assign if a is not None]
        if len(used) != len(set(used)):
            continue
        hit = {i: a for i, a in enumerate(assign) if a is not None and satisfies(served[a], targets[i], strict[i], bad)}
        if len(hit) > len(best):
            best = hit
            if len(best) == len(targets):
                break
    return best


def plan_4x4_fix(s: SkewerState, profile: Mapping[str, Any], cost) -> tuple[float, list[str]]:
    """plan_4x4 that may also take a wrong skewer back off the plate (one PickSkewer) and fix it, and that reuses the
    pieces it takes off (a wrong-but-served skewer costs its fix-up work, not the whole order;
    plan_4x4 builds only from the hand, a loose skewer or a fresh stick, so once a wrong skewer is served with the
    stock used up it has no plan and progress fell to 0). Used only where plan_4x4 finds no plan."""
    targets = [list(t) for t in profile.get("skewers") or []]
    strict = _strict_of(profile, len(targets))
    bad = banned(profile)
    served = [list(m) for m in s.served]
    kept = _served_matches(served, targets, strict, bad)
    todo = [i for i in range(len(targets)) if i not in kept]
    if not todo:
        off = [OFF_PLATE for j, m in enumerate(served) if j not in kept.values() and m]
        return sum(cost(t) for t in off), off
    wrong = [m for j, m in enumerate(served) if j not in kept.values()]
    sources = (["held"] if s.held is not None else []) + [f"loose{j}" for j in range(len(s.loose))]
    sources += [f"plate{j}" for j in range(len(wrong))] + ["fresh"]
    best = (math.inf, [])
    for assign in itertools.product(sources, repeat=len(todo)):
        named = [a for a in assign if a != "fresh"]
        if len(named) != len(set(named)) or assign.count("fresh") > s.free_sticks:
            continue
        need, freed, tasks = Counter(), Counter(), []
        for i, a in zip(todo, assign):
            t = targets[i]
            stack = (s.held if a == "held" else s.loose[int(a[5:])] if a.startswith("loose")
                     else wrong[int(a[5:])] if a.startswith("plate") else [])  # fmt: skip
            keep = 0 if set(stack) & bad else keep_4x4(stack, t, strict[i])
            order = 0 if a == "held" else 1
            if a != "held":
                tasks.append((order, "PickSkewer"))
            tasks += [(order, "TakeOffTop")] * (len(stack) - keep)
            freed += Counter(stack[keep:])
            add = Counter(t) - Counter(stack[:keep])
            need += add
            for k in t:
                if add[k] > 0:
                    add[k] -= 1
                    tasks.append((order, f"SkewerPiece_{k}"))
            tasks.append((order, "ServeSkewer"))
        if s.held is not None and "held" not in assign:
            tasks.insert(0, (0, "ServeSkewer"))
        tasks += [(2, OFF_PLATE) for j, m in enumerate(wrong) if f"plate{j}" not in assign and m]
        if any(n > s.stock.get(k, 0) + freed[k] for k, n in need.items()):
            continue
        total = sum(cost(t) for _, t in tasks)
        if total < best[0]:
            best = (total, [t for _, t in sorted(tasks, key=lambda x: x[0])])
    return best


def V(s: SkewerState, profile: Mapping[str, Any], costs: Mapping[str, Any]) -> float:
    return plan(s, profile, costs)[0]


def piece_count(row: Mapping[str, Any]) -> Counter:
    """Pieces per fruit the row accounts for anywhere: bowls, stacks (any skewer, any place), loose, saucer."""
    c = Counter(dict((row.get("state") or {}).get("stock") or row.get("stock") or {}))
    for s in row["skewers"].values():
        c.update(s["stack"])
    c.update(str(p).rsplit("_", 1)[0] for p in (row.get("loose") or {}))
    c.update(str(p).rsplit("_", 1)[0] for p in row.get("saucer") or [])
    return c


def state_of_row(row: Mapping[str, Any], totals: Mapping[str, int] | None = None) -> SkewerState:
    """The table from one engine row (fruit_skewer.state.record): served stacks, the stack in the (first) person's hand,
    every other loaded skewer not on the plate as a loose skewer he could pick up (a partner's or the robot's skewer
    in progress counts), his empty sticks, the pieces left (bowls + saucer + a piece in his hand + loose pieces not on
    the floor)."""
    sk = row["skewers"]
    served = [
        list(s["stack"])
        for s in sk.values()
        if s["where"] == "plate" and (s["stack"] or os.environ.get("FRUIT_EMPTY_NOT_SERVED") != "1")
    ]
    held_name = next((n for n, s in sk.items() if s["where"] == "held_person" and _his_stick(n)), None)
    held = list(sk[held_name]["stack"]) if held_name else None
    loose = [list(s["stack"]) for n, s in sk.items()
             if n != held_name and s["stack"] and s["where"] not in ("plate", "floor")]  # fmt: skip
    free = sum(1 for n, s in sk.items() if _his_stick(n) and not s["stack"] and s["where"] in HOMES)
    stock = Counter(dict((row.get("state") or {}).get("stock") or row.get("stock") or {}))
    skip = {"floor"} | ({"held_person"} if row.get("stock_has_held") else set())
    for piece, where in (row.get("loose") or {}).items():
        if where not in skip:
            stock[str(piece).rsplit("_", 1)[0]] += 1
    if totals:
        stock.update({k: n - piece_count(row)[k] for k, n in totals.items() if n > piece_count(row)[k]})
    return SkewerState(served=served, held=held, loose=loose, free_sticks=free, stock=dict(stock))


def profile_at(timeline: Sequence[tuple[float, Mapping[str, Any]]], t: float):
    prof = timeline[0][1]
    for t0, p in timeline:
        if t0 <= t + 1e-9:
            prof = p
    return prof


def run_trace(folder: Path, costs: Mapping[str, Any]) -> dict:
    """Raw and flattened p(t) of a run folder (episode.json + engine.jsonl, t relative to the run start)."""
    folder = Path(folder)
    ep = json.loads((folder / "episode.json").read_text())
    rows = [json.loads(x) for x in (folder / "engine.jsonl").read_text().splitlines() if x.strip()]
    t0 = float(ep.get("time_origin_s") or 0.0)
    timeline = [(float(e["t"]) - (t0 if float(e["t"]) > 0 else 0.0), e["profile"]) for e in ep["target_timeline"]]
    totals = piece_count(rows[0])
    start = state_of_row(rows[0], totals)
    v0, cache, raw = {}, {}, []
    for row in rows:
        t = float(row["t"])
        prof = profile_at(timeline, t)
        pkey = json.dumps(prof.get("skewers")) + json.dumps(sorted(prof.get("must_not") or []))
        if pkey not in v0:
            v0[pkey] = V(start, prof, costs)
        s = state_of_row(row, totals)
        key = (pkey, s.key())
        if key not in cache:
            cache[key] = V(s, prof, costs)
        v = cache[key]
        p = progress(v, v0[pkey])
        sample = dict(t=round(t, 2), progress=round(p, 4), V_s=round(v, 2) if math.isfinite(v) else None)
        if not raw or (raw[-1]["progress"], raw[-1]["V_s"]) != (sample["progress"], sample["V_s"]):
            raw.append(sample)
    raw[0]["t"] = 0.0
    flat, best = [], -1.0
    for r in raw:
        if r["progress"] > best + 1e-9:
            best = r["progress"]
            flat.append(dict(t=r["t"], progress=best))
    return dict(raw=raw, flat=flat, observed_s=float(ep.get("sim_s") or rows[-1]["t"]), V0={k: round(x, 2) for k, x in v0.items()},
                V_end=raw[-1]["V_s"], p_end=raw[-1]["progress"])  # fmt: skip


HUMAN_A = ("human", "person", "0")


def active_work(folder: Path) -> float:
    """Human A's active work (s) from activity.json."""
    act = json.loads((Path(folder) / "activity.json").read_text())
    return float(sum(a.get("active_work_s", 0.0) + a.get("recovery_s", 0.0)
                     for k, a in act["actors"].items() if k in HUMAN_A))  # fmt: skip


def activity_intervals(folder: Path) -> list[tuple[float, float, str, bool]]:
    """The recorded activity intervals (episode_runtime.Recorder "human_activity" events in
    interfaces.jsonl.gz) of human A: (start, end, category, labelled), absolute sim seconds. ``labelled``: the interval carries
    executor labels (a ``phase``; FRUIT_PERSON_ACTIVITY), else it is the older "a skill is running" count."""
    import gzip

    f = Path(folder) / "interfaces.jsonl.gz"
    if not f.exists():
        return []
    out = []
    with gzip.open(f, "rt") as fh:
        for line in fh:
            if '"human_activity"' not in line:
                continue
            r = json.loads(line)
            if r.get("event_type") != "human_activity" or str(r.get("actor_id")) not in HUMAN_A:
                continue
            pl = r.get("payload") or {}
            out.append((float(pl["started_s"]), float(pl["ended_s"]), str(pl.get("category")), "phase" in pl))
    return out


def active_work_until(folder: Path, T: float) -> float:
    """Human A's active work (s) up to T after the run's start: the recorded active_work and recovery intervals
    clipped at T (the executor labels when the run has them); else their skills' executed
    spans clipped at T; else activity.json's total."""
    ep = json.loads((Path(folder) / "episode.json").read_text())
    spans = activity_intervals(folder)
    if spans:
        t0 = float(ep.get("time_origin_s") or 0.0)
        return float(sum(max(0.0, min(b, t0 + T) - a) for a, b, cat, _ in spans if cat in ("active_work", "recovery")))
    rows = list(((ep.get("pair_persons") or {}).get("A") or {}).get("skills") or []) or _rows(ep)
    if not rows:
        return active_work(folder)
    return float(sum(max(0.0, min(float(r["t_end"]), T) - max(float(r["t_start"]), 0.0)) for r in rows))


def done_at(folder: Path, hold_s: float = 2.0) -> float | None:
    """Sim s after the run start where every target skewer is served and stays served: the first row of the first
    met-goal spell that lasts ``hold_s`` or runs to the last row with the goal still met, else None. This is where
    fruit_skewer.episode --end-when-done ends a person + robot run (the hybrid_run "served" stop).
    A piece being pushed onto a skewer can count for one row, so a single met row is not the goal."""
    start = last = None
    with open(Path(folder) / "engine.jsonl") as f:
        for line in f:
            row = json.loads(line)
            if (row.get("verdict") or {}).get("finished"):
                start = float(row["t"]) if start is None else start
                last = float(row["t"])
                if last - start >= hold_s:
                    return start
            else:
                start = None
    return start


def run_metrics(
    name: str,
    folder: Path,
    costs: Mapping[str, Any],
    T: float,
    solo_active: float,
    smoothing: str | None = None,
    end_at_done: bool = False,
) -> dict:
    """One run's row (video_metrics / replay_grid --metrics-json format): the raw trace to T (or the flattened one with
    ``smoothing="cumulative_max"``), AUC, B, H_s. ``end_at_done`` (opt-in): score the run as if it had ended when every
    target skewer was served (:func:`done_at`), the last value held to T and that verdict; no-op if that never happened.
    """
    folder = Path(folder)
    ep = json.loads((folder / "episode.json").read_text())
    reason = invalid_reason(ep)
    if reason is not None:
        return dict(
            run=name,
            folder=str(folder),
            invalid=True,
            score_reason=reason,
            physics_failure=physics_failure(ep),
            observed_s=None,
            trace=[],
            AUC=None,
            B=None,
            H_s=None,
            success=None,
            stop=ep.get("stopped"),
        )
    tr = run_trace(folder, costs)
    cut = done_at(folder) if end_at_done else None
    Tc = T if cut is None else min(T, cut)
    flat = [
        dict(t=r["t"], progress=r["progress"])
        for r in tr["flat" if smoothing == "cumulative_max" else "raw"]
        if r["t"] <= Tc
    ]
    h = active_work_until(folder, Tc)
    v0 = max(tr["V0"].values()) if tr["V0"] else 0.0
    at_T = [r for r in tr["raw"] if r["t"] <= Tc] or tr["raw"][:1]
    v_end = at_T[-1]["V_s"] if at_T[-1]["V_s"] is not None else v0 * (1.0 - flat[-1]["progress"])
    verdict = ep.get("verdict") or {}
    if cut is not None:
        rows = [json.loads(x) for x in (folder / "engine.jsonl").read_text().splitlines() if x.strip()]
        verdict = next(r["verdict"] for r in rows if float(r["t"]) == cut and (r.get("verdict") or {}).get("finished"))
    return dict(run=name, folder=str(folder), observed_s=round(min(tr["observed_s"], Tc), 2),
                sim_s=tr["observed_s"], trace=flat, raw_trace=tr["raw"], AUC=round(auc(flat, T), 6),
                p_end=at_T[-1]["progress"] if cut is not None else tr["p_end"], p_flat_end=flat[-1]["progress"],
                V_end_s=round(v_end, 2), V0=tr["V0"],
                H_s=round(h, 2), B=round(human_burden(h, v_end, solo_active), 4),
                success=bool(verdict.get("exact_success")),
                served=verdict.get("served"), score=verdict.get("headline"), stop=ep.get("stopped"),
                **({k: verdict.get(k) for k in ("ok_skewers", "order_score", "order_exact")}
                   if verdict.get("setup") else {}),
                **({"end_at_done_s": cut} if end_at_done else {}))  # fmt: skip


def collab_scores(rows: Sequence[dict], solo: str, pair: str) -> None:
    """S (progress.efficiency_score) on every row, rounded to 4 places as Fruit stores it: None for an invalid run
    (or reference) and when the pair's AUC is not above the solo's."""
    by = {r["run"]: r for r in rows}
    a0, a1 = by[solo]["AUC"], by[pair]["AUC"]
    for r in rows:
        score = efficiency_score(r.get("AUC"), a0, a1)
        r["S"] = None if score is None else round(score, 4)


ROOT = Path(__file__).resolve().parents[2]
SCORE_FILE = ROOT / "configs/tasks/fruit-skewer/score.json"
SCHEMA = "fruit-skewer-score/1"


def calibrate(
    references: Mapping[int, tuple[Path, Path]],
    horizon_s: float,
    skill: Sequence[Path] = (),
    source: Mapping[str, Any] | None = None,
) -> dict:
    """The score file from each seed's (H, H-H) reference folders: exactly the inputs of the own-seed scorer
    (hrc_metrics/tasks/fruit.py efficiency_scorer), frozen. ``skill``: the skill-check episode files (costs of the step
    families H never runs; default configs/tasks/fruit-skewer/skill_check.json)."""
    if not skill:
        skill = [ROOT / "configs/tasks/fruit-skewer/skill_check.json"]
    seeds = {}
    for seed, (solo, pair) in sorted(references.items()):
        solo, pair = Path(solo), Path(pair)
        costs = build_costs(solo / "episode.json", sorted(Path(f) for f in skill))
        active = active_work(solo)
        refs = [run_metrics("ref-solo", solo, costs, horizon_s, active),
                run_metrics("ref-pair", pair, costs, horizon_s, active)]  # fmt: skip
        costs = {k: costs[k] for k in ("version", "median_s", "gap_s", "counts", "source", "note")}
        seeds[str(seed)] = dict(
            costs=costs, solo_active_s=active,
            solo=dict(sim_s=refs[0]["sim_s"], success=refs[0]["success"], AUC=refs[0]["AUC"], B=refs[0]["B"]),
            pair=dict(sim_s=refs[1]["sim_s"], success=refs[1]["success"], AUC=refs[1]["AUC"], B=refs[1]["B"]),
        )  # fmt: skip
    return dict(
        schema=SCHEMA, task="fruit-skewer", horizon_s=float(horizon_s), default_seed=int(min(references)),
        skill_check=[Path(f).name for f in skill], source=dict(source or {}), seeds=seeds,
        rule="S = (AUC - AUC_H) / (AUC_HH - AUC_H) and B = (human A's active work + V_end) / H's active work, both at "
             "horizon_s, against the references of the run's own seed (another seed: default_seed's)",
        limitations=["Fruit's p(t) holds the last raw engine row (not forced to 1 at success).",
                     "TakeOffTop repairs are not attributed to the robot (W_fixing)."],
    )  # fmt: skip


def score_run(folder, calibration=None, *, committed=False):
    """run_metrics' task scorer for Fruit: the committed score file (or an explicit path / dict), the references of
    the run's own seed. Fruit keeps no score file in the run, so ``committed`` changes nothing here."""
    folder = Path(folder)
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
        config, report["calibration_file"] = calibration, dict(kind="explicit", path=None, sha256=None)
    else:
        import hashlib

        path = Path(calibration) if calibration is not None else SCORE_FILE
        if not path.is_file():
            return unavailable(f"no Fruit score file {path}")
        config = json.loads(path.read_text())
        report["calibration_file"] = dict(kind="explicit" if calibration is not None else "committed", path=str(path),
                                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())  # fmt: skip
    if config.get("schema") != SCHEMA:
        return unavailable(f"score file schema {config.get('schema')!r} is not {SCHEMA}")
    if not (folder / "episode.json").is_file() or not (folder / "engine.jsonl").is_file():
        return unavailable("episode.json or engine.jsonl missing; run has not finalized")
    seed = json.loads((folder / "episode.json").read_text()).get("seed")
    ref = config["seeds"].get(str(seed))
    if ref is None:
        ref = config["seeds"][str(config["default_seed"])]
        row["notes"].append(f"No reference for seed {seed}: scored against seed {config['default_seed']}'s.")
    horizon = float(config["horizon_s"])
    r = run_metrics("run", folder, ref["costs"], horizon, float(ref["solo_active_s"]))
    rows = [dict(run="ref-solo", AUC=ref["solo"]["AUC"]), dict(run="ref-pair", AUC=ref["pair"]["AUC"]), r]
    collab_scores(rows, "ref-solo", "ref-pair")
    row.update(success=r["success"], stop=r["stop"], observed_s=r["observed_s"], AUC=r["AUC"], S=r["S"], B=r["B"],
               H_s=r["H_s"], R_work_estimate_s=r["V_end_s"], trace=r["trace"], served=r["served"],
               score_reason="Fruit skill-cost work model from the seed's one-human reference; raw progress; held "
                            "terminal tail")  # fmt: skip
    if float(r["sim_s"] or 0.0) > horizon + 0.1:
        row["notes"].append(f"Episode ran {r['sim_s']:.0f} s; scored on the first {horizon:.0f} s.")
    report.update(status="diagnostic estimate", horizon_s=horizon, reference_seed=str(seed) if str(seed) in
                  config["seeds"] else str(config["default_seed"]), solo_completion_s=ref["solo"]["sim_s"],
                  pair_completion_s=ref["pair"]["sim_s"], solo_active_s=ref["solo_active_s"],
                  references=[dict(ref["solo"], run="H"), dict(ref["pair"], run="H-H")],
                  limitations=config.get("limitations", []))  # fmt: skip
    return report
